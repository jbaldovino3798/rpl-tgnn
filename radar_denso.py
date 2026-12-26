from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DIR, N, REF = Path("data/radar_denso"), 17, (60.0, 360.0)
NODO = ["datos env.", "DAO env.", "DIS env.", "DIO env.", "datos rec.", "DAO rec.", "razón de reenvío", "destinos", "emisores"]
ATT = ["Blackhole", "Rank", "Version", "DIS"]


def nombres():
    import radar as R
    return [n.replace("/", ":") for n in R.SIMS] + [f"{a}:{r}" for a in R.OTHER for r in R.NETS]


def simulacion(n, carpeta="data/radar"):

    import torch

    import build_dataset as B
    import build_trace as T
    from baselines import seq_features
    sys.path.insert(0, "audit_scripts"); from rasgos_experto import uno
    torch.set_num_threads(1); B.WIN, B.STEP = 5.0, 2.5; z = np.load(f"{carpeta}/{n.replace(':', '_')}.npz"); sw = lambda v: np.where(v == 17, 1, np.where(v == 1, 17, v))
    t, src, dst, k = z["t"], sw(z["src"]), sw(z["dst"]), z["kind"]; st, lo, hi = B.window_slices(t); W = len(st); bc = dst == B.BROADCAST
    b = np.searchsorted(np.arange(W + 1) * 2.5 + t[0], t, "right") - 1; v = b <= W; b, s, d, k_, u = b[v], src[v] - 1, dst[v] - 1, k[v], ~bc[v]
    tx = np.bincount((b * N + s) * 4 + k_, minlength=(W + 1) * N * 4).reshape(W + 1, N, 4); m = u & (k_ < 2)
    e = np.bincount(((b[m] * N + s[m]) * N + d[m]) * 2 + k_[m], minlength=(W + 1) * N * N * 2).reshape(W + 1, N, N, 2); assert not (u & (k_ > 1)).any()
    tx, e = (tx[:-1] + tx[1:]).astype(np.float32), (e[:-1] + e[1:]).astype(np.float32); rx = e.sum(1); a = e.sum(3) > 0
    X = np.concatenate([np.log1p(tx), np.log1p(rx), (np.log1p(tx[..., :1]) - np.log1p(rx[..., :1])), np.log1p(a.sum(2))[..., None], np.log1p(a.sum(1))[..., None]], 2).astype(np.float32)
    g = dict(t=t, src=src, dst=dst, X=np.stack([k == c for c in (1, 2, 3)], 1).astype(np.float32), t0=t[0]); tab = np.zeros((W, 42), np.float32)
    for w in range(W):
        if hi[w] > lo[w]:
            q = T.build_sample(g, lo, hi, [w]); q = dict(q, x=q["x"] * 5, edge_index=q["edge_index"] * 5); tab[w] = np.r_[seq_features([q])[0, 0], uno(q)[0]]
    malo = int(z["bad"]); malo = 17 if malo == 1 else malo
    return n, np.log1p(e), X, tab, st, hi > lo, float(z["start"]), malo - 1 if malo > 0 else -1


def datos(P):
    DIR.mkdir(parents=True, exist_ok=True); G = nombres()
    with ProcessPoolExecutor(P) as ex:
        L = list(ex.map(simulacion, G, chunksize=2))
    for c, i in (("enl", 1), ("nodo", 2), ("tab", 3)):
        np.save(DIR / f"{c}.npy", np.concatenate([r[i] for r in L]).astype(np.float32))
    redes = json.loads(Path("results/_audit/radar_red_de_cada_simulacion.json").read_text(encoding="utf-8"))
    np.savez(DIR / "meta.npz", G=np.array(G), sim=np.concatenate([np.full(len(r[4]), i) for i, r in enumerate(L)]), w=np.concatenate([np.arange(len(r[4])) for r in L]), t=np.concatenate([r[4] for r in L]), hay=np.concatenate([r[5] for r in L]),
             inicio=np.array([r[6] for r in L]), malo=np.array([r[7] for r in L]), red=np.array([redes[g] for g in G]), grupo=np.array([int(g.split(":")[1]) % 10 - 1 for g in G]))
    print("simulaciones", len(G), "ventanas", sum(len(r[4]) for r in L), {c: np.load(DIR / f"{c}.npy", mmap_mode="r").shape for c in ("enl", "nodo", "tab")})


def comprobar():

    from common import load
    D = load(Path("data/radar.pt")); o = D["origin"].numpy(); M = np.load(DIR / "meta.npz"); G = M["G"].tolist(); assert [g[0] for g in D["groups"]] == G[:30]
    X, E, Tb = (np.load(DIR / f"{c}.npy", mmap_mode="r") for c in ("nodo", "enl", "tab")); ini = np.array([np.where(M["sim"] == i)[0][0] for i in range(30)]); S = np.load("results/_audit/seq_radar_experto.npz")["S"]; r = np.random.default_rng(0).choice(len(o), 1500, replace=False); mal = mal_e = 0; dif = []
    for i in r:
        s = D["samples"][i]; f = s["node_ids"].numpy() - 1
        for h in range(5):
            v = ini[o[i, 0]] + o[i, 1] - 4 + h; x = np.expm1(X[v]); q = s["x"][h].numpy(); mal += int(np.abs(x[f, :4].sum(1) - q[:, 0]).max() > .01 or np.abs(x[f, 4:6].sum(1) - q[:, 1]).max() > .01 or np.abs(np.delete(x[:, :6], f, 0)).max(initial=0) > .01)
            a = np.zeros((N, N), bool); e = s["edge_index"][h].numpy(); a[f[e[0]], f[e[1]]] = True; mal_e += int((a != (E[v].sum(-1) > 0)).any()); dif.append(np.abs(Tb[v] - S[i, h]) > 1e-3 * (1 + np.abs(S[i, h])))
    dif = np.array(dif); print(f"{len(r)} muestras x 5 ventanas: conteos distintos en {mal}, aristas distintas en {mal_e}; rasgos tabulares distintos por columna (fracción): {dict((j, round(float(p), 4)) for j, p in enumerate(dif.mean(0)) if p > 0)}")
    import radar as R
    fo = np.load(DIR / "meta.npz")["grupo"]; assert (fo[o[:, 0]] == D["fold"].numpy()).all(); print("grupos iguales a los de radar.pt; atacante nunca es el sink:", (M["malo"] != 0).all(), "| inicios", np.nanmin(M["inicio"]), np.nanmax(M["inicio"]))


if __name__ == "__main__":
    comprobar() if sys.argv[1] == "comprobar" else datos(int(sys.argv[2]) if len(sys.argv) > 2 else 7)
