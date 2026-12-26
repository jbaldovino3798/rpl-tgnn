from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import tabla_ref as Q
import tgnn_ref as R

d, M12, DESDE = Q.d, 12, 480.0
SIN = [i for i, g in enumerate(d.G) if not g.startswith("Delayed_Reply")]


def media(x):

    c = np.cumsum(np.r_[0., np.asarray(x, float)]); r = np.full(len(x), -np.inf); r[M12 - 1:] = np.round((c[M12:] - c[:-M12]) / M12, 10); return r


def series(e, s):

    o = {}
    for i in np.unique(d.sim[e]):
        j = np.where(d.sim[e] == i)[0]; j = j[np.argsort(d.t[e[j]])]; t = d.t[e[j]] + 5; m = media(s[j]); v = t > DESDE; o[i] = (t[v], m[v], d.y[e[j]][v] == 0, j[v])
    return o


def umbral(L):

    return max(float(m[n].max()) for e, s in L for t, m, n, _ in series(e, s).values() if n.any())


def redes(m, n, s, k, quitar=""):

    c, L = R.elegida(m, n, k), []
    for v in [v for v in range(5) if v != k]:
        w = R.torch.load(R.ruta(m, n, c, s, tuple(sorted((k, v))), quitar).with_suffix(".pt"))[k]; g = d.grafo(d.ev[v], n); cfg = R.REJILLA[m][c]; f = (g["x"].shape[-1], g["e"].shape[-1]); red = R.TGNNR(*f, cfg["h"], cfg["capas"], quitar=quitar) if m == "tgnnr" else R.TGCN(f[0], cfg["h"]); red.load_state_dict(w); red.eval()
        with R.torch.no_grad():
            p = np.concatenate([R.torch.softmax(red(*R.lote(g, np.arange(q, min(q + 512, len(g["x"])))))[0], -1).numpy() for q in range(0, len(g["x"]), 512)])
        L.append((d.ev[v], 1 - p[:, 0]))
    return L


def bosque(m, n, s, k):

    c = R.elegida(m, n, k); return [(d.ev[v], 1 - np.load(R.ruta(m, 0 if m == "rf" else n, c, s, tuple(sorted((k, v)))))[f"P_{v}"][:, 0]) for v in range(5) if v != k]


def contar(K):

    con, des, dem, demu, cl, no, nou, falsa = {a: 0 for a in R.ATT}, {a: 0 for a in Q.UN}, [], [], [], [], [], {}
    for k, r in enumerate(K):
        for e, s, c, q in ((d.ev[k], r["s"], r.get("p"), r.get("q")), (d.un[k], r["su"], r.get("pu"), r.get("qu"))):
            for i, (t, m, n, j) in series(e, s).items():
                if i not in SIN:
                    continue
                on = m > r["tau"]; f = bool((on & n).any()); falsa[int(d.red[i])] = falsa.get(int(d.red[i]), False) or f; a = Q.ata(i)
                if a == "Legitimate" or f or not (on & ~n).any():
                    continue
                h = np.where(on & ~n)[0]; z = float(t[h[0]] - d.inicio[i]); u = j[h]
                if a in con:
                    con[a] += 1; dem.append(z)
                    if c is not None:
                        x = c[u][c[u] > 0]; cl.append(len(x) > 0 and np.bincount(x, minlength=5).argmax() == R.ATT.index(a) + 1)
                else:
                    des[a] += 1; demu.append(z)
                if q is not None:
                    (no if a in con else nou).append(float(q[u].mean(0).argmax() == d.malo[i] - 1))
    return dict(conocidos=sum(con.values()), desconocidos=sum(des.values()), por_ataque={**con, **des}, redes_falsas=sum(falsa.values()), redes=len(falsa), demora=float(np.median(dem)) if dem else None, demora_desconocidos=float(np.median(demu)) if demu else None, clase=[int(sum(cl)), len(cl)] if cl else None, nodo=[int(sum(no)), len(no)] if no else None, nodo_desconocidos=[int(sum(nou)), len(nou)] if nou else None)


def fila(n, L):
    g = lambda q: np.mean([r[q] for r in L]); f = lambda q: f"{np.mean([r[q][0] for r in L]):.1f}/{np.mean([r[q][1] for r in L]):.1f}" if L[0][q] else "—"
    print(f"{n:36s} conocidos {g('conocidos'):4.1f}/20 desconocidos {g('desconocidos'):4.1f}/50 | redes con falsa alarma {g('redes_falsas'):.1f}/{L[0]['redes']} | demora {g('demora'):.0f} y {g('demora_desconocidos'):.0f} s | clase {f('clase')} nodo {f('nodo')} nodo en desconocidos {f('nodo_desconocidos')}", flush=True)
    m = {q: float(g(q)) for q in ("conocidos", "desconocidos", "redes_falsas", "demora", "demora_desconocidos")}; return dict(m, por_ataque={a: float(np.mean([r["por_ataque"][a] for r in L])) for a in L[0]["por_ataque"]}, semillas=L)


def desviacion(k):
    r = Q.desviacion(k); return dict(r, tau=umbral([(d.ev[v], Q.desviacion(v)["s"]) for v in range(5) if v != k]), p=None)


if __name__ == "__main__":
    O = {}; DZ = [desviacion(k) for k in range(5)]; print("umbral de la desviación por grupo:", [round(r["tau"], 2) for r in DZ]); O["desviación máxima (sin aprendizaje)"] = fila("desviación máxima (sin aprendizaje)", [contar(DZ)])
    listo = lambda m, n: all(R.ruta(m, 0 if m == "rf" else n, c, s, p).exists() for k in range(5) for c in [R.elegida(m, n, k)] for s in Q.SEM for p in R.PARES if k in p)
    for m, n in (("tgnnr", 2), ("tgcn", 2), ("rf", 2), ("rf_nodo", 2)):
        try:
            if not listo(m, n):
                continue
        except FileNotFoundError:
            print("falta", m, n); continue
        F, H = [], []
        for s in Q.SEM:
            K = [dict(Q.comite(m, n, s, k), tau=umbral((redes if m in ("tgnnr", "tgcn") else bosque)(m, n, s, k))) for k in range(5)]; F.append(contar(K))
            if m == "tgnnr":
                H.append(contar([dict(tau=1., s=np.maximum(a["s"] / a["tau"], b["s"] / b["tau"]), su=np.maximum(a["su"] / a["tau"], b["su"] / b["tau"]), p=a["p"], q=a["q"], qu=a["qu"]) for a, b in zip(K, DZ)]))
        O[f"{m} N{n}"] = fila(f"{m} N{n}", F)
        if H:
            O["combinado"] = fila("T-GNN-R N2 + desviación", H)
    Path("results/_audit/radar_ref_alarmas.json").write_text(json.dumps(O, indent=1, ensure_ascii=False), encoding="utf-8")
