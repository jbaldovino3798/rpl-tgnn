import json
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["cooja", "."]
import diagnostico as D
from ronda3 import K, N, V, f1_score, roc_auc_score

JUEGOS = dict(denso="data/cooja/denso", denso2="data/cooja/denso2"); TAM = [(32, 2), (16, 2), (16, 1), (8, 2), (8, 1)]
MED = dict(conocidos=.02, desconocidos=.02, cambio_des=.02, macro_f1=.03, atacante=.03, atacante_des=.03)


def binario(w, bits):

    b = b""
    for n, x in w.items():
        if n.endswith(".weight") and x.ndim == 2 and bits < 32:
            t = 2 ** (bits - 1) - 1; s = np.maximum(np.abs(x).max(1, keepdims=True), 1e-12) / t; q = np.round(x / s).astype(np.int8).ravel(); q = q if bits == 8 else (np.r_[q, np.zeros(len(q) % 2, np.int8)].reshape(-1, 2) & 15) @ np.array([1, 16]); b += s.astype("<f4").tobytes() + q.astype(np.uint8).tobytes() + struct.pack("<fB", 0., 0)
        else:
            b += x.astype("<f4").tobytes()
    return b


def empaca(w, bits):
    return len(binario(w, bits))


def uno(q):
    juego, mod, vista, sola = q; S, VE, VU = D.carga(JUEGOS[juego]); R, mf = [], []
    for k in range(5):
        o_ = [(k + 1) % 5] if sola else [o for o in range(5) if o != k]; Z = [np.load(f"runs_comp/{juego}/{mod}/s42/p{min(k, o)}{max(k, o)}.npz") for o in o_]; r = {x: np.mean([z[f"{x}{vista}_{k}"].astype(float) for z in Z], 0) for x in ("P", "Pu", "Q", "Qu")}
        a, b = VE[k], VU[k]; sa, sb = 1 - r["P"][:, 0], 1 - r["Pu"][:, 0]; neg = sb[((b.tipo != "") & (b.t - 10 >= b.cambio)).to_numpy()]; mf.append(f1_score(np.where(a.con, a.ata.map({n: i + 1 for i, n in enumerate(K)}).fillna(0), 0).astype(int), r["P"].argmax(1), average="macro", labels=range(5)))
        for W, x, nod in ((a, sa, r["Q"]), (b, sb, r["Qu"])):
            for i in W.sim.unique():
                if S.tipo[i] or S.ini[i] != S.ini[i]:
                    continue
                ini = S.ini[i]; j = ((W.sim == i) & (W.t - 10 >= ini)).to_numpy(); no = sa[((a.ata == "Legitimate") & (a.red == S.red[i]) & (a.t - 10 >= ini)).to_numpy()]; f = lambda no: roc_auc_score(np.r_[np.ones(j.sum()), np.zeros(len(no))], np.r_[x[j], no]); R.append((S.ata[i], f(no), f(neg), np.mean(nod[j, 1:].argmax(1) + 1 == S.malo[i])))
    t = pd.DataFrame(R, columns="caso auc cambio nodo".split()).groupby("caso").mean(); D_ = [c for c in V + N if c in t.index]
    return dict(conocidos=t.auc[K].mean(), desconocidos=t.auc[D_].mean(), cambio_des=t.cambio[D_].mean(), macro_f1=float(np.mean(mf)), atacante=t.nodo[K].mean(), atacante_des=t.nodo[D_].mean())


if __name__ == "__main__":
    C = [("maestro", "", s) for s in (False, True)] + [(f"c{h}_{c}_{d}", v, s) for h, c in TAM for d in ("dest", "solo") for v in ("", "q8", "q4") for s in (False, True)]; J = [(j, *c) for c in C for j in JUEGOS if all(Path(f"runs_comp/{x}/{c[0]}/s42/p34.npz").exists() for x in JUEGOS)]
    with ProcessPoolExecutor(6) as ex:
        T = list(ex.map(uno, J))
    O = {}
    for (j, m, v, s), t in zip(J, T):
        O.setdefault(f"{m}|{v or 'fp32'}|{'una' if s else 'cuatro'}", []).append(t)
    base = None
    for n, L in O.items():
        m, v, s = n.split("|"); w = np.load(f"runs_comp/denso2/{m.replace('_solo', '_dest')}/s42/w01.npz"); w = {q[2:]: w[q] for q in w.files if q.startswith("0|") and "rango." not in q}; r = {c: float(np.mean([t[c] for t in L])) for c in MED}; base = base or r
        O[n] = dict(medidas=r, parametros=sum(x.size for x in w.values()), bytes=empaca(w, dict(fp32=32, q8=8, q4=4)[v]) * (1 if s == "una" else 4), exceso=max(base[c] - r[c] - g for c, g in MED.items())); O[n]["cumple"] = O[n]["exceso"] <= 0
        print(f"{n:26s} {O[n]['bytes'] / 1000:8.1f} kB  " + " ".join(f"{x:.3f}" for x in r.values()) + ("  CUMPLE" if O[n]["cumple"] else f"  se pasa {O[n]['exceso']:.3f}"))
    A = {n: o for n, o in O.items() if o["cumple"] and not n.startswith("maestro")}; e = min(A, key=lambda n: A[n]["bytes"]) if A else min((n for n in O if not n.startswith("maestro")), key=lambda n: O[n]["exceso"], default=None); print("ELEGIDO", e)
    json.dump(dict(modelos=O, elegido=e), open("results/_audit/cooja3_compresion_des.json", "w", encoding="utf-8"), indent=1)
