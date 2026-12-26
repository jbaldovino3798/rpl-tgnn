from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp

import tgnn_ref as R

d = R.Datos(); SEM, B, AUD, T0 = (42, 43, 44), 1000, Path("results/_audit"), 600.0; ini = np.array([np.where(d.sim == i)[0][0] for i in range(len(d.G))]); UN = ["Clone_ID", "Continuous_Sinkhole", "Hello_Flood", "Local_Repair", "Replay", "Selective_Forward", "Sinkhole", "Sybil", "Wormhole", "Worst_Parent"]
MARGEN = dict(auc=.03, f1=.05, auc_des=.03, acierto=.05); MED = list(MARGEN); ata = lambda i: d.G[i].split(":")[0]
VIEJOS = {"T-GNN del paper": "tgnn", "T-GCN del paper": "tgcn", "Random Forest + experto del paper": "random_forest+experto", "XGBoost + experto del paper": "xgboost+experto", "cuatro reglas del paper": "reglas"}
NUEVOS = [(m, n) for n in (1, 2) for m in ("tgnnr", "tgcn", "rf", "xgb", "rf_nodo", "xgb_nodo")]; SIN_AZAR = {"xgb", "xgb_nodo", "xgb256", "xgb256_nodo"}


@lru_cache(None)
def comite(m, n, s, k, quitar="", solo=None):

    otra, m = m.startswith("xgb256"), m.replace("256", "")
    c = R.elegida(m, n, k); nv = 0 if m in ("rf", "xgb") else n; f = [R.ruta(m, nv, c, 42 if m in SIN_AZAR else s, p, quitar) for p in R.PARES if k in p]; L = [np.load(Path("runs_radar/ref_xgb256") / q.relative_to(R.OUT) if otra else q) for q in f]; L = L if solo is None else [L[solo]]
    P, Q, Pu, Qu = (np.mean([z[f"{q}_{k}"] for z in L], 0) for q in ("P", "Q", "Pu", "Qu")); return dict(s=1 - P[:, 0], p=P.argmax(1), su=1 - Pu[:, 0], q=Q[:, 1:] if Q.shape[1] else None, qu=Qu[:, 1:] if Qu.shape[1] else None)


def viejo(m, s, k):

    o = json.loads(Path("data/alarmas/origen.json").read_text(encoding="utf-8")); assert o["G"] == d.G.tolist(); z = np.load(f"runs_radar/alarmas/{m}/s{s if m not in ('xgboost+experto', 'reglas') else 42}_f{k}.npz"); g = np.array(o["meta"][k])[z["idx"]]; pos = np.full(len(d.sim), -1); pos[ini[g[:, 0]] + g[:, 1]] = np.arange(len(g))
    a, b = pos[d.ev[k]], pos[d.un[k]]; assert (a >= 0).all() and (b >= 0).all(); return dict(s=z["score"][a], p=z["pred"][a], su=z["score"][b], q=None, qu=None)


def desviacion(k):

    f = lambda e: np.abs(np.mean([d.z(e - h) for h in range(5)], 0))[:, 1:].max(2); q, qu = f(d.ev[k]), f(d.un[k]); return dict(s=q.max(1), p=None, su=qu.max(1), q=q, qu=qu)


def acierto(q, a):
    m = q[np.arange(len(a)), a][:, None]; return np.clip((1 - (q > m).sum(1)) / (q == m).sum(1), 0, 1)


def pesos(e, rng):
    g, c = np.unique(np.column_stack([d.sim[e], (d.t[e] // 60).astype(int)]), axis=0, return_inverse=True); c = c.ravel(); w = np.zeros((B, len(g)))
    for s in np.unique(g[:, 0]):
        j = np.where(g[:, 0] == s)[0]; w[:, j] = rng.multinomial(len(j), np.full(len(j), 1 / len(j)), B)
    return np.vstack([np.ones(len(e)), w[:, c]]) + 1e-9


def auc(y, s, W):

    o = np.argsort(s, kind="stable"); y, w = y[o], W[:, o]; c = np.r_[0, np.where(np.diff(s[o]) != 0)[0] + 1]; p, n = np.add.reduceat(w * y, c, 1), np.add.reduceat(w * ~y, c, 1); return (p * (np.cumsum(n, 1) - n / 2)).sum(1) / (p.sum(1) * n.sum(1))


def f1(y, p, W):
    r = []
    for c in range(5):
        a, b = y == c, p == c; r.append(2 * W[:, a & b].sum(1) / np.maximum(W[:, a].sum(1) + W[:, b].sum(1), 1e-9))
    return np.mean(r, 0)


rng = np.random.default_rng(0); W, WU = [pesos(e, rng) for e in d.ev], [pesos(e, rng) for e in d.un]


def medir(r, k):

    e, u = d.ev[k], d.un[k]; y, s, yu, su = d.y[e], d.sim[e], d.y[u], d.sim[u]; det, M = {}, {}
    S = [i for i in np.unique(s) if not d.G[i].startswith("Leg")]; Su = [i for i in np.unique(su) if ata(i) in UN]; A = {i: auc(y[s == i] > 0, r["s"][s == i], W[k][:, s == i]) for i in S}; U = {i: auc(yu[su == i] > 0, r["su"][su == i], WU[k][:, su == i]) for i in Su}
    M["auc"], M["auc_des"] = np.mean(list(A.values()), 0), np.mean(list(U.values()), 0); M["f1"] = f1(y, r["p"], W[k]) if r["p"] is not None else None; det["auc"], det["auc_des"] = ({ata(i): float(v[0]) for i, v in q.items()} for q in (A, U)); M["acierto"] = None
    if r["q"] is not None:
        L = {}
        for i in S:
            j = (s == i) & (y > 0); h = acierto(r["q"][j], np.full(j.sum(), d.malo[i] - 1)); w = W[k][:, j]; L[i] = (w * h).sum(1) / w.sum(1)
        M["acierto"] = np.mean(list(L.values()), 0); det["acierto"] = {ata(i): float(v[0]) for i, v in L.items()}
        det["acierto_des"] = {ata(i): float(acierto(r["qu"][j], np.full(j.sum(), d.malo[i] - 1)).mean()) for i in Su for j in [(su == i) & (yu > 0)]}
    leg = [i for i in np.unique(s) if d.G[i].startswith("Leg")]; det["tarde"] = [float(auc(d.t[e][s == i] >= T0, r["s"][s == i], np.ones((1, (s == i).sum())))[0]) for i in leg]; det["gemela"] = {}
    for i in [*S, *Su]:
        g = [h for h in leg if d.red[h] == d.red[i]]
        if g:
            x, yy, ss, ee = (r["s"], y, s, e) if i in S else (r["su"], yu, su, u); a = x[(ss == i) & (yy > 0)]; c = r["s"][(s == g[0]) & (d.t[e] - 10 >= d.inicio[i])]; det["gemela"][ata(i)] = float(auc(np.r_[np.ones(len(a)), np.zeros(len(c))] > 0, np.r_[a, c], np.ones((1, len(a) + len(c))))[0])
    det["falsas"] = float((r["p"][y == 0] > 0).mean()) if r["p"] is not None else None; return M, det


def resumir(F):

    o = dict(B={})
    for q in MED:
        if F[0][0][0][q] is None:
            o[q] = None; continue
        X = np.array([[F[s][k][0][q] for k in range(5)] for s in range(len(F))]); b = X.mean((0, 1)); o["B"][q] = b; o[q] = dict(valor=float(b[0]), ic95=np.percentile(b[1:], [2.5, 97.5]).tolist(), semillas=X[:, :, 0].mean(1).tolist(), grupos=X[:, :, 0].mean(0).tolist(), semilla_grupo=X[:, :, 0].tolist())
    D = [F[s][k][1] for s in range(len(F)) for k in range(5)]
    for q in ("auc", "auc_des", "acierto", "acierto_des", "gemela"):
        if q in D[0]:
            o["por_" + q] = {a: float(np.mean([x[q][a] for x in D if a in x[q]])) for a in D[0][q]}
    o["tarde"] = float(np.mean([x["tarde"] for x in D])); o["falsas"] = float(np.mean([x["falsas"] for x in D])) if D[0]["falsas"] is not None else None; o["detectados"] = int(sum(v >= .75 for v in o["por_auc_des"].values())); return o


def frente(a, b, q):

    if a[q] is None or b[q] is None:
        return None
    m, z = MARGEN[q], a["B"][q] - b["B"][q]; ci = np.percentile(z[1:], [2.5, 97.5]); g = np.array(a[q]["grupos"]) - np.array(b[q]["grupos"]); n = int((g > 0).sum()); D = float(z[0])
    v = "supera" if D >= m and ci[0] > 0 and n >= 4 else "pierde" if D <= -m and ci[1] < 0 and (g < 0).sum() >= 4 else "empata" if ci[0] > -m and ci[1] < m else "no concluyente"
    return dict(dif=D, ic95=ci.tolist(), grupos_a_favor=n, por_grupo=g.tolist(), p_grupos=float(ttest_1samp(g, 0).pvalue) if g.std() > 0 else None, veredicto=v)


def fila(n, r):
    c = lambda q: "      —       " if r[q] is None else f"{r[q]['valor']:.3f} ± {np.std(r[q]['semillas'], ddof=1) if len(r[q]['semillas']) > 1 else 0:.3f}"
    print(f"{n:36s} " + "  ".join(c(q) for q in MED) + f"  {r['detectados']:2d}/10  " + (f"{np.mean(list(r['por_acierto_des'].values())):.2f}" if "por_acierto_des" in r else " —  ") + f"  tarde {r['tarde']:.2f} gemela {np.mean([v for a, v in r['por_gemela'].items() if a in R.ATT]):.3f} / {np.mean([v for a, v in r['por_gemela'].items() if a not in R.ATT]):.3f}" + (f" falsas {r['falsas']:.2f}" if r["falsas"] is not None else ""), flush=True)


def limpio(r):
    return {k: v for k, v in r.items() if k != "B"}


if __name__ == "__main__":
    print(f"{'':36s} AUC conocidos  macro-F1       AUC desconoc.  acierto nodo   detect. acierto en desconocidos")
    if sys.argv[1:] == ["ablacion"]:
        base = resumir([[medir(comite("tgnnr", 2, s, k), k) for k in range(5)] for s in SEM]); fila("T-GNN-R completo (N2)", base); O = {"completo": limpio(base)}; V = {"sin memoria (N1)": lambda s, k: [comite("tgnnr", 1, s, k)], **{q.replace("_", " "): (lambda s, k, q=q: [comite("tgnnr", 2, s, k, q)]) for q in R.ABLACION}, "un modelo en vez de cuatro": lambda s, k: [comite("tgnnr", 2, s, k, solo=i) for i in range(4)]}
        for n, f in V.items():
            F = []
            for s in SEM:
                L = [[medir(r, k) for r in f(s, k)] for k in range(5)]; F.append([({q: np.mean([x[0][q] for x in l], 0) if l[0][0][q] is not None else None for q in MED}, l[0][1]) for l in L])
            r = resumir(F); fila(n, r); O[n] = limpio(r); O[n]["cambio"] = {}
            for q in MED:
                z = r["B"][q] - base["B"][q]; ci = np.percentile(z[1:], [2.5, 97.5]); ds = np.array(r[q]["semillas"]) - np.array(base[q]["semillas"]); lim = .02 if q.startswith("auc") else .03; O[n]["cambio"][q] = dict(dif=float(z[0]), ic95=ci.tolist(), por_semilla=ds.tolist(), respalda=bool(z[0] <= -lim and ci[1] < 0 and (ds < 0).all()))
            print(" " * 6 + " | ".join(f"{q} {c['dif']:+.3f} [{c['ic95'][0]:+.3f}, {c['ic95'][1]:+.3f}]{' RESPALDA' if c['respalda'] else ''}" for q, c in O[n]["cambio"].items()), flush=True)
        (AUD / "radar_ref_ablacion.json").write_text(json.dumps(O, indent=1, ensure_ascii=False), encoding="utf-8"); raise SystemExit
    Z = {}; NUEVOS = [q for q in NUEVOS if q[1] == 2 or sys.argv[1:] != ["n2"]]; NUEVOS += [(m.replace("xgb", "xgb256"), n) for m, n in NUEVOS if m.startswith("xgb")]
    for m, n in NUEVOS:
        Z[f"{m} N{n}"] = resumir([[medir(comite(m, n, s, k), k) for k in range(5)] for s in ((42,) if m in SIN_AZAR else SEM)]); fila(f"{m} N{n}", Z[f"{m} N{n}"])
    Z["desviación máxima (sin aprendizaje)"] = resumir([[medir(desviacion(k), k) for k in range(5)]]); fila("desviación máxima (sin aprendizaje)", Z["desviación máxima (sin aprendizaje)"])
    for n, m in VIEJOS.items():
        Z[n] = resumir([[medir(viejo(m, s, k), k) for k in range(5)] for s in ((42,) if m in ("xgboost+experto", "reglas") else SEM)]); fila(n, Z[n])
    O = dict(modelos={n: limpio(r) for n, r in Z.items()}, elegidas={f"{m} N{n}": [R.REJILLA[m][R.elegida(m, n, k)] for k in range(5)] for m, n in NUEVOS if "256" not in m}, comparacion={})
    for ref in [q for q in ("tgnnr N2", "tgnnr N1") if q in Z]:
        print(f"\n{ref} frente a cada uno (diferencia [IC 95 %] grupos a favor: veredicto)"); O["comparacion"][ref] = {}
        for n in Z:
            if n != ref:
                c = {q: frente(Z[ref], Z[n], q) for q in MED}; O["comparacion"][ref][n] = c; print(f"{n:36s} " + " | ".join(f"{q} {v['dif']:+.3f} [{v['ic95'][0]:+.3f}, {v['ic95'][1]:+.3f}] {v['grupos_a_favor']}/5 {v['veredicto']}" for q, v in c.items() if v), flush=True)
    (AUD / "radar_ref.json").write_text(json.dumps(O, indent=1, ensure_ascii=False), encoding="utf-8")
