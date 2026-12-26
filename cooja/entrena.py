from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(RAIZ), str(RAIZ / "audit_scripts")]
import tgnn_ref as R

FIJA = dict(tgnnr=3, tgcn=2, rf=23, xgb=18, rf_nodo=3, xgb_nodo=3); SEM, POR, NO_VISTO = tuple(map(int, os.environ.get("COOJA_SEMILLAS", "42 43 44").split())), 60, "Reparacion"
SM, FIJA1 = "sin_memoria", dict(tgnnr=2, tgcn=2, rf=11, xgb=9, rf_nodo=1)
TODO = [("tgnnr", ""), ("tgcn", ""), ("rf", ""), ("rf_nodo", ""), ("xgb", ""), ("xgb_nodo", ""), ("tgnnr", "sin_mensajes"), ("tgnnr", "sin_orden"), *((m, SM) for m in FIJA1), ("tgcn_paper", SM)]; _D = []
R.DIR, OUT = Path(os.environ.get("COOJA_DENSO", "data/cooja/denso")), Path(os.environ.get("COOJA_CORRIDAS", "runs_cooja"))


class Datos(R.Datos):


    def __init__(self):
        M = np.load(R.DIR / "meta.npz"); self.CONOCIDAS = 5 * len(np.unique(M["red"])); super().__init__(); s, self.cambio = self.sim, M["cambio"]; self.es = np.isfinite(self.cambio); self.tipo = np.array([g.split("~")[1] if "~" in g else "" for g in self.G])
        self.tras = np.where(self.es[s] & (self.w >= R.T - 1) & M["hay"] & (self.t - 10.0 >= np.nan_to_num(self.cambio[s], nan=1e9)))[0]; r = np.random.default_rng(11)
        self.train = np.sort(np.r_[self.train, np.concatenate([r.choice(v, POR, replace=False) for i in np.where(self.es & ~np.isin(self.tipo, [NO_VISTO, *os.environ.get("COOJA_QUITA", "").split()]))[0] for v in [self.tras[s[self.tras] == i]]])])
        self.ausente = (np.abs(self.mx).sum(-1) == 0) if os.environ.get("COOJA_AUSENTE") else np.zeros(self.mx.shape[:2], bool)

    def z(self, v):
        return np.where(self.ausente[self.sim[v]][..., None], 0, super().z(v))

    def ze(self, v):
        a = self.ausente[self.sim[v]]; return np.where((a[:, :, None] | a[:, None, :])[..., None], 0, super().ze(v))


R.Datos = Datos
R.elegida = lambda m, n, k, quitar="": FIJA[m]


def ruta(m, q, s, p):
    return OUT / f"{m}{q and '_' + q}" / f"s{s}" / f"p{p[0]}{p[1]}.npz"


def una(j):
    m, q, s, par = j; f = ruta(*j)
    if not _D:
        import psutil
        R.torch.set_num_threads(1); R.torch.set_flush_denormal(True); psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10); _D.append(Datos())
    nv = 1 if q == SM else 2; d, cfg, t, o = _D[0], R.REJILLA[m][(FIJA1 if q == SM else FIJA)[m]], time.time(), {}
    if m in ("tgnnr", "tgcn"):
        W = R.entrenar(d, m, nv, cfg, par, s, "" if q == SM else q, epocas=int(os.environ.get("COOJA_EPOCAS", 40)))[1]; g = {(k, n): d.grafo(i[k], nv) for k in par for n, i in (("e", d.ev), ("u", d.un))}; fn, fe = g[par[0], "e"]["x"].shape[-1], g[par[0], "e"]["e"].shape[-1]

        def pred(red, G):
            L = []
            with R.torch.no_grad():
                for i in range(0, len(G["x"]), 512):
                    a, z = red(*R.lote(G, np.arange(i, min(i + 512, len(G["x"]))))); L.append((R.torch.softmax(a, -1), 1 - R.torch.softmax(z, -1)[..., 0]))
            return [R.torch.cat(x).numpy().astype(np.float32) for x in zip(*L)]
        for k, v in (par, par[::-1]):
            red = R.TGNNR(fn, fe, cfg["h"], cfg["capas"], quitar="" if q == SM else q) if m == "tgnnr" else R.TGCN(fn, cfg["h"]); red.load_state_dict(W[k]); red.eval(); (P, Q), (Pu, Qu) = pred(red, g[k, "e"]), pred(red, g[k, "u"]); o |= {f"P_{k}": P, f"Q_{k}": Q, f"Pu_{k}": Pu, f"Qu_{k}": Qu, f"Sv_{k}": 1 - pred(red, g[v, "e"])[0][:, 0], f"Svu_{k}": 1 - pred(red, g[v, "u"])[0][:, 0]}
    else:
        r = R.arboles(d, m, nv, cfg, par, s)
        for k, v in (par, par[::-1]):
            o |= {f"{x}_{k}": r[k][x] for x in ("P", "Q", "Pu", "Qu")} | {f"Sv_{k}": 1 - r[v]["P"][:, 0], f"Svu_{k}": 1 - r[v]["Pu"][:, 0]}
    f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(".tmp.npz"); np.savez_compressed(tmp, **o); tmp.replace(f); return f"OK {f.relative_to(OUT)} {time.time() - t:.0f} s"


UNA = set()
SIN_NODO = set()
ENSAYO = "COOJA_OTRAS" in os.environ
MED = dict(conocidos=.03, desconocidos=.03, macro_f1=.05, atacante=.05, cambio_con=.03, cambio_des=.03)


def archivos(m, q, s, p):

    return [(ruta(m, q, s, p), "")]


def tabla(B=1000, un=None):
    import alarmas_ref as A
    import tabla_ref as Q
    d, rng, UN = Q.d, np.random.default_rng(0), un or Q.UN; Q.B = B; ata = lambda i: d.G[i].split(":")[0]; We, Wu = [Q.pesos(e, rng) for e in d.ev], [Q.pesos(e, rng) for e in d.un]; limpia = {int(d.red[i]): i for i, g in enumerate(d.G) if ata(i) == "Legitimate" and not d.es[i]}; cambios = [t for t in dict.fromkeys(d.tipo) if t]; nr = len(limpia)
    S = [([i for i in np.unique(d.sim[d.ev[k]]) if ata(i) in R.ATT], [i for i in np.unique(d.sim[d.un[k]]) if ata(i) in UN]) for k in range(5)]; tras = [d.es[d.sim[u]] & (d.t[u] - 10 >= np.nan_to_num(d.cambio[d.sim[u]], nan=1e9)) for u in d.un]

    def comite(m, q, s, k):
        L = [(sum(p) - k, np.load(f), v) for p in R.PARES if k in p and ((m, q) not in UNA or sum(p) - k == (k + 1) % 5) for f, v in archivos(m, q, s, p)]; P, N, Pu, Nu = (np.mean([z[f"{x}{v}_{k}"] for _, z, v in L], 0) for x in ("P", "Q", "Pu", "Qu")); return dict(s=1 - P[:, 0], p=P.argmax(1), su=1 - Pu[:, 0], q=N[:, 1:] if N.shape[1] and (m, q) not in SIN_NODO else None, qu=Nu[:, 1:] if Nu.shape[1] and (m, q) not in SIN_NODO else None, otros=[] if ENSAYO else [(g, z[f"Sv{v}_{k}"], z[f"Svu{v}_{k}"]) for g, z, v in L])

    def desv(k):
        r = Q.desviacion(k); return dict(r, otros=[] if ENSAYO else [(v, *(Q.desviacion(v)[x] for x in ("s", "su"))) for v in range(5) if v != k])
    une = lambda a, b, wa, wb: Q.auc(np.r_[np.ones(len(a)), np.zeros(len(b))] > 0, np.r_[a, b], np.hstack([wa, wb]))

    def medir(r, k):
        e, u = d.ev[k], d.un[k]; y, yu, se, su = d.y[e] > 0, d.y[u] > 0, d.sim[e], d.sim[u]; o, det = {}, {}; neg = r["su"][tras[k]]
        for n, L, z, yy, ss, W in (("conocidos", S[k][0], r["s"], y, se, We[k]), ("desconocidos", S[k][1], r["su"], yu, su, Wu[k])):
            G, C, H, V = [], [], [], []
            for i in L:
                j = (ss == i) & yy; g = (se == limpia[int(d.red[i])]) & (d.t[e] - 10 >= d.inicio[i]); G.append(une(z[j], r["s"][g], W[:, j], We[k][:, g])); C.append(une(z[j], neg, W[:, j], Wu[k][:, tras[k]])); V.append(Q.auc(yy[ss == i], z[ss == i], W[:, ss == i])); det.setdefault(n, {}).setdefault(ata(i), []).append(float(G[-1][0])); q = det.setdefault("red", {}).setdefault(int(d.red[i]), {})
                q.setdefault(n, []).append(float(G[-1][0])); q.setdefault("cambio_" + n[:3], []).append(float(C[-1][0]))
                if r["q"] is not None:
                    h = Q.acierto((r["q"] if n == "conocidos" else r["qu"])[j], np.full(j.sum(), d.malo[i] - 1)); w = W[:, j]; H.append((w * h).sum(1) / w.sum(1)); q.setdefault("atacante" if n == "conocidos" else "atacante_des", []).append(float(H[-1][0]))
            o[n], o["cambio_" + n[:3]], o["previo_" + n[:3]] = np.mean(G, 0), np.mean(C, 0), np.mean(V, 0); o["atacante" if n == "conocidos" else "atacante_des"] = np.mean(H, 0) if H else None
        o["macro_f1"] = Q.f1(d.y[e], r["p"], We[k]) if r["p"] is not None else None
        for a in det["red"] if r["p"] is not None else []:
            j = d.red[se] == a; det["red"][a]["macro_f1"] = [float(Q.f1(d.y[e][j], r["p"][j], np.ones((1, j.sum())))[0])]
        tp = np.r_[r["s"][y], r["su"][yu]]; det["por_cambio"] = {c: float(une(tp, z, np.ones((1, len(tp))), np.ones((1, len(z))))[0]) for c in cambios for z in [r["su"][tras[k] & (d.tipo[su] == c)]]}; return o, det

    def alarmas(K, tol):

        con = des = 0; cam, falsas = {c: 0 for c in cambios}, set()
        for k, r in enumerate(K):
            mx = lambda e, s, f: max((float(m[n].max()) for i, (t, m, n, _) in A.series(e, s).items() if f(i) and n.any()), default=-np.inf); tau = max(max(mx(d.ev[v], s, lambda i: True), mx(d.un[v], su, lambda i: d.es[i] and d.tipo[i] != NO_VISTO) if tol else -np.inf) for v, s, su in r["otros"]) if r["otros"] else np.inf
            for e, s in ((d.ev[k], r["s"]), (d.un[k], r["su"])):
                for i, (t, m, n, _) in A.series(e, s).items():
                    on = m > tau
                    if d.es[i]:
                        cam[d.tipo[i]] += int((on & (t >= d.cambio[i])).any())
                    elif (on & n).any():
                        falsas.add(int(d.red[i]))
                    elif (on & ~n).any():
                        con += ata(i) in R.ATT; des += ata(i) in UN
        return dict(conocidos=con, desconocidos=des, redes_falsas=len(falsas), cambios=cam)
    def por_red(F):

        R_ = {}
        for a, m in ((a, m) for L in F for _, det in L for a, m in det["red"].items()):
            for c, v in m.items():
                R_.setdefault(c, {}).setdefault(a, []).append(np.mean(v))
        return {c: {a: float(np.mean(v)) for a, v in sorted(q.items())} for c, q in R_.items()}

    def entre_redes(a, b):

        from scipy.stats import t as T_, ttest_1samp
        z = np.array([a[i] - b[i] for i in a]); n, m, e = len(z), float(z.mean()), float(z.std(ddof=1)); h = float(T_.ppf(.975, n - 1)) * e / n ** .5; return dict(redes=n, a_favor=int((z > 0).sum()), dif=m, de=e, ic95=[m - h, m + h], p=float(ttest_1samp(z, 0).pvalue))

    def holm(p):

        o, r, m = sorted(p, key=p.get), {}, 0.
        for i, n in enumerate(o):
            m = max(m, min(1., (len(o) - i) * p[n])); r[n] = m
        return r
    X, O = {}, dict(redes=nr, modelos={}, regla={}, modulos={})
    for m, q in [("desviacion", ""), *TODO]:
        n = f"{m}{q and ' ' + q}"; sem = (42,) if m == "desviacion" or m.startswith("xgb") else SEM
        try:
            K = [[desv(k) if m == "desviacion" else comite(m, q, s, k) for k in range(5)] for s in sem]
        except (FileNotFoundError, KeyError) if ENSAYO else FileNotFoundError as x:
            print("falta", n, x); continue
        F = [[medir(r, k) for k, r in enumerate(L)] for L in K]; X[n] = {c: np.array([[g[0][c] for g in L] for L in F]) if F[0][0][0][c] is not None else None for c in F[0][0][0]}; junta = lambda q2: {a: float(np.mean([v for L in F for g in L for v in np.atleast_1d(g[1][q2][a])])) for a in F[0][0][1][q2]}
        O["modelos"][n] = dict(medidas={c: dict(valor=float(v[..., 0].mean()), ic95=np.percentile(v.mean((0, 1))[1:], [2.5, 97.5]).tolist(), semillas=v[..., 0].mean(1).tolist(), grupos=v[..., 0].mean(0).tolist()) for c, v in X[n].items() if v is not None}, por_red=por_red(F), por_ataque=junta("conocidos") | junta("desconocidos"), por_cambio=junta("por_cambio"),
                               alarmas={u: {c: float(np.mean([a[c] for a in AL])) for c in ("conocidos", "desconocidos", "redes_falsas")} | {"cambios": {c: float(np.mean([a["cambios"][c] for a in AL])) for c in cambios}} for u, t in (("estricto", False), ("tolerante", True)) for AL in [[alarmas(L, t) for L in K]]})
        z = O["modelos"][n]; print(f"{n:22s} " + "  ".join(f"{c} {v['valor']:.3f}" for c, v in z["medidas"].items()) + " | " + " | ".join(f"{u}: {a['conocidos']:.1f}/{4 * nr} {a['desconocidos']:.1f}/{4 * nr}, redes {a['redes_falsas']:.1f}/{nr}, cambios {sum(a['cambios'].values()):.1f}/{len(cambios) * nr}" for u, a in z["alarmas"].items()), flush=True)
    for n in X if "tgnnr" in X else []:
        if n == "tgnnr":
            continue
        mod = n.startswith("tgnnr"); T = O["modulos" if mod else "regla"].setdefault(n, {})
        for c in MED:
            a, b = (n, "tgnnr") if mod else ("tgnnr", n); x, y = X[a][c], X[b][c]
            if x is None or y is None:
                continue
            z = x.mean((0, 1)) - y.mean((0, 1)); T[c] = dict(entre_redes=entre_redes(O["modelos"][a]["por_red"][c], O["modelos"][b]["por_red"][c]), grupos=(x[..., 0].mean(0) - y[..., 0].mean(0)).tolist(), dif_tabla=float(z[0]), ic95_bloques=np.percentile(z[1:], [2.5, 97.5]).tolist()) | (dict(semillas=(x[..., 0].mean(1) - y[..., 0].mean(1)).tolist()) if mod else {})
    for fam, sm in (("regla", False), ("regla", True), ("modulos", None)):
        for c, mg in MED.items():
            q = {n: v[c] for n, v in O[fam].items() if c in v and sm in (None, n.endswith(SM))}
            for n, p in holm({n: v["entre_redes"]["p"] for n, v in q.items()}).items():
                v, r, g = q[n], q[n]["entre_redes"], np.array(q[n]["grupos"]); d_, (lo, hi) = r["dif"], r["ic95"]; r["p_holm"] = p
                if fam == "modulos":
                    v["respalda"] = bool(d_ <= -(.03 if mg == .05 else .02) and p < .05 and max(v["semillas"]) < 0)
                else:
                    v["veredicto"] = "supera" if d_ >= mg and p < .05 and (g > 0).sum() >= 4 else "pierde" if d_ <= -mg and p < .05 and (g < 0).sum() >= 4 else "empata" if -mg < lo and hi < mg else "no concluyente"
        for n, T in ((n, T) for n, T in O[fam].items() if sm in (None, n.endswith(SM))):
            print(f"  {'sin el módulo' if fam == 'modulos' else 'T-GNN-R frente a'} {n:20s} " + " | ".join(f"{c} {r['dif']:+.3f} [{r['ic95'][0]:+.3f}; {r['ic95'][1]:+.3f}] {r['a_favor']}/{r['redes']} redes p={r['p_holm']:.3f} {v.get('veredicto', 'RESPALDADO' if v.get('respalda') else 'no respaldado')}" for c, v in T.items() for r in [v["entre_redes"]]))
    f = Path(os.environ.get("COOJA_TABLA", "results/_audit/cooja_ref.json")); f.write_text(json.dumps(O, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("que", choices=["correr", "tabla"]); a.add_argument("--par", type=int, default=10); a.add_argument("--modelos", nargs="+"); a = a.parse_args()
    if a.que == "tabla":
        tabla()
    else:
        J = [(m, q, s, p) for m, q in TODO if m != "tgcn_paper" and (not a.modelos or f"{m}{q and '_' + q}" in a.modelos) for s in ((42,) if m.startswith("xgb") else SEM) for p in R.PARES]; J = [j for j in J if not ruta(*j).exists()]; print(len(J), "corridas", flush=True)
        with ProcessPoolExecutor(a.par) as ex:
            for r in as_completed([ex.submit(una, j) for j in J]):
                print(r.result(), flush=True)
        print("FIN")
