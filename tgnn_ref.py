from __future__ import annotations

import argparse
import copy
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIR, OUT, N, T = Path("data/radar_denso"), Path("runs_radar/ref"), 17, 5
ATT = ["Blackhole", "Rank", "Version", "DIS"]; PARES = list(itertools.combinations(range(5), 2)); T0, REF, POR_SIM = 360.0, (60.0, 360.0), 200
_arb = lambda h: [dict(rasgos=r, ventanas=v, **c) for r in (1, 2, 3) for v in (1, 5) for c in h]
RF, XGB = [dict(max_depth=d, min_samples_leaf=m) for d in (12, 24) for m in (1, 5)], [dict(max_depth=d, learning_rate=l) for d in (4, 8) for l in (.05, .3)]
REJILLA = dict(tgnnr=[dict(h=h, capas=c) for h in (32, 64) for c in (1, 2)], tgcn=[dict(h=h, nodo=n) for h in (32, 64) for n in (0, 1)], rf=_arb(RF), xgb=_arb(XGB), rf_nodo=RF, xgb_nodo=XGB)
ABLACION = ["sin_mensajes", "sin_trafico", "sin_nodo", "sin_orden"]


class Datos:

    CONOCIDAS = 30

    def __init__(self):
        M = np.load(DIR / "meta.npz"); self.G, self.sim, self.w, self.t, self.inicio, self.malo, self.grupo, self.red = (M[c] for c in ("G", "sim", "w", "t", "inicio", "malo", "grupo", "red"))
        self.X, self.E, self.tab = (np.load(DIR / f"{c}.npy", mmap_mode="r") for c in ("nodo", "enl", "tab")); clase = np.array([ATT.index(g.split(":")[0]) + 1 if g.split(":")[0] in ATT else 0 if g.startswith("Leg") else 5 for g in self.G])
        s, b, fin, ini = self.sim, self.t - 10.0, self.t + 5.0, self.inicio[self.sim]; ata = b >= ini; ok = (self.w >= T - 1) & (b >= T0) & M["hay"] & (np.isnan(ini) | ata | (fin < ini)); self.y = np.where(ata, clase[s], 0).astype(np.int64)
        self.conocida = np.arange(len(self.G)) < self.CONOCIDAS; rng = np.random.default_rng(7); q = np.where(ok & self.conocida[s])[0]
        L = []
        for i in range(self.CONOCIDAS):
            for a in (False, True):
                v = q[(s[q] == i) & ((self.y[q] > 0) == a)]; L.append(rng.choice(v, POR_SIM, replace=False) if a and len(v) > POR_SIM else v)
        self.train = np.sort(np.concatenate(L)); e = np.where(ok & (self.w % 2 == 0))[0]; g = self.grupo[s[e]]; self.ev = [e[(g == k) & self.conocida[s[e]]] for k in range(5)]; self.un = [e[(g == k) & ~self.conocida[s[e]]] for k in range(5)]
        r = (self.t >= REF[0]) & (self.t + 5 <= REF[1]); self.mx, self.sx, self.me, self.se, self.uso = [], [], [], [], []
        for i in range(len(self.G)):
            v = np.where(r & (s == i))[0]; x, en = self.X[v[0]:v[-1] + 1], self.E[v[0]:v[-1] + 1]; self.mx.append(x.mean(0)); self.sx.append(x.std(0)); self.me.append(en.mean(0)); self.se.append(en.std(0)); self.uso.append((en.sum(-1) > 0).mean(0) >= .05)
        self.mx, self.sx, self.me, self.se, self.uso = map(np.stack, (self.mx, self.sx, self.me, self.se, self.uso))

    def z(self, v):

        i = self.sim[v]; return np.clip((self.X[v] - self.mx[i]) / (self.sx[i] + .3), -8, 8)

    def ze(self, v):
        i = self.sim[v]; return np.clip((self.E[v] - self.me[i]) / (self.se[i] + .3), -8, 8)

    def grafo(self, idx, nivel):

        n, X, L, P = len(idx), [], [], [0]; V = idx[:, None] + np.arange(-T + 1, 1)
        for a in range(0, n, 512):
            v = V[a:a + 512]; m, f = len(v), v.ravel(); x = self.X[f]; e = self.E[f].reshape(m, T, N, N, 2); u = (e.sum(-1) > 0); us = u.any(1)
            x = np.concatenate([x, self.z(f)], -1) if nivel == 2 else x; x = np.concatenate([x, np.broadcast_to((np.arange(N) == 0)[None, :, None], (*x.shape[:2], 1))], -1); X.append(x.reshape(m, T, N, -1).transpose(0, 2, 1, 3).astype(np.float32))
            if nivel == 2:
                uso = self.uso[self.sim[idx[a:a + 512]]]; us = us | uso; de = self.ze(f).reshape(m, T, N, N, 2)
            b, i, j = us.nonzero(); c = [e[b, :, i, j], u[b, :, i, j][..., None]] + ([de[b, :, i, j], np.repeat(uso[b, i, j][:, None, None], T, 1)] if nivel == 2 else []); L.append((i, j, np.concatenate(c, -1).astype(np.float32))); P.append(np.bincount(b, minlength=m))
        return dict(x=torch.from_numpy(np.concatenate(X)), i=torch.from_numpy(np.concatenate([q[0] for q in L])), j=torch.from_numpy(np.concatenate([q[1] for q in L])), e=torch.from_numpy(np.concatenate([q[2] for q in L])), p=np.cumsum(np.concatenate([[0], *P[1:]])))

    def tabular(self, idx, cfg):

        V = (idx[:, None] + np.arange(-T + 1, 1)) if cfg["ventanas"] == 5 else idx[:, None]; f, inv = np.unique(V, return_inverse=True); R = [self.tab[f]]
        res = lambda q: np.concatenate([q[:, 1:].mean(1), q[:, 1:].std(1), q[:, 1:].max(1), q[:, 1:].min(1), q[:, 0]], 1)
        if cfg["rasgos"] >= 2:
            e = self.E[f]; h = e > 0; n = h.sum((1, 2)); R += [res(self.X[f]), n, e.max((1, 2)), e.sum((1, 2)) / np.maximum(n, 1)]
        if cfg["rasgos"] >= 3:
            u, uso, de = self.E[f].sum(-1) > 0, self.uso[self.sim[f]], self.ze(f); R += [res(self.z(f)), (u & ~uso).sum((1, 2))[:, None], (~u & uso).sum((1, 2))[:, None], np.abs(de).sum((1, 2)), de.max((1, 2)), de.min((1, 2))]
        R = np.concatenate(R, 1).astype(np.float32)[inv.reshape(V.shape)]; return R[:, 0] if V.shape[1] == 1 else np.concatenate([R.reshape(len(idx), -1), R.mean(1)], 1)

    def por_nodo(self, idx, nivel):

        S = []
        for a in range(0, len(idx), 1024):
            v = idx[a:a + 1024]; m = len(v); f = (v[:, None] + np.arange(-T + 1, 1)).ravel(); x = np.concatenate([self.X[f], self.z(f)], -1) if nivel == 2 else self.X[f]; x = x.reshape(m, T, N, -1); u = (self.E[f].sum(-1) > 0).reshape(m, T, N, N).any(1); M = x.mean(1); q = [x[:, -1], M]
            for A in (u, u.transpose(0, 2, 1)):
                d = A.sum(2); q += [(A.astype(np.float32) @ M) / np.maximum(d, 1)[..., None], np.where(A[..., None], M[:, None], -99.).max(2)]
            q += [np.repeat(M.mean(1)[:, None], N, 1), np.repeat(M.max(1)[:, None], N, 1)]
            if nivel == 2:
                uso = self.uso[self.sim[v]]; q += [np.stack([(u & ~uso).sum(2), (~u & uso).sum(2), (u & ~uso).sum(1), (~u & uso).sum(1)], -1)]
            S.append(np.concatenate(q, -1)[:, 1:].astype(np.float32))
        return np.concatenate(S)


class Capa(nn.Module):


    def __init__(self, h, he, drop):
        super().__init__(); self.m1, self.m2, self.u, self.ln, self.d = nn.Linear(2 * h + he, h), nn.Linear(2 * h + he, h), nn.Linear(5 * h, h), nn.LayerNorm(h), nn.Dropout(drop)

    def forward(self, h, i, j, e):
        a, r = torch.cat([h[i], h[j], e], -1), [h]
        for m, k in ((F.relu(self.m1(a)), j), (F.relu(self.m2(a)), i)):
            c = torch.bincount(k, minlength=len(h)).clamp(min=1)[:, None]; z = torch.zeros(len(h), m.size(1)); r += [z.index_add(0, k, m) / c, z.scatter_reduce(0, k[:, None].expand_as(m), m, "amax")]
        return self.ln(h + self.d(F.relu(self.u(torch.cat(r, -1)))))


def mlp(a, h, b, drop=.1):
    return nn.Sequential(nn.Linear(a, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, b))


class TGNNR(nn.Module):
    def __init__(self, fn, fe, h=32, capas=2, drop=.1, quitar=""):
        super().__init__(); self.quitar = quitar; self.en, self.gn, self.nodo, self.red = nn.Linear(fn, h), nn.GRU(h, h, batch_first=True), mlp(h, h, 5), mlp(3 * h + 4, h, 5)
        if quitar != "sin_mensajes":
            self.ee, self.ge, self.capas = nn.Linear(fe, h // 2), nn.GRU(h // 2, h // 2, batch_first=True), nn.ModuleList(Capa(h, h // 2, drop) for _ in range(capas))

    def tiempo(self, lin, gru, x):
        x = F.relu(lin(x)); return x.mean(1) if self.quitar == "sin_orden" else gru(x)[1][0]

    def forward(self, x, i, j, e):
        B = len(x); h = self.tiempo(self.en, self.gn, x.flatten(0, 1))
        if self.quitar != "sin_mensajes":
            if self.quitar == "sin_trafico":
                e = torch.cat([torch.zeros_like(e[..., :2]), e[..., 2:3], torch.zeros_like(e[..., 3:5]), e[..., 5:]], -1)
            a = self.tiempo(self.ee, self.ge, e)
            for c in self.capas:
                h = c(h, i, j, a)
        zn = self.nodo(h).view(B, N, 5); H = h.view(B, N, -1); at = (zn[..., 1:] - zn[..., :1])[:, 1:].max(1).values
        return self.red(torch.cat([H.mean(1), H.max(1).values, H[:, 0], at], -1)), zn


class TGCN(nn.Module):


    def __init__(self, fn, h=32):
        super().__init__(); self.h, self.zr, self.c, self.nodo, self.red = h, nn.Linear(fn + h, 2 * h), nn.Linear(fn + h, h), nn.Linear(h, 5), nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, 5))

    def forward(self, x, i, j, e):
        B = len(x); x = x.flatten(0, 1); n = len(x); s = x.new_zeros(n, self.h); L = torch.arange(n)
        for t in range(T):
            q = e[:, t, 2] > 0; a, b = torch.cat([i[q], L]), torch.cat([j[q], L]); d = torch.bincount(b, minlength=n).float(); w = (d[a].rsqrt() * d[b].rsqrt())[:, None]; prop = lambda v: torch.zeros_like(v).index_add(0, b, v[a] * w)
            z, r = torch.sigmoid(prop(self.zr(torch.cat([x[:, t], s], -1)))).chunk(2, -1); s = (1 - z) * s + z * torch.tanh(prop(self.c(torch.cat([x[:, t], r * s], -1))))
        H = s.view(B, N, -1); return self.red(torch.cat([H.mean(1), H.max(1).values], -1)), self.nodo(s).view(B, N, 5)


def lote(g, b):
    p = g["p"]; k = np.concatenate([np.arange(p[q], p[q + 1]) for q in b]); d = torch.from_numpy(np.repeat(np.arange(len(b)), p[b + 1] - p[b]) * N); return g["x"][torch.from_numpy(b)], g["i"][k] + d, g["j"][k] + d, g["e"][k]


def valor(d, idx, P):

    from sklearn.metrics import f1_score, roc_auc_score
    y, s = d.y[idx], d.sim[idx]; A = [roc_auc_score(y[s == i] > 0, 1 - P[s == i, 0]) for i in np.unique(s) if not d.G[i].startswith("Leg")]; return float(np.mean(A) + f1_score(y, P.argmax(1), average="macro")) / 2


def entrenar(d, modelo, nivel, cfg, par, semilla, quitar="", epocas=40, paciencia=8, voz=False):
    a, b = par; tr = d.train[~np.isin(d.grupo[d.sim[d.train]], par)]; y = d.y[tr]; torch.manual_seed(semilla); rng = np.random.default_rng(semilla); g = d.grafo(tr, nivel); fn, fe = g["x"].shape[-1], g["e"].shape[-1]
    red = TGNNR(fn, fe, cfg["h"], cfg["capas"], quitar=quitar) if modelo == "tgnnr" else TGCN(fn, cfg["h"]); lam = 0. if quitar == "sin_nodo" or cfg.get("nodo") == 0 else 1.
    Y = torch.from_numpy(y); yn = torch.zeros(len(tr), N, dtype=torch.long); m = np.where(y > 0)[0]; yn[m, d.malo[d.sim[tr[m]]]] = Y[m]; wc = torch.from_numpy(len(y) / (5 * np.bincount(y, minlength=5))).float(); wn = torch.tensor([1., 10, 10, 10, 10])
    op = torch.optim.Adam(red.parameters(), 1e-3, weight_decay=1e-4); V = {k: d.grafo(d.ev[k], nivel) for k in par}; mejor, sin = {k: (-1., None) for k in par}, {k: 0 for k in par}

    def pred(G):
        red.eval(); R = []
        with torch.no_grad():
            for q in range(0, len(G["x"]), 512):
                o, z = red(*lote(G, np.arange(q, min(q + 512, len(G["x"]))))); R.append((torch.softmax(o, -1), 1 - torch.softmax(z, -1)[..., 0]))
        return [torch.cat(r).numpy().astype(np.float32) for r in zip(*R)]
    for ep in range(epocas):
        red.train(); o = rng.permutation(len(tr)); per = 0.
        for q in range(0, len(o) - 32, 64):
            B = o[q:q + 64]; s, z = red(*lote(g, B)); L = F.cross_entropy(s, Y[B], weight=wc) + (lam * F.cross_entropy(z.flatten(0, 1), yn[B].flatten(), weight=wn) if lam else 0.); op.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(red.parameters(), 1.); op.step(); per += L.item()
        for k in par:
            v = valor(d, d.ev[k], pred(V[k])[0]); sin[k] = 0 if v > mejor[k][0] else sin[k] + 1
            if v > mejor[k][0]:
                mejor[k] = (v, copy.deepcopy(red.state_dict()), ep)
        if voz:
            print(f"  época {ep + 1} pérdida {per / (len(o) // 64):.3f} validación {[round(mejor[k][0], 3) for k in par]}", flush=True)
        if min(sin.values()) >= paciencia:
            break
    R = {}
    for prueba, val in ((b, a), (a, b)):
        red.load_state_dict(mejor[val][1]); P, Q = pred(V[prueba]); Pu, Qu = pred(d.grafo(d.un[prueba], nivel)); R[prueba] = dict(val=mejor[val][0], ep=mejor[val][2], P=P, Q=Q, Pu=Pu, Qu=Qu)
    return R, {k: mejor[v][1] for k, v in ((b, a), (a, b))}


def arboles(d, modelo, nivel, cfg, par, semilla):
    a, b = par; tr = d.train[~np.isin(d.grupo[d.sim[d.train]], par)]; y = d.y[tr]; nodo = modelo.endswith("_nodo"); h = {k: v for k, v in cfg.items() if k not in ("rasgos", "ventanas")}; ent = (lambda i: d.por_nodo(i, nivel)) if nodo else (lambda i: d.tabular(i, cfg)); X = ent(tr)
    if nodo:
        Yn = np.zeros((len(tr), N), int); m = np.where(y > 0)[0]; Yn[m, d.malo[d.sim[tr[m]]]] = y[m]; X, yy = X.reshape(-1, X.shape[-1]), Yn[:, 1:].ravel(); w = np.where(yy > 0, 10., 1.)
    else:
        yy = y; w = (len(y) / (5 * np.bincount(y, minlength=5)))[y]
    if modelo.startswith("rf"):
        from sklearn.ensemble import RandomForestClassifier
        M = RandomForestClassifier(200, n_jobs=1, random_state=semilla, **h).fit(X, yy, w); f = lambda x, r: M.predict_proba(x)
    else:
        import xgboost as xg
        D = xg.DMatrix(X, yy, weight=w); M = xg.train(dict(objective="multi:softprob", num_class=5, nthread=1, tree_method="hist", max_bin=64, seed=semilla, **h), D, 300); f = lambda x, r: M.predict(xg.DMatrix(x), iteration_range=(0, r))

    def pred(x, r):
        if not nodo:
            return f(x, r).astype(np.float32), np.zeros((len(x), 0), np.float32)
        p = f(x.reshape(-1, x.shape[-1]), r).reshape(len(x), N - 1, 5); s = p[..., 0].argmin(1); return p[np.arange(len(x)), s].astype(np.float32), np.concatenate([np.zeros((len(x), 1)), 1 - p[..., 0]], 1).astype(np.float32)
    E = {k: ent(d.ev[k]) for k in par}; R = {}
    for prueba, val in ((b, a), (a, b)):
        v, r = max((valor(d, d.ev[val], pred(E[val], r)[0]), -r) for r in ((300,) if modelo.startswith("rf") else (25, 50, 100, 200, 300))); P, Q = pred(E[prueba], -r); Pu, Qu = pred(ent(d.un[prueba]), -r); R[prueba] = dict(val=v, ep=-r, P=P, Q=Q, Pu=Pu, Qu=Qu)
    return R


_D = []


def ruta(modelo, nivel, c, semilla, par, quitar=""):
    return OUT / f"{modelo}_N{nivel}{quitar and '_' + quitar}" / f"c{c}" / f"s{semilla}" / f"p{par[0]}{par[1]}.npz"


def correr(job):
    f = ruta(*job); f.parent.mkdir(parents=True, exist_ok=True); candado = f.with_suffix(".lock")
    if f.exists():
        return f"(ya) {f}"
    try:
        os.close(os.open(candado, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return f"(en curso) {f}"
    try:
        return _correr(job, f)
    finally:
        candado.unlink(missing_ok=True)


def _correr(job, f):
    modelo, nivel, c, semilla, par, quitar = job
    if not _D:
        import psutil
        torch.set_num_threads(1); torch.set_flush_denormal(True); psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); _D.append(Datos())
    t = time.time(); cfg = REJILLA[modelo][c]; (R, pesos) = entrenar(_D[0], modelo, nivel, cfg, par, semilla, quitar) if modelo in ("tgnnr", "tgcn") else (arboles(_D[0], modelo, nivel, cfg, par, semilla), None); tmp = f.with_suffix(".tmp.npz")
    if pesos:
        torch.save(pesos, f.with_suffix(".pt"))
    np.savez(tmp, segundos=time.time() - t, **{f"{q}_{k}": v for k, r in R.items() for q, v in r.items()}); tmp.replace(f); return f"OK {f.relative_to(OUT)} {cfg} {time.time() - t:.0f} s | validación {[round(r['val'], 3) for r in R.values()]} épocas/rondas {[r['ep'] for r in R.values()]}"


def elegida(modelo, nivel, k, quitar=""):

    n = [i for i, c in enumerate(REJILLA[modelo]) if c.get("rasgos", 0) <= nivel + 1]; v = [np.mean([float(np.load(ruta(modelo, nivel if modelo not in ("rf", "xgb") else 0, i, 42, p))[f"val_{k}"]) for p in PARES if k in p]) for i in n]; return n[int(np.argmax(v))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("que", choices=["correr"]); ap.add_argument("--modelos", nargs="+", required=True); ap.add_argument("--niveles", nargs="+", type=int, default=[1, 2]); ap.add_argument("--semillas", nargs="+", type=int, default=[42]); ap.add_argument("--elegidas", action="store_true"); ap.add_argument("--ablacion", action="store_true"); ap.add_argument("--par", type=int, default=7); ap.add_argument("--invertir", action="store_true", help="empieza por el final de la lista, para repartirla entre dos procesos"); a = ap.parse_args(); J = []
    for m in a.modelos:
        arb = m in ("rf", "xgb"); nv = [0] if arb else a.niveles
        for n in nv:
            for q in (ABLACION if a.ablacion else [""]):
                for s in a.semillas:
                    if a.elegidas or a.ablacion:
                        J += sorted({(m, n, elegida(m, l, k), s, p, q) for l in (a.niveles if arb else [n]) for k in range(5) for p in PARES if k in p})
                    else:
                        J += [(m, n, c, s, p, q) for c in range(len(REJILLA[m])) for p in PARES]
    J = [j for j in dict.fromkeys(J) if not ruta(*j).exists()][::-1 if a.invertir else 1]; print(len(J), "corridas", flush=True)
    with ProcessPoolExecutor(a.par) as ex:
        for r in as_completed([ex.submit(correr, j) for j in J]):
            print(r.result(), flush=True)
    print("FIN")
