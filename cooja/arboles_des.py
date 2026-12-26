import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(RAIZ), str(RAIZ / "cooja")]
import numpy as np

import entrena as E

EXTREMO, G_N = float(os.environ.get("EXTREMO", 0)), 17; R, _D = E.R, []; RADAR = "--radar" in sys.argv; OUT = Path("runs_radar/des") if RADAR else E.OUT
if RADAR:
    R.DIR = Path("data/radar_denso")


class Vista:


    def __init__(self, base, orig, n, v=None, valor=None):
        self.base, self.orig, self.n, self.v, self.valor = base, orig, n, v, valor

    def __getitem__(self, f):
        f = np.asarray(f); x = np.array(self.base[self.orig[f]])
        if self.v is not None:
            m = np.nonzero(f >= self.n); k = f[m] - self.n; x[(*m, self.v[k])] = self.valor[k]
        return x


def ampliar(d):
    from dos_vistas import sorteo
    y = d.y[d.train]; gr = d.grupo[d.sim[d.train]]; a, v, q, w, c = sorteo(y, gr); n, S, m = len(d.y), len(d.G), len(a); cinco = np.arange(-R.T + 1, 1); A, Q = d.train[a][:, None] + cinco, d.train[q][:, None] + cinco; sa, sq = d.sim[d.train[a]], d.sim[d.train[q]]
    orig = np.r_[np.arange(n), A.ravel()]; valor = np.asarray(d.X[Q.ravel()])[np.arange(5 * m), np.repeat(w, 5)]
    for k in ("mx", "sx"):
        z = getattr(d, k)[sa].copy(); z[np.arange(m), v] = getattr(d, k)[sq, w]; setattr(d, k, np.concatenate([getattr(d, k), z]))
    if hasattr(d, "ausente"):
        z = d.ausente[sa].copy(); z[np.arange(m), v] = d.ausente[sq, w]; d.ausente = np.concatenate([d.ausente, z])
    if EXTREMO:
        r = np.random.default_rng(6); k = np.sort(r.choice(m, int(m * EXTREMO), replace=False)); n_, f = len(k), 9; C = r.random((n_, f)).argsort(1) < r.integers(1, 4, n_)[:, None]; dz = C * r.uniform(3, 8, (n_, f)) * r.choice([-1, 1], (n_, f)); i, u = sa[k], v[k]; o = np.asarray(d.X[A[k].ravel()]).reshape(n_, 5, G_N, -1)[np.arange(n_), :, u]
        m0 = o.mean(1); m0[:, 6] = 9; nu = o + (np.where(m0 < .3, np.abs(dz), dz) * (d.sx[i, u] + .3)).astype(np.float32)[:, None]; nu[..., [0, 1, 2, 3, 4, 5, 7, 8]] = nu[..., [0, 1, 2, 3, 4, 5, 7, 8]].clip(0); valor = valor.reshape(m, 5, -1).copy(); valor[k] = nu; valor = valor.reshape(5 * m, -1)
        for e_ in ("mx", "sx", "ausente"):
            getattr(d, e_)[S + k, u] = getattr(d, e_)[i, u]
    for k in ("me", "se", "uso", "grupo"):
        setattr(d, k, np.concatenate([getattr(d, k), getattr(d, k)[sa]]))
    d.malo = np.r_[d.malo, v]; d.sim = np.r_[d.sim, S + np.repeat(np.arange(m), 5)]; d.y = np.r_[d.y, np.repeat(c, 5)]; d.X, d.E, d.tab = Vista(d.X, orig, n, np.repeat(v, 5), valor), Vista(d.E, orig, n), Vista(d.tab, orig, n); d.train = np.r_[d.train, n + 5 * np.arange(m) + 4]; return d


def una(j):
    m, sm, s, p = j; f = OUT / f"{m}_fab{'_sm' * sm}" / f"s{s}" / f"p{p[0]}{p[1]}.npz"
    if f.exists():
        return f"(ya) {f}"
    if not _D:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); _D.append(ampliar((E.Datos.__mro__[1] if RADAR else E.Datos)()))
    t = time.time(); r = R.arboles(_D[0], m, 1 if sm else 2, R.REJILLA[m][(E.FIJA1 if sm else E.FIJA)[m]], p, s); f.parent.mkdir(parents=True, exist_ok=True); t_ = f.with_suffix(".tmp.npz"); np.savez_compressed(t_, **{f"{x}_{k}": r[k][x] for k in p for x in ("P", "Q", "Pu", "Qu")}, **{f"{x}_{k}": 1 - r[v][y][:, 0] for k, v in (p, p[::-1]) for x, y in (("Sv", "P"), ("Svu", "Pu"))}); t_.replace(f); return f"OK {f} {time.time() - t:.0f} s"


def comprueba():

    import torch
    import gpu as G
    import dos_vistas as V
    from dos_vistas import fabrica
    d = (E.Datos.__mro__[1] if RADAR else E.Datos)(); n = len(d.train); y = d.y[d.train]; V.SX[:] = d.sx[d.sim[d.train]], (d.ausente[d.sim[d.train]] if hasattr(d, "ausente") else np.zeros((n, G.N), bool)); g = G.rellena(d.grafo(d.train, 2)); h, y2, yn, gr = fabrica(g, y, np.zeros((n, G.N), int), d.grupo[d.sim[d.train]]); d = ampliar(d); k = d.grafo(d.train[n:], 2); x = h["x"][n:].cpu()
    print("ventanas", n, "fabricadas", len(d.train) - n, "| x igual:", float((x - k["x"]).abs().max()), "| y igual:", (d.y[d.train] == y2).all(), "| grupo igual:", (d.grupo[d.sim[d.train]] == gr).all(), "| nodo igual:", (yn[n:].argmax(1) == d.malo[d.sim[d.train[n:]]]).all(), "| enlaces por ventana iguales:", bool((h["hay"][n:].sum(1).cpu().numpy() == np.diff(k["p"])).all()))


if __name__ == "__main__":
    if "comprueba" in sys.argv:
        comprueba(); sys.exit()
    SOLO = os.environ.get("SOLO", "").split(); P = int(sys.argv[sys.argv.index("--par") + 1]) if "--par" in sys.argv else 6; J = [(m, sm, s, p) for m, sm in (("rf", 0), ("rf_nodo", 0), ("rf", 1), ("xgb", 0)) for s in (E.SEM if m != "xgb" else (42,)) for p in R.PARES if not SOLO or m in SOLO]
    with ProcessPoolExecutor(P) as ex:
        for r in as_completed([ex.submit(una, j) for j in J]):
            print(r.result(), flush=True)
    print("FIN")
