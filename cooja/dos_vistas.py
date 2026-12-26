import os
import sys
import time
from pathlib import Path

import gpu as G
import numpy as np
import torch

import entrena as E

PROB, base = float(os.environ.get("PROB", .5)), G.Pila.__call__


def borra(g, m, f):

    x, e = g["x"], g["e"]; k = m[:, :, None, None, None]; return {**g, "x": torch.cat([x[..., :f], x[..., f:2 * f] * k, x[..., 2 * f:]], -1), "e": torch.cat([e[..., :3], e[..., 3:] * k], -1)}


GRAFO = float(os.environ.get("GRAFO", 0))
MIRA = dict(con=(1, 1), sin=(0, 1), solo=(1, 0), nada=(0, 0))
JUNTA = ["con"] + ["sin"] * (PROB > 0 and not GRAFO) + ["solo"] * (GRAFO > 0) if PROB < 1 else ["sin"] + ["nada"] * (GRAFO > 0)


def llamar(self, g):
    f = (g["x"].shape[-1] - 1) // 2; M, B = g["x"].shape[:2]; u = torch.ones(M, B, device=g["x"].device); quita = lambda m, k: {**borra(g, m, f), "hay": g["hay"] * k[:, :, None]}
    if self.entrena:
        return base(self, quita((torch.rand_like(u) > PROB).float(), (torch.rand_like(u) > GRAFO).float() if GRAFO else u))
    L = [base(self, quita(u * MIRA[v][0], u * MIRA[v][1])) for v in ([G.VISTA[0]] if G.VISTA[0] else JUNTA)]; return L[0] if len(L) == 1 else tuple(torch.log(torch.stack([torch.softmax(a, -1) for a in A]).mean(0).clamp(min=1e-12)) for A in zip(*L))


def sorteo(y, gr):

    r = np.random.default_rng(5); n = np.where(y == 0)[0]; a = r.choice(n, int(len(n) * float(os.environ.get("PARTE", .2))), replace=False); sirve = y == 0 if os.environ.get("DONANTE") == "normal" else y >= 0; q = np.zeros(len(a), int)
    for k in np.unique(gr):
        m = gr[a] == k; q[m] = r.choice(np.where((gr == k) & sirve)[0], m.sum())
    return a, r.integers(1, G.N, len(a)), q, r.integers(1, G.N, len(a)), r.integers(1, 5, len(a))


EXTREMO, SX = float(os.environ.get("EXTREMO", 0)), [None, None]


def extremos(g, x, a, v):

    assert len(SX[0]) == len(g["x"]); r = np.random.default_rng(6); k = np.sort(r.choice(len(a), int(len(a) * EXTREMO), replace=False)); f = (x.shape[-1] - 1) // 2; n = len(k); C = r.random((n, f)).argsort(1) < r.integers(1, 4, n)[:, None]; dz = C * r.uniform(3, 8, (n, f)) * r.choice([-1, 1], (n, f)); T = lambda z: torch.from_numpy(np.asarray(z, np.float32)).to(x.device)
    o = g["x"][torch.from_numpy(a[k]).to(x.device), torch.from_numpy(v[k]).to(x.device)].clone(); esc = SX[0][a[k], v[k]] + .3; cr = o[..., :f]; m0 = cr.mean(1).cpu().numpy(); m0[:, 6] = 9; dz = np.where(m0 < .3, np.abs(dz), dz); nu = cr + T(dz * esc)[:, None]; nu = torch.cat([nu[..., :6].clamp(min=0), nu[..., 6:7], nu[..., 7:].clamp(min=0)], -1)
    z = (o[..., f:2 * f] + (nu - cr) / T(esc)[:, None]).clamp(-8, 8) * T(~SX[1][a[k], v[k]])[:, None, None]; x[torch.from_numpy(k).to(x.device), torch.from_numpy(v[k]).to(x.device)] = torch.cat([nu, z, o[..., 2 * f:]], -1); return x


def fabrica(g, y, yn, gr):

    a, v, q, w, c = sorteo(y, gr); assert (gr[a] == gr[q]).all(); T = lambda z: torch.from_numpy(z).to(G.DEV); x = g["x"][T(a)].clone(); x[T(np.arange(len(a))), T(v)] = g["x"][T(q), T(w)]; x = extremos(g, x, a, v) if EXTREMO else x; m = np.zeros((len(a), G.N), int); m[np.arange(len(a)), v] = c
    return {k: torch.cat([z, x if k == "x" else z[T(a)]]) for k, z in g.items()}, np.r_[y, c], np.r_[yn, m], np.r_[gr, gr[a]]


if __name__ == "__main__":
    A = [x for x in sys.argv[1:] if x != "--radar"]; radar = "--radar" in sys.argv; G.Pila.__call__ = llamar; G.VISTAS += list(MIRA) if GRAFO else ["con", "sin"]; nombre, quitar = A[0], (A[1:] + [""])[0]; torch.set_num_threads(2)
    if radar:
        G.R.DIR = Path("data/radar_denso"); E.OUT = Path("runs_radar/des")
    d = (E.Datos.__mro__[1] if radar else E.Datos)(); SX[:] = d.sx[d.sim[d.train]], (d.ausente[d.sim[d.train]] if hasattr(d, "ausente") else np.zeros((len(d.train), G.N), bool)); t = time.time(); MAS = int(os.environ.get("MAS", 0)); J = [(p, s + MAS) for s in E.SEM for p in G.R.PARES]
    m, cfg = ("tgcn", dict(h=64, nodo=int("nodo" in quitar))) if quitar.startswith("tgcn") else ("tgnnr", dict(h=64, capas=2)); S = G.entrenar(d, m, 2, cfg, J, "" if quitar.startswith("tgcn") else quitar, extra=fabrica if "fabricados" in nombre else None); [G.guarda(E.OUT / nombre / f"s{s - MAS}" / f"p{p[0]}{p[1]}.npz", o) for (p, s), o in zip(J, S)]; print(nombre, f"{(time.time() - t) / 60:.1f} min\nFIN", flush=True)
