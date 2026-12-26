import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import dos_vistas as V
import entrena as E
import gpu as G

R, N, DEV, TEMP, PESO = G.R, G.N, G.DEV, 2., .5
Q = dict(bits=0, mira=False, rango={}); BITS = dict(q8=8, q4=4)


def lin(self, n, x):

    w = self.w[n + ".weight"]
    if Q["mira"]:
        a, b = x.flatten(1).amin(1).clamp(max=0), x.flatten(1).amax(1).clamp(min=0); r = Q["rango"].get(n); Q["rango"][n] = (a, b) if r is None else (torch.minimum(a, r[0]), torch.maximum(b, r[1]))
    if Q["bits"]:
        t = 2 ** (Q["bits"] - 1) - 1; s = w.abs().amax(2, keepdim=True).clamp(min=1e-12) / t; w = (w / s).round() * s; a, b = Q["rango"][n]; d = lambda q: q.view(-1, *[1] * (x.dim() - 1)); e = d((b - a).clamp(min=1e-9) / 255); z = (-d(a) / e).round(); x = ((x / e + z).round().clamp(0, 255) - z) * e
    return torch.baddbmm(self.w[n + ".bias"][:, None], x.flatten(1, -2), w.transpose(1, 2)).view(*x.shape[:-1], -1)


def llamar(self, g):

    v = G.VISTA[0]
    if v not in BITS:
        return V.llamar(self, g)
    G.VISTA[0], Q["bits"] = "", BITS[v]
    try:
        return V.llamar(self, g)
    finally:
        G.VISTA[0], Q["bits"] = v, 0


@torch.no_grad()
def calibra(P, g, TR):

    P.entrena = False; Q.update(mira=True, rango={}); r = np.random.default_rng(3); IX = np.stack([r.choice(q, 2048, replace=False) for q in TR])
    for a in range(0, 2048, 128):
        ix = torch.from_numpy(IX[:, a:a + 128]).to(DEV); llamar(P, {c: g[c][ix.flatten()].unflatten(0, ix.shape) for c in ("x", "i", "j", "e", "hay")})
    Q["mira"], P.entrena = False, True; Q.setdefault("todos", []).append({n: torch.stack(v).cpu().numpy() for n, v in Q["rango"].items()})


def destila(modelo, h, pesos, trabajos, alfa):

    def prepara(g):
        U = list(dict.fromkeys(trabajos)); S = sorted({s for _, s, _ in pesos}); ZR, ZN = [], []; fila = torch.tensor([U.index(t) for t in trabajos], device=DEV)[:, None]; n = len(g["x"])
        for p, k in U:
            M = G.Pila.__new__(G.Pila); M.modelo, M.quitar, M.drop, M.entrena, M.capas, M.h = modelo, "sin_orden" if modelo == "tgnnr" else "", 0., False, 2, h; W = [pesos[p, s, k] for s in S]; M.w = {c: torch.stack([torch.from_numpy(w[c]) for w in W]).to(DEV) for c in W[0]}; a, b = [], []
            with torch.no_grad():
                for q in range(0, n, 512):
                    B = {c: x[q:q + 512][None].expand(len(S), *x[q:q + 512].shape) for c, x in g.items()}; O = [V.base(M, {**B, "hay": B["hay"] * m}) for m in (1., 0.)]; a.append(torch.stack([o[0] for o in O]).mean((0, 1))); b.append(torch.stack([o[1] for o in O]).mean((0, 1)))
            ZR.append(torch.log_softmax(torch.cat(a) / TEMP, -1).half()); ZN.append(torch.log_softmax(torch.cat(b) / TEMP, -1).half())
        ZR, ZN, A = torch.stack(ZR), torch.stack(ZN), torch.tensor(alfa, device=DEV); print("maestro listo", tuple(ZN.shape), flush=True)

        def perdida(s, z, ix, ha, r):
            k = lambda t, o: (t.exp() * (t - torch.log_softmax(o / TEMP, -1))).sum(-1); kl = k(ZR[fila[r], ix].float(), s) + k(ZN[fila[r], ix].float(), z).sum(-1); return (A[r] * TEMP ** 2 * (kl * ha).sum(1) / ha.sum(1).clamp(min=1)).sum()
        return perdida
    return prepara


if __name__ == "__main__":
    torch.set_num_threads(2); que, gem = sys.argv[1], sys.argv[-1] == "tgcn"; modelo, quitar = ("tgcn", "") if gem else ("tgnnr", "sin_orden"); G.Pila.__call__, G.Pila.lin = llamar, lin; t = time.time()
    d = E.Datos(); V.SX[:] = d.sx[d.sim[d.train]], d.ausente[d.sim[d.train]]; MA = E.OUT / ("maestro_tgcn" if gem else "maestro"); assert V.PROB == 0 and V.GRAFO == .5 and V.EXTREMO == .5, "faltan las variables de confirma3.sh"
    if que == "maestro":
        J = [(p, s) for s in (42, 43, 44) for p in R.PARES]; W = {}; S = G.entrenar(d, modelo, 2, dict(h=64, nodo=1) if gem else dict(h=64, capas=2), J, quitar, extra=V.fabrica, pesos=W)
        for r, ((p, s), o) in enumerate(zip(J, S)):
            G.guarda(MA / f"s{s}/p{p[0]}{p[1]}.npz", o); np.savez(MA / f"s{s}/w{p[0]}{p[1]}.npz", **{f"{k}|{c}": w for k in p for c, w in W[r, k].items() if not c.startswith(("gn.", "ge."))})
    else:
        h, c = int(sys.argv[2]), int(sys.argv[3]); PM = {}
        for f in MA.glob("s4*/w*.npz"):
            z = np.load(f); p = (int(f.stem[1]), int(f.stem[2]))
            for q in z.files:
                k, n = q.split("|"); PM.setdefault((p, int(f.parent.name[1:]), int(k)), {})[n] = z[q]
        assert len(PM) == 60, len(PM); G.VISTAS += list(BITS)
        for s in E.SEM:
            J = [(p, p[0]) for p in R.PARES] + [(p, p[1]) for p in R.PARES] + [(p, p[0]) for p in R.PARES]; alfa = [PESO] * 20 + [0.] * 10; W = {}; Q["todos"] = []
            S = G.entrenar(d, modelo, 2, dict(h=h, nodo=1) if gem else dict(h=h, capas=c), [(p, s) for p, _ in J], quitar, extra=V.fabrica, blando=destila(modelo, 64, PM, J, alfa), antes=calibra, pesos=W, alfa=alfa); base = f"c{h}_{c}"
            for r, p in enumerate(R.PARES):
                mio = lambda o, k: {q: v for q, v in o.items() if q.endswith(f"_{k}")}; f = f"s{s}/p{p[0]}{p[1]}.npz"; G.guarda(E.OUT / f"{base}_dest" / f, mio(S[r], p[0]) | mio(S[10 + r], p[1])); G.guarda(E.OUT / f"{base}_solo" / f, S[20 + r])
                np.savez(E.OUT / f"{base}_dest/s{s}/w{p[0]}{p[1]}.npz", **{f"{k}|{n}": w for a, k in ((r, p[0]), (10 + r, p[1])) for n, w in W[a, k].items() if not n.startswith(("gn.", "ge."))}, **{f"{k}|rango.{n}": v[:, a] for u, (a, k) in enumerate(((r, p[0]), (10 + r, p[1]))) for n, v in Q["todos"][u].items()})
    print(que, *sys.argv[2:], f"{(time.time() - t) / 60:.1f} min\nFIN", flush=True)
