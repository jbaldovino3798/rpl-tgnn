from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(RAIZ), str(RAIZ / "cooja")]
import tgnn_ref as R

N, DEV = R.N, "cuda" if torch.cuda.is_available() else "cpu"
DOBLE = "--doble" in sys.argv
REP = int(next((x[6:] for x in sys.argv if x.startswith("--rep=")), 0))
VISTAS, VISTA = [], [""]
real = lambda x: x.double() if DOBLE and x.is_floating_point() else x
if DOBLE:
    torch.set_default_dtype(torch.float64)


def rellena(g):

    p = np.asarray(g["p"]); c = np.diff(p); n, m = len(c), max(int(c.max()), 1); f = torch.from_numpy(np.repeat(np.arange(n), c)); k = torch.from_numpy(np.arange(p[-1]) - np.repeat(p[:-1], c)); o = dict(x=real(g["x"]).to(DEV))
    for q in ("i", "j", "e"):
        v = real(g[q]); z = torch.zeros((n, m, *v.shape[1:]), dtype=v.dtype); z[f, k] = v; o[q] = z.to(DEV)
    h = torch.zeros(n, m); h[f, k] = 1; o["hay"] = h.to(DEV); return o


class Pila:


    def __init__(self, modelo, redes, quitar="", drop=.1):
        S = [r.state_dict() for r in redes]; self.modelo, self.quitar, self.drop, self.entrena = modelo, quitar, drop, True; self.w = {n: torch.stack([s[n] for s in S]).to(DEV).requires_grad_() for n in S[0]}; self.capas = len(redes[0].capas) if hasattr(redes[0], "capas") else 0; self.h = redes[0].gn.hidden_size if modelo == "tgnnr" else redes[0].h

    def lin(self, n, x):
        return torch.baddbmm(self.w[n + ".bias"][:, None], x.flatten(1, -2), self.w[n + ".weight"].transpose(1, 2)).view(*x.shape[:-1], -1)

    def mlp(self, n, x, d=True):
        x = F.relu(self.lin(n + ".0", x)); return self.lin(n + (".3" if d else ".2"), F.dropout(x, self.drop, self.entrena) if d else x)

    def tiempo(self, lin, gru, x):

        x = F.relu(self.lin(lin, x))
        if "sin_orden" in self.quitar:
            return x.mean(2)
        w = self.w; a = torch.baddbmm(w[gru + ".bias_ih_l0"][:, None], x.flatten(1, 2), w[gru + ".weight_ih_l0"].transpose(1, 2)).view(*x.shape[:3], -1); h = x.new_zeros(x.shape[0], x.shape[1], x.shape[3]); W, b = w[gru + ".weight_hh_l0"].transpose(1, 2), w[gru + ".bias_hh_l0"][:, None]
        for t in range(x.shape[2]):
            (ar, az, an), (br, bz, bn) = a[:, :, t].chunk(3, -1), torch.baddbmm(b, h, W).chunk(3, -1); r, z = torch.sigmoid(ar + br), torch.sigmoid(az + bz); h = (1 - z) * torch.tanh(an + r * bn) + z * h
        return h

    def capa(self, c, h, i, j, e, hay):

        M, V, H = h.shape; n = f"capas.{c}"; b = (torch.arange(M, device=h.device) * V)[:, None]; I, J = (i + b).flatten(), (j + b).flatten(); q = h.flatten(0, 1); a = torch.cat([q[I].view(M, -1, H), q[J].view(M, -1, H), e], -1); r, y = [h], hay.flatten()[:, None]
        for m, k in ((self.lin(n + ".m1", a), J), (self.lin(n + ".m2", a), I)):
            m = F.relu(m).flatten(0, 1) * y; z = m.new_zeros(M * V, H); d = m.new_zeros(M * V, 1).index_add(0, k, y).clamp(min=1); r += [(z.index_add(0, k, m) / d).view(M, V, H), z.scatter_reduce(0, k[:, None].expand_as(m), m, "amax").view(M, V, H)]
        u = F.dropout(F.relu(self.lin(n + ".u", torch.cat(r, -1))), self.drop, self.entrena); return F.layer_norm(h + u, (H,)) * self.w[n + ".ln.weight"][:, None] + self.w[n + ".ln.bias"][:, None]

    def __call__(self, g):

        x, e = g["x"], g["e"]; M, B = x.shape[:2]; b = (torch.arange(B, device=x.device) * N)[None, :, None]; i, j, hay, e, x = (g["i"] + b).flatten(1), (g["j"] + b).flatten(1), g["hay"].flatten(1), e.flatten(1, 2), x.flatten(1, 2)
        if self.modelo == "tgcn":
            s = x.new_zeros(M, B * N, self.h); V = B * N; o = (torch.arange(M, device=x.device) * V)[:, None]; I, J = (i + o).flatten(), (j + o).flatten()
            for t in range(x.shape[2]):
                y = (hay * (e[:, :, t, 2] > 0)).flatten(); d = y.new_ones(M * V).index_add(0, J, y).rsqrt(); p = (y * d[I] * d[J])[:, None]; propio = d.square()[:, None]

                def prop(v):
                    v = v.flatten(0, 1); return (v * propio).index_add(0, J, v[I] * p).view(M, V, -1)
                z, r = torch.sigmoid(prop(self.lin("zr", torch.cat([x[:, :, t], s], -1)))).chunk(2, -1); s = (1 - z) * s + z * torch.tanh(prop(self.lin("c", torch.cat([x[:, :, t], r * s], -1))))
            H = s.view(M, B, N, -1); return self.mlp("red", torch.cat([H.mean(2), H.amax(2)], -1), False), self.lin("nodo", s).view(M, B, N, 5)
        h = self.tiempo("en", "gn", x)
        if "sin_mensajes" not in self.quitar:
            a = self.tiempo("ee", "ge", e)
            for c in range(self.capas):
                h = self.capa(c, h, i, j, a, hay)
        z = self.mlp("nodo", h).view(M, B, N, 5); H = h.view(M, B, N, -1); at = (z[..., 1:] - z[..., :1])[:, :, 1:].amax(2); return self.mlp("red", torch.cat([H.mean(2), H.amax(2), H[:, :, 0], at], -1)), z


class Adam:


    def __init__(self, w, lr=1e-3, wd=1e-4):
        self.w, self.lr, self.wd = w, lr, wd; self.m, self.v = ({n: torch.zeros_like(p) for n, p in w.items()} for _ in range(2)); self.t = torch.zeros(len(next(iter(w.values()))), device=DEV)

    @torch.no_grad()
    def paso(self, vivo):
        G = {n: p.grad for n, p in self.w.items() if p.grad is not None}; f = (1 / (sum(g.flatten(1).square().sum(1) for g in G.values()).sqrt() + 1e-6)).clamp(max=1); self.t += vivo; c1, c2 = 1 - .9 ** self.t.clamp(min=1), 1 - .999 ** self.t.clamp(min=1)
        for n, g in G.items():
            p, m, v = self.w[n], self.m[n], self.v[n]; d = lambda q: q.view(-1, *[1] * (p.dim() - 1)); y = d(vivo); g = g * d(f) + self.wd * p; m.lerp_(g, .1 * y); v.lerp_(g * g, .001 * y); p -= y * self.lr * (m / d(c1)) / ((v / d(c2)).sqrt() + 1e-8); p.grad = None


def entrenar(d, modelo, nivel, cfg, trabajos, quitar="", epocas=40, paciencia=8, drop=.1, pasos=None, voz=True, extra=None, blando=None, antes=None, pesos=None, alfa=None):

    M, g = len(trabajos), rellena(d.grafo(d.train, nivel)); fn, fe = g["x"].shape[-1], g["e"].shape[-1]; TR = [np.where(~np.isin(d.grupo[d.sim[d.train]], par))[0] for par, _ in trabajos]; y = d.y[d.train]; redes = []
    for _, s in trabajos:
        torch.manual_seed(s); redes.append(R.TGNNR(fn, fe, cfg["h"], cfg["capas"], quitar=quitar) if modelo == "tgnnr" else R.TGCN(fn, cfg["h"]))
    torch.manual_seed(REP); P = Pila(modelo, redes, quitar, drop); lam = 0. if modelo == "tgcn" and cfg.get("nodo") == 0 else 1.; op = Adam(P.w); rng = [np.random.default_rng(s) for _, s in trabajos]
    if not lam:
        [P.w[n].requires_grad_(False) for n in P.w if n.startswith("nodo")]
    yn = np.zeros((len(y), N), int); m = np.where(y > 0)[0]; yn[m, d.malo[d.sim[d.train[m]]]] = y[m]; Y, YN = torch.from_numpy(y).to(DEV), torch.from_numpy(yn).to(DEV); wc = torch.stack([torch.from_numpy(len(q) / (5 * np.bincount(y[q], minlength=5))).to(torch.get_default_dtype()) for q in TR]).to(DEV); wn = torch.tensor([1., 10, 10, 10, 10], device=DEV); fila = torch.arange(M, device=DEV)[:, None]
    if extra is not None:
        g, y, yn, gr = extra(g, y, yn, d.grupo[d.sim[d.train]]); Y, YN = torch.from_numpy(y).to(DEV), torch.from_numpy(yn).to(DEV); TR = [np.where(~np.isin(gr, par))[0] for par, _ in trabajos]
    dura = 1 - torch.tensor(alfa if alfa is not None else [0.] * M, device=DEV, dtype=torch.get_default_dtype()); blando = blando and blando(g)
    E = {(k, n): rellena(d.grafo(v[k], nivel)) for n, v in (("e", d.ev), ("u", d.un)) for k in range(5)} if pasos is None else {}; mejor, sin, vivo = {(r, k): (-1., None, 0) for r in range(M) for k in trabajos[r][0]}, {(r, k): 0 for r in range(M) for k in trabajos[r][0]}, np.ones(M, bool)

    def pred(n, ks):

        P.entrena = False; L = [len(E[k, n]["x"]) for k in ks]; O = []
        with torch.no_grad():
            for q in range(0, max(L), 256):
                z = {c: [] for c in ("x", "i", "j", "e", "hay")}; b = [torch.arange(q, q + 256, device=DEV).clamp(max=l - 1) for l in L]; mx = max(E[k, n]["i"].shape[1] for k in ks)
                for k, f in zip(ks, b):
                    for c in z:
                        a = E[k, n][c][f]; z[c].append(F.pad(a, (0, 0) * (a.dim() - 2) + (0, mx - a.shape[1])) if c != "x" else a)
                s, t = P({c: torch.stack(v) for c, v in z.items()}); O.append((torch.softmax(s, -1), 1 - torch.softmax(t, -1)[..., 0]))
        A, B = (torch.cat(o, 1).float().cpu().numpy() for o in zip(*O)); P.entrena = True; return [(A[r, :l], B[r, :l]) for r, l in enumerate(L)]
    t0 = time.time(); act = np.arange(M)
    for ep in range(epocas):
        o = [g_.permutation(len(q)) for g_, q in zip(rng, TR)]; n = [len(range(0, len(q) - 32, 64)) if v else 0 for q, v in zip(TR, vivo)]; T, H = min(max(n), pasos or 10 ** 9), len(act); IX, HA = np.zeros((T, H, 64), int), np.zeros((T, H, 64), np.float32); wa, da, fa, ia = wc[act], dura[act], fila[:H], torch.from_numpy(act).to(DEV)
        for q, r in enumerate(act):
            for a in range(min(n[r], T)):
                b = TR[r][o[r][64 * a:64 * a + 64]]; IX[a, q, :len(b)] = b; HA[a, q, :len(b)] = 1
        IX, HA = torch.from_numpy(IX).to(DEV), real(torch.from_numpy(HA)).to(DEV)
        for a in range(T):
            ix, ha = IX[a], HA[a]; f = ix.flatten(); s, z = P({c: g[c][f].unflatten(0, ix.shape) for c in ("x", "i", "j", "e", "hay")}); w = wa[fa, Y[ix]] * ha; L = ((F.cross_entropy(s.flatten(0, 1), Y[f], reduction="none").view(H, -1) * w).sum(1) / w.sum(1).clamp(min=1e-9) * da).sum()
            if lam:
                w = wn[YN[f]].view(H, -1) * ha.repeat_interleave(N, 1); L = L + ((F.cross_entropy(z.flatten(0, 2), YN[f].flatten(), reduction="none").view(H, -1) * w).sum(1) / w.sum(1).clamp(min=1e-9) * da).sum()
            if blando:
                L = L + blando(s, z, ix, ha, ia)
            L.backward(); op.paso((ha.sum(1) > 0).to(ha.dtype))
        if pasos:
            return P, op
        V = [pred("e", [trabajos[r][0][u] for r in act]) for u in (0, 1)]
        for q, r in enumerate(act):
            if not vivo[r]:
                continue
            for u in (0, 1):
                k = trabajos[r][0][u]; v = R.valor(d, d.ev[k], V[u][q][0]); sin[r, k] = 0 if v > mejor[r, k][0] else sin[r, k] + 1
                if v > mejor[r, k][0]:
                    mejor[r, k] = (v, {c: p[q].detach().clone() for c, p in P.w.items()}, ep)
            vivo[r] = min(sin[r, k] for k in trabajos[r][0]) < paciencia
        if voz:
            print(f"  época {ep + 1}: {time.time() - t0:.0f} s, siguen {vivo.sum()} de {M}", flush=True)
        if not vivo.any():
            break
        if vivo.sum() <= .8 * len(act):
            q = torch.from_numpy(np.where(vivo[act])[0]).to(DEV); act = act[vivo[act]]; op.t = op.t[q]
            for c in P.w:
                P.w[c] = P.w[c].detach()[q].requires_grad_(P.w[c].requires_grad); op.m[c], op.v[c] = op.m[c][q], op.v[c][q]
    P.w = {c: p.detach()[:1].repeat(M, *[1] * (p.dim() - 1)) for c, p in P.w.items()}
    S = [{} for _ in range(M)]
    for u in (0, 1):
        ks, vs = [p[u] for p, _ in trabajos], [p[1 - u] for p, _ in trabajos]
        with torch.no_grad():
            for c, p in P.w.items():
                p.copy_(torch.stack([mejor[r, v][1][c] for r, v in enumerate(vs)]))
        if pesos is not None:
            pesos.update({(r, k): {c: p[r].detach().cpu().numpy() for c, p in P.w.items()} for r, k in enumerate(ks)})
        if antes:
            antes(P, g, TR)
        A, B, C, D = pred("e", ks), pred("u", ks), pred("e", vs), pred("u", vs)
        for r, k in enumerate(ks):
            S[r] |= {f"P_{k}": A[r][0], f"Q_{k}": A[r][1], f"Pu_{k}": B[r][0], f"Qu_{k}": B[r][1], f"Sv_{k}": 1 - C[r][0][:, 0], f"Svu_{k}": 1 - D[r][0][:, 0], f"val_{k}": mejor[r, vs[r]][0], f"ep_{k}": mejor[r, vs[r]][2]}
        for n in VISTAS:
            VISTA[0] = n; A, B, C, D = pred("e", ks), pred("u", ks), pred("e", vs), pred("u", vs); VISTA[0] = ""
            for r, k in enumerate(ks):
                S[r] |= {f"P{n}_{k}": A[r][0], f"Q{n}_{k}": A[r][1], f"Pu{n}_{k}": B[r][0], f"Qu{n}_{k}": B[r][1], f"Sv{n}_{k}": 1 - C[r][0][:, 0], f"Svu{n}_{k}": 1 - D[r][0][:, 0]}
    return S


def igual():

    d = R.Datos(); J = [((0, 1), 42), ((2, 4), 43), ((1, 3), 44)]
    for m, nv, cfg, q in (("tgnnr", 2, dict(h=64, capas=2), ""), ("tgnnr", 2, dict(h=64, capas=2), "sin_mensajes"), ("tgnnr", 2, dict(h=64, capas=2), "sin_orden"), ("tgnnr", 1, dict(h=64, capas=1), ""), ("tgcn", 2, dict(h=64, nodo=0), ""), ("tgcn", 1, dict(h=64, nodo=0), "")):
        P, _ = entrenar(d, m, nv, cfg, J, q, drop=0., pasos=20); dif, dw = 0., 0.; P.entrena = False
        for r, (par, s) in enumerate(J):
            tr = d.train[~np.isin(d.grupo[d.sim[d.train]], par)]; y = d.y[tr]; torch.manual_seed(s); g = d.grafo(tr, nv); fn, fe = g["x"].shape[-1], g["e"].shape[-1]; red = R.TGNNR(fn, fe, cfg["h"], cfg["capas"], quitar=q) if m == "tgnnr" else R.TGCN(fn, cfg["h"]); red.eval(); lam = 0. if cfg.get("nodo") == 0 else 1.
            [setattr(c, "p", 0.) for c in red.modules() if isinstance(c, torch.nn.Dropout)]; red.train(); Y = torch.from_numpy(y); yn = torch.zeros(len(tr), N, dtype=torch.long); a = np.where(y > 0)[0]; yn[a, d.malo[d.sim[tr[a]]]] = Y[a]; wc = torch.from_numpy(len(y) / (5 * np.bincount(y, minlength=5))).to(torch.get_default_dtype()); wn = torch.tensor([1., 10, 10, 10, 10]); op = torch.optim.Adam(red.parameters(), 1e-3, weight_decay=1e-4); o = np.random.default_rng(s).permutation(len(tr))
            for b in range(20):
                B = o[64 * b:64 * b + 64]; u, z = red(*map(real, R.lote(g, B))); L = F.cross_entropy(u, Y[B], weight=wc) + (lam * F.cross_entropy(z.flatten(0, 1), yn[B].flatten(), weight=wn) if lam else 0.); op.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(red.parameters(), 1.); op.step()
            dw = max(dw, max(float((P.w[n][r].detach().cpu() - p.detach()).abs().max()) for n, p in red.named_parameters())); v = np.arange(256); G = rellena({**{c: g[c] for c in ("x",)}, "p": g["p"][:257], **{c: g[c][:g["p"][256]] for c in ("i", "j", "e")}, "x": g["x"][:256]})
            with torch.no_grad():
                red.eval(); a = red(*map(real, R.lote(g, v))); b = P({c: x[None].expand(len(J), *x.shape) for c, x in G.items()}); dif = max(dif, *(float((torch.softmax(p, -1) - torch.softmax(q_[r].cpu(), -1)).abs().max()) for p, q_ in zip(a, b)))
        print(f"{m} N{nv} {q:13s} tras 20 pasos: diferencia máxima en los pesos {dw:.1e}, en las probabilidades {dif:.1e} {'IGUAL' if max(dw, dif) <= 1e-3 else 'DISTINTO'}", flush=True)


def guarda(f, o):
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp.npz"); np.savez_compressed(t, **o); t.replace(f)


if __name__ == "__main__":
    q, L = sys.argv[1], [x for x in sys.argv[2:] if not x.startswith("--")]; torch.set_num_threads(2); print(DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", flush=True)
    if q == "igual":
        igual()
    elif q == "radar":
        d = R.Datos()
        for m, c in (("tgnnr", 3), ("tgcn", 2)):
            if L and m not in L:
                continue
            J = [(p, s) for s in (42, 43, 44) for p in R.PARES]; t = time.time(); S = entrenar(d, m, 2, R.REJILLA[m][c], J); [guarda(Path(f"runs_radar/ref_gpu{REP or ''}") / f"{m}_N2/c{c}/s{s}/p{p[0]}{p[1]}.npz", o) for (p, s), o in zip(J, S)]; print(m, f"{(time.time() - t) / 60:.1f} min", flush=True)
    else:
        import entrena as E
        d = E.Datos()
        for m, u in E.TODO:
            if m not in ("tgnnr", "tgcn") or L and f"{m}{u and '_' + u}" not in L:
                continue
            J = [(p, s) for s in E.SEM for p in R.PARES if not E.ruta(m, u, s, p).exists()]; t = time.time()
            if J:
                S = entrenar(d, m, 1 if u == E.SM else 2, R.REJILLA[m][(E.FIJA1 if u == E.SM else E.FIJA)[m]], J, "" if u == E.SM else u); [guarda(E.ruta(m, u, s, p), o) for (p, s), o in zip(J, S)]
            print(m, u, f"{len(J)} corridas, {(time.time() - t) / 60:.1f} min", flush=True)
        print("FIN")
