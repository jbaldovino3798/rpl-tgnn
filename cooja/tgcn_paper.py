from __future__ import annotations

import copy
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(RAIZ), str(RAIZ / "cooja"), str(RAIZ / "audit_scripts")]
import torch
import torch.nn as nn
import torch.nn.functional as F

import entrena as E

R, H, LR, _D = E.R, 32, 3e-4, []


def archivo(g):

    a, r = g.split(":"); r, _, c = r.partition("~"); return f"{c or ('Limpia' if a == 'Legitimate' else a)}_{r}"


def traza(f):
    import build_dataset as B
    B.WIN, B.STEP = 5.0, 2.5; z = np.load(f); sw = lambda v: np.where(v == 17, 1, np.where(v == 1, 17, v)); g = dict(t=z["t"], src=sw(z["src"]), dst=sw(z["dst"]), X=np.stack([z["kind"] == c for c in (1, 2, 3)], 1).astype(np.float32), t0=z["t"][0]); return g, *B.window_slices(g["t"])


def una(f):
    import build_trace as T
    g, st, lo, hi = traza(f); X, A = np.zeros((len(st), 17, 11), np.float32), np.zeros((len(st), 17, 17), bool)
    for w in range(len(st)):
        q = T.build_sample(g, lo, hi, [w], must=range(1, 18)); X[w] = q["x"][0].numpy(); e = q["edge_index"][0].numpy(); A[w, e[1], e[0]] = True
    return X, A


def datos(trazas, P=8):
    G = np.load(R.DIR / "meta.npz")["G"]
    with ProcessPoolExecutor(P) as ex:
        L = list(ex.map(una, [Path(trazas) / f"{archivo(str(g))}.npz" for g in G], chunksize=4))
    X, A = (np.concatenate(v) for v in zip(*L)); assert len(X) == len(np.load(R.DIR / "meta.npz")["t"]); np.savez(R.DIR / "paper.npz", X=X, A=A); print("rasgos del paper:", X.shape)


class Red(nn.Module):


    def __init__(self, d=11, h=H):
        super().__init__(); self.h, self.zr, self.c, self.fc = h, nn.Linear(d + h, 2 * h), nn.Linear(d + h, h), nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, 5))

    def forward(self, x, a):
        s = x.new_zeros(len(x), 17, self.h); v = (x[..., :2].sum(-1) > 0).any(1)[..., None].float(); I = torch.eye(17); prop = lambda l, z, P: P @ (z @ l.weight.T) + l.bias
        for t in range(5):
            P = a[:, t] + I; d = P.sum(-1).rsqrt(); P = P * d[:, :, None] * d[:, None]; z, r = torch.sigmoid(prop(self.zr, torch.cat([x[:, t], s], -1), P)).chunk(2, -1); s = (1 - z) * s + z * torch.tanh(prop(self.c, torch.cat([x[:, t], r * s], -1), P))
        return self.fc(torch.cat([(s * v).sum(1) / v.sum(1).clamp(min=1), s.masked_fill(v == 0, -1e9).amax(1)], -1))


def lote(Z, i):
    v = i[:, None] + np.arange(-4, 1); return torch.from_numpy(Z["X"][v]), torch.from_numpy(Z["A"][v]).float()


def entrena(j):
    k, s = j
    if not _D:
        import psutil
        torch.set_num_threads(1); torch.set_flush_denormal(True); psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); z = np.load(R.DIR / "paper.npz"); _D.extend([E.Datos(), dict(X=z["X"], A=z["A"])])
    from sklearn.metrics import f1_score
    d, Z = _D; t0, v = time.time(), (k + 1) % 5; g = d.grupo[d.sim[d.train]]; tr, va = d.train[(g != k) & (g != v)], d.train[g == v]; torch.manual_seed(s); red = Red(); y = torch.from_numpy(d.y); rng = np.random.default_rng(s); op = torch.optim.Adam(red.parameters(), lr=LR, weight_decay=1e-4); sch = torch.optim.lr_scheduler.ReduceLROnPlateau(op, "max", factor=.5, patience=5, min_lr=1e-6); mejor, W, mal = -1, None, 0

    def pred(i):
        red.eval()
        with torch.no_grad():
            return torch.softmax(torch.cat([red(*lote(Z, i[q:q + 512])) for q in range(0, len(i), 512)]), -1).numpy()
    for ep in range(int(os.environ.get("COOJA_EPOCAS", 100))):
        red.train(); o = rng.permutation(tr)
        for q in range(0, len(o), 64):
            b = o[q:q + 64]; L = F.cross_entropy(red(*lote(Z, b)), y[b]); op.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(red.parameters(), 1.); op.step()
        f = f1_score(d.y[va], pred(va).argmax(1), average="macro"); sch.step(f)
        if f > mejor + 1e-4:
            mejor, W, mal = f, copy.deepcopy(red.state_dict()), 0
        else:
            mal += 1
            if mal >= 10:
                break
    red.load_state_dict(W); P, Pu, S, Su = pred(d.ev[k]), pred(d.un[k]), 1 - pred(d.ev[v])[:, 0], 1 - pred(d.un[v])[:, 0]; return k, s, P, Pu, S, Su, f"k{k} s{s}: {ep + 1} épocas, {time.time() - t0:.0f} s"


def correr(P=8):
    ruta = lambda s, p: E.ruta("tgcn_paper", E.SM, s, p)
    J = [(k, s) for s in E.SEM for k in range(5)]
    if all(ruta(s, p).exists() for s in E.SEM for p in R.PARES):
        return print("ya estaba")
    O = {(s, p): {} for s in E.SEM for p in R.PARES}; d = E.Datos()
    with ProcessPoolExecutor(P) as ex:
        for r in as_completed([ex.submit(entrena, j) for j in J]):
            k, s, P_, Pu, S, Su, m = r.result(); print(m, flush=True)
            for p in R.PARES:
                if k in p:
                    v = sum(p) - k; ok = v == (k + 1) % 5; O[s, p] |= {f"P_{k}": P_, f"Pu_{k}": Pu, f"Q_{k}": np.zeros((len(P_), 0), np.float32), f"Qu_{k}": np.zeros((len(Pu), 0), np.float32), f"Sv_{k}": S if ok else np.zeros(len(d.ev[v]), np.float32), f"Svu_{k}": Su if ok else np.zeros(len(d.un[v]), np.float32)}
    for (s, p), o in O.items():
        f = ruta(s, p); f.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(f, **o)
    print("FIN")


def igual(trazas):
    import baselines as B
    import build_trace as T
    from common import collate
    M = np.load(R.DIR / "meta.npz"); z = np.load(R.DIR / "paper.npz"); q = np.random.default_rng(0); ok = np.where((M["w"] >= 4) & M["hay"])[0]; torch.manual_seed(5); a = B.TGCNNet(H, 11); b = Red(); D = a.state_dict(); b.load_state_dict({"zr.weight": D["cell.zr.lin.weight"], "zr.bias": D["cell.zr.bias"], "c.weight": D["cell.c.lin.weight"], "c.bias": D["cell.c.bias"], **{n: v for n, v in D.items() if n.startswith("fc")}}); dif = 0.
    for i in q.choice(len(M["G"]), 10, replace=False):
        g, st, lo, hi = traza(Path(trazas) / f"{archivo(str(M['G'][i]))}.npz"); ix = q.choice(ok[M["sim"][ok] == i], 30, replace=False); S = [T.build_sample(g, lo, hi, range(w - 4, w + 1)) for w in M["w"][ix]]
        with torch.no_grad():
            dif = max(dif, float((a(*collate(S, range(30))) - b(*lote(dict(X=z["X"], A=z["A"]), ix))).abs().max()))
    print(f"300 muestras: diferencia máxima en las salidas {dif:.1e}"); assert dif < 1e-3


if __name__ == "__main__":
    dict(datos=datos, igual=igual, correr=correr)[sys.argv[1]](*[int(x) if x.isdigit() else x for x in sys.argv[2:]])
