from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import build_dataset as B

FEATS = ["tx_win", "rx_win", "bc_win", "uni_win", "tx_1s", "rx_1s", "dsts_1s", "srcs_1s", "dao_frac", "dis_frac", "dio_frac"]

DROP = {"blackhole:0:0:9", "flooding:0:0:7", "blackhole:0:0:10", "blackhole:0:0:11", "blackhole:0:0:12"}
FILES = ["blackhole", "rank", "dodag", "flooding"]


def load_sims(data_dir: Path):
    Z = np.load("data/rout4_sims.npz"); out = []
    for c, f in enumerate(FILES, 1):
        d = pd.read_csv(data_dir / f"{f}.csv", usecols=["time", "source", "destination", "dao", "dis", "dio"])
        for j in np.unique(Z[f][Z[f] >= 0]):
            n = str(Z["names"][j])
            if n in DROP:
                continue
            g = d[Z[f] == j].sort_values("time", kind="stable")
            out.append(dict(name=n, cls=c if n.split(":")[1] == "1" else 0, t=g.time.to_numpy(np.float64), src=g.source.to_numpy(np.int64),
                            dst=g.destination.to_numpy(np.int64), X=(g[["dao", "dis", "dio"]].to_numpy() > 0).astype(np.float32)))
    return out


def build_sample(g, lo, hi, w_idx, must=()):

    t, S, D = g["t"], g["src"], g["dst"]; bc = B.BROADCAST
    ids = np.unique(np.concatenate([np.array(must, np.int64), *(np.r_[S[lo[w]:hi[w]], D[lo[w]:hi[w]]] for w in w_idx)])); ids = ids[ids != bc]; n = len(ids); xs, eis = [], []
    cnt = lambda v, w=None: np.bincount(np.searchsorted(ids, v), w, n).astype(np.float32)
    keep = lambda v: v[np.isin(v, ids)]
    for w in w_idx:
        a, b = lo[w], hi[w]; s, d = S[a:b], D[a:b]; u = d != bc; x = np.zeros((n, 11), np.float32)
        x[:, 0], x[:, 1], x[:, 2], x[:, 3] = cnt(s), cnt(d[u]), cnt(s[~u]), cnt(s[u])
        e = g["t0"] + w * B.STEP + B.WIN; a1 = np.searchsorted(t, e - 2 * B.WIN); s1, d1 = S[a1:b], D[a1:b]; u1 = d1 != bc
        x[:, 4], x[:, 5] = cnt(keep(s1)), cnt(keep(d1[u1]))
        if u1.any():
            p = np.unique(np.stack([s1[u1], d1[u1]], 1), axis=0); x[:, 6], x[:, 7] = cnt(keep(p[:, 0])), cnt(keep(p[:, 1]))
        for j in range(3):
            x[:, 8 + j] = cnt(s, g["X"][a:b, j]) / np.maximum(x[:, 0], 1)
        q = np.unique(np.stack([s[u], d[u]], 1), axis=0) if u.any() else np.zeros((0, 2), np.int64)
        xs.append(torch.from_numpy(x)); eis.append(torch.from_numpy(np.searchsorted(ids, q.T).astype(np.int64).reshape(2, -1)))
    return dict(x=xs, edge_index=eis, node_ids=torch.from_numpy(ids))


def loso(data, k, seed=42, out="data/loso"):
    from loso import parts
    G = load_sims(data); names = [g["name"] for g in G]; te, nor = parts(names, k); rng = np.random.default_rng(seed); C = {}
    for i, g in enumerate(G):
        g["t0"] = g["t"][0]; st, g["lo"], g["hi"] = B.window_slices(g["t"]); w = np.array([w for w in range(B.T - 1, len(st)) if g["hi"][w] > g["lo"][w]]); C[i] = (w, (w - w[0]) / (w[-1] - w[0]))
    S, y, fo, o = [], [], [], []

    def take(idx, cls, fold, total, a, b):
        idx = [i for i in idx if G[i]["cls"] == cls]; pool = {i: C[i][0][(C[i][1] >= a) & (C[i][1] <= b)] for i in idx}; left = total
        for r, i in enumerate(sorted(idx, key=lambda i: len(pool[i]))):
            m = min(len(pool[i]), left // (len(idx) - r)); left -= m
            for w in np.sort(rng.choice(pool[i], m, replace=False)):
                S.append(build_sample(G[i], G[i]["lo"], G[i]["hi"], range(w - B.T + 1, w + 1))); y.append(cls); fo.append(fold); o.append((i, int(w)))
    test = [i for i, n in enumerate(names) if n == te or n in nor]; train = [i for i in range(len(G)) if i not in test]
    for c in range(5):
        take(train, c, 2, 1000, 0.0, 0.78); take(train, c, 1, 200, 0.80, 1.0); take(test, c, 0, 400, 0.0, 1.0)
    p = Path(f"{out}/k{k}.pt"); p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(samples=S, y=torch.tensor(y), fold=torch.tensor(fo), origin=torch.tensor(o), classes=B.CLASSES, feats=FEATS, groups=[(n, g["cls"]) for n, g in zip(names, G)], test_sims=[te, *nor]), p)
    print(p, "test", te, nor, "| train/val/test", [int((np.array(fo) == f).sum()) for f in (2, 1, 0)])


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "loso":
        a = sys.argv; v = float(a[a.index("--win") + 1]) if "--win" in a else B.WIN; out = "data/loso" if v == B.WIN else f"data/loso_{v:g}s"; B.WIN, B.STEP = v, v / 2; loso(Path(a[a.index("--data") + 1]), int(a[a.index("--k") + 1]), out=out)
    else:
        def groups(d):
            G = load_sims(d)
            for g in G:
                g["t0"] = g["t"][0]
            return G
        B.load_groups, B.build_sample, B.FEATS = groups, build_sample, FEATS; B.main()
