from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

FEATS = [
    "transmission_rate_per_1000_ms", "reception_rate_per_1000_ms",
    "transmission_average_per_sec", "reception_average_per_sec",
    "transmission_count_per_sec", "reception_count_per_sec",
    "transmission_total_duration_per_sec", "reception_total_duration_per_sec",
    "dao", "dis", "dio",
]
CLASSES = ["normal", "blackhole", "rank", "dodag_inconsistency", "flooding"]
FILE_CLASS = {"blackhole.csv": 1, "rank.csv": 2, "dodag.csv": 3, "flooding.csv": 4}
WIN, STEP, T = 0.5, 0.25, 5
N_FOLDS, GAP = 5, 2.0
BROADCAST = 9999
SINK = 1


def load_groups(data_dir: Path):
    groups = []
    for fname, att_cls in FILE_CLASS.items():
        df = pd.read_csv(data_dir / fname, usecols=["time", "source", "destination", "label", *FEATS])
        df["seg"] = (df["time"].diff() < -1).cumsum()
        for (lab, seg), g in df.groupby(["label", "seg"]):
            g = g.sort_values("time", kind="stable")
            if g["time"].max() - g["time"].min() < 60:
                continue
            groups.append(dict(
                name=f"{fname}:label{lab}:seg{seg}",
                cls=att_cls if lab == 1 else 0,
                t=g["time"].to_numpy(np.float64),
                src=g["source"].to_numpy(np.int64),
                dst=g["destination"].to_numpy(np.int64),
                X=g[FEATS].to_numpy(np.float32),
            ))
    return groups


def window_slices(t: np.ndarray):
    starts = np.arange(t[0], t[-1] - WIN, STEP)
    lo = np.searchsorted(t, starts, "left")
    hi = np.searchsorted(t, starts + WIN, "left")
    return starts, lo, hi


def build_sample(g, lo, hi, w_idx):

    vis = g.get("vis")
    ids = {SINK} if vis is not None else set()
    for w in w_idx:
        s, d = g["src"][lo[w]:hi[w]], g["dst"][lo[w]:hi[w]]
        if vis is not None:
            s, d = s[vis[lo[w]:hi[w]]], d[vis[lo[w]:hi[w]]]
        ids.update(s.tolist()); ids.update(d[d != BROADCAST].tolist())
    node_ids = np.array(sorted(ids), dtype=np.int64)
    pos = {n: i for i, n in enumerate(node_ids)}
    n = len(node_ids)
    xs, eis = [], []
    for w in w_idx:
        a, b = lo[w], hi[w]
        src, dst, X = g["src"][a:b], g["dst"][a:b], g["X"][a:b]
        if vis is not None:
            k = vis[a:b]; src, dst, X = src[k], dst[k], X[k]
        x = np.zeros((n, len(FEATS)), np.float32)
        cnt = np.zeros(n, np.float32)
        si = np.array([pos[s] for s in src], np.int64)
        np.add.at(x, si, X); np.add.at(cnt, si, 1)
        x[cnt > 0] /= cnt[cnt > 0, None]
        m = dst != BROADCAST
        pairs = np.unique(np.stack([src[m], dst[m]], 1), axis=0) if m.any() else np.zeros((0, 2), np.int64)
        ei = np.array([[pos[s] for s in pairs[:, 0]], [pos[d] for d in pairs[:, 1]]], np.int64).reshape(2, -1)
        xs.append(torch.from_numpy(x)); eis.append(torch.from_numpy(ei))
    return dict(x=xs, edge_index=eis, node_ids=torch.from_numpy(node_ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--view", default="full", choices=["full", "sink"],
                    help="sink: solo las filas con el sink como origen o destino; mismas muestras y folds")
    ap.add_argument("--max-per-cell", type=int, default=None, help="tope de muestras por clase y fold")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    groups = load_groups(args.data)

    cand = {c: {f: [] for f in range(N_FOLDS)} for c in range(len(CLASSES))}
    meta_groups = []
    for gi, g in enumerate(groups):
        starts, lo, hi = window_slices(g["t"])

        ws = np.array([w for w in range(T - 1, len(starts)) if hi[w] > lo[w]])

        blocks = np.array_split(ws, N_FOLDS)
        bounds = [(starts[blocks[k][-1]] + WIN + starts[blocks[k + 1][0] - T + 1]) / 2 for k in range(N_FOLDS - 1)]
        n_ok = 0
        for f, blk in enumerate(blocks):
            for w in blk:
                s_begin, s_end = starts[w - T + 1], starts[w] + WIN
                if f > 0 and s_begin < bounds[f - 1] + GAP:
                    continue
                if f < N_FOLDS - 1 and s_end > bounds[f] - GAP:
                    continue
                cand[g["cls"]][f].append((gi, int(w))); n_ok += 1
        meta_groups.append((g["name"], g["cls"], len(starts), n_ok))
        g["lo"], g["hi"] = lo, hi
        if args.view == "sink":
            g["vis"] = (g["src"] == SINK) | (g["dst"] == SINK)

    per_cf = min(len(cand[c][f]) for c in cand for f in cand[c])
    per_cf = min(per_cf, args.max_per_cell or per_cf)
    print("candidatos por clase/fold:", {c: [len(cand[c][f]) for f in range(N_FOLDS)] for c in cand})
    print("muestras por clase y fold (balanceado):", per_cf)

    samples, labels, folds, origin = [], [], [], []
    for c in range(len(CLASSES)):
        for f in range(N_FOLDS):
            pool = cand[c][f]

            by_g = {}
            for gi, w in pool:
                by_g.setdefault(gi, []).append(w)
            gids = sorted(by_g)
            if False:
                raise RuntimeError(f"Clase {c} fold {f}: solo {len(pool)} candidatos")

            quota, left, open_ = {gi: 0 for gi in gids}, per_cf, list(gids)
            while left > 0:
                share = max(1, left // len(open_))
                for gi in list(open_):
                    take = min(share, len(by_g[gi]) - quota[gi], left)
                    quota[gi] += take; left -= take
                    if quota[gi] == len(by_g[gi]):
                        open_.remove(gi)
                    if left == 0:
                        break
            for gi in gids:
                ws = by_g[gi]
                if quota[gi] == 0:
                    continue
                for w in sorted(rng.choice(ws, quota[gi], replace=False)):
                    g = groups[gi]
                    samples.append(build_sample(g, g["lo"], g["hi"], list(range(w - T + 1, w + 1))))
                    labels.append(c); folds.append(f); origin.append((gi, int(w)))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(samples=samples, y=torch.tensor(labels), fold=torch.tensor(folds),
                    origin=torch.tensor(origin), classes=CLASSES, feats=FEATS,
                    groups=meta_groups, cfg=dict(win=WIN, step=STEP, T=T, gap=GAP, seed=args.seed, view=args.view)),
               args.out)
    print("grupos:")
    for m in meta_groups:
        print("  ", m)
    y = np.array(labels); fo = np.array(folds)
    print("muestras:", len(y), "por clase:", np.bincount(y).tolist(), "por fold:", np.bincount(fo).tolist())
    nn_ = [s["node_ids"].numel() for s in samples]
    ne = [sum(e.shape[1] for e in s["edge_index"]) / T for s in samples]
    print(f"nodos/muestra media={np.mean(nn_):.1f} max={max(nn_)}  aristas/snapshot media={np.mean(ne):.1f}")


if __name__ == "__main__":
    main()
