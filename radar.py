from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DIR, OUT = Path("data/radar"), Path("results/_audit"); ATT = ["Blackhole", "Rank", "Version", "DIS"]; NETS = [101, 102, 103, 104, 105]
SIMS = [f"{a}/{n}" for a in ATT for n in NETS] + [f"Legitimate/{n}" for n in [*NETS, 111, 112, 113, 114, 115]]; BC = 9999; PER = 200


def parse(zp, name):
    import re
    z = zipfile.ZipFile(zp); a, n = name.split("/"); base = f"RADAR/16_Nodes_Dataset/{a}/Packet_Trace_1500s/"; start = bad = None
    if a != "Legitimate":
        start, bad = next((float(t) / 1e6, int(b)) for s, b, t in re.findall(r"(\d+)\s*:.*?nodes?: (\d+).*?time: ([\d.]+)", z.read(base + "attacks_start_time.txt").decode("utf-8", "replace")) if s == n)
    C = {"CONTROL_PACKET_TYPE/APP_NAME": "k", "DESTINATION_ID": "dst", "TRANSMITTER_ID": "tx", "RECEIVER_ID": "rx", "PHY_LAYER_START_TIME(US)": "t", "RPL_RANK": "rank", "RPL_VERSION": "ver"}; L = []; tot = 0
    num = lambda s: pd.to_numeric(s.astype(str).str.extract(r"-(\d+)$")[0], errors="coerce")
    for d in pd.read_csv(z.open(base + n + ".csv"), usecols=list(C), chunksize=400_000, dtype={c: "category" for c in list(C)[:4]}, na_values=["N/A"], low_memory=False):
        d = d.rename(columns=C); tot += len(d); m = {}
        for c in ("tx", "rx", "dst"):
            m[c] = d[c].cat.categories.to_series(); m[c] = d[c].map(dict(zip(m[c], num(m[c]).fillna(-1)))).astype(float).fillna(-1).to_numpy(int); d[c + "_iot"] = d[c].astype(str).str.startswith(("SENSOR", "SINKNODE", "Broadcast")) if c != "dst" else True
        k = d.k.astype(str).to_numpy(); kind = np.select([k == "DAO", k == "DIS", k == "DIO", np.char.startswith(k.astype("U12"), "OSPF")], [1, 2, 3, 9], 0); b = d.dst.astype(str).str.startswith("Broadcast").to_numpy()
        q = pd.DataFrame(dict(t=pd.to_numeric(d.t, errors="coerce").to_numpy() / 1e6, src=m["tx"], dst=np.where(b, BC, m["rx"]), kind=kind, rank=pd.to_numeric(d["rank"], errors="coerce").to_numpy(), ver=pd.to_numeric(d.ver, errors="coerce").to_numpy()))[(d.tx_iot & d.rx_iot).to_numpy() & (kind != 9)]
        L.append(q[q.t.notna()].drop_duplicates(["t", "src", "dst"]))
    q = pd.concat(L).drop_duplicates(["t", "src", "dst"]).sort_values("t", kind="stable"); DIR.mkdir(parents=True, exist_ok=True)
    np.savez(DIR / f"{a}_{n}.npz", **{c: q[c].to_numpy() for c in q}, start=start or np.nan, bad=bad or -1)
    c = np.bincount(q.kind, minlength=4)[:4]; print(f"{name:16s} filas {tot:8d} -> transmisiones {len(q):7d} | dur {q.t.max():.0f} s | inicio {start} nodo {bad} | datos/DAO/DIS/DIO {c.tolist()} | tx/s antes {(q.t < (start or 600)).sum() / (start or 600):.1f} después {(q.t >= (start or 600)).sum() / max(q.t.max() - (start or 600), 1):.1f}")


def feats(win):
    import build_dataset as B, build_trace as T
    from baselines import seq_features
    B.WIN, B.STEP = win, win / 2; rng = np.random.default_rng(0); S, M = [], []
    for i, n in enumerate(SIMS):
        z = np.load(DIR / (n.replace("/", "_") + ".npz")); a = n.split("/")[0]; g = dict(t=z["t"], src=z["src"], dst=z["dst"], X=np.stack([z["kind"] == c for c in (1, 2, 3)], 1).astype(np.float32), t0=z["t"][0])
        st, lo, hi = B.window_slices(g["t"]); w = np.array([w for w in range(B.T - 1, len(st)) if hi[w] > lo[w]]); b, e = st[w - B.T + 1], st[w] + win; s = float(z["start"])
        pools = [(0, w)] if a == "Legitimate" else [(ATT.index(a) + 1, w[b >= s]), (0, w[e < s])]
        for c, p in pools:
            for v in np.sort(rng.choice(p, min(PER if c or a == "Legitimate" else PER // 2, len(p)), replace=False)):
                S.append(T.build_sample(g, lo, hi, range(v - B.T + 1, v + 1))); M.append((i, c, st[v]))
    np.savez(DIR / f"feats_{win}.npz", S=seq_features(S), M=np.array(M)); print("muestras", len(M), "nodos/muestra", round(float(np.mean([len(s["node_ids"]) for s in S])), 1))


def fold(win, k, jobs):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score, roc_auc_score
    from xgboost import XGBClassifier
    z = np.load(DIR / f"feats_{win}.npz"); S, M = z["S"], z["M"]; sim = M[:, 0].astype(int); y = M[:, 1].astype(int); net = np.array([int(SIMS[i].split("/")[1]) for i in sim]); leg = np.array([SIMS[i].startswith("Leg") for i in sim]); te = np.isin(net, [101 + k, 111 + k]); tr = ~te
    w = np.zeros(tr.sum()); yt, st = y[tr], sim[tr]
    for c in range(5):
        q = np.unique(st[yt == c]); [w.__setitem__((st == s) & (yt == c), 1 / len(q) / ((st == s) & (yt == c)).sum()) for s in q]
    w *= len(w) / w.sum(); R = {}
    for nw in (1, 5):
        X = S[:, -nw:].reshape(len(S), -1)
        for m, C in (("xgb", XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, random_state=42, n_jobs=jobs)), ("rf", RandomForestClassifier(200, max_depth=24, n_jobs=jobs, random_state=42))):
            P = C.fit(X[tr], yt, sample_weight=w).predict_proba(X[te]); s = 1 - P[:, 0]; t = y[te]; a = t > 0; p = P.argmax(1); late = a | (leg[te] & (M[te, 2] > 600))
            R[f"{m}_{nw}w"] = dict(auc=float(roc_auc_score(a, s)), auc_late=float(roc_auc_score(a[late], s[late])), auc_by_attack=[float(roc_auc_score(a[i], s[i])) for c in range(1, 5) for i in [late & ((t == c) | (t == 0))]], f1=float(f1_score(t, p, average="macro")), recall=float((p[a] > 0).mean()), fpr=float((p[~a] > 0).mean()))
    json.dump(R, open(OUT / f"radar_{win}_{k}.json", "w"), indent=1)


def data(k, win=5.0, per=300):

    import build_dataset as B, build_trace as T, torch
    B.WIN, B.STEP = win, win / 2; rng = np.random.default_rng(42); S, y, fo, o = [], [], [], []
    for i, n in enumerate(SIMS):
        z = np.load(DIR / (n.replace("/", "_") + ".npz")); a, net = n.split("/"); q = int(net) - (111 if int(net) > 110 else 101); sw = lambda v: np.where(v == 17, 1, np.where(v == 1, 17, v))
        g = dict(t=z["t"], src=sw(z["src"]), dst=sw(z["dst"]), X=np.stack([z["kind"] == c for c in (1, 2, 3)], 1).astype(np.float32), t0=z["t"][0]); st, lo, hi = B.window_slices(g["t"])
        w = np.array([w for w in range(B.T - 1, len(st)) if hi[w] > lo[w]]); b, e = st[w - B.T + 1], st[w] + win; s = float(z["start"])
        for c, p, m in ([(0, w, per // 4)] if a == "Legitimate" else [(ATT.index(a) + 1, w[b >= s], per), (0, w[e < s], per // 8)]):
            for v in np.sort(rng.choice(p, min(m, len(p)), replace=False)):
                S.append(T.build_sample(g, lo, hi, range(v - B.T + 1, v + 1))); y.append(c); fo.append(q + k if k < 0 else 0 if q == k else 1 if q == (k + 1) % 5 else 2); o.append((i, int(v)))
    if k < 0:
        fo = [f - k for f in fo]
    torch.save(dict(samples=S, y=torch.tensor(y), fold=torch.tensor(fo), origin=torch.tensor(o), classes=["normal", "blackhole", "rank", "version", "flooding"], feats=T.FEATS, groups=[(n.replace("/", ":"), 0) for n in SIMS]), DIR / f"k{k}.pt" if k >= 0 else "data/radar.pt")
    print(f"k{k}: por clase {np.bincount(y).tolist()} test/val/train {np.bincount(fo).tolist()} nodos {np.mean([len(s['node_ids']) for s in S]):.1f} aristas {np.mean([s['edge_index'][-1].shape[1] for s in S]):.1f}")


OTHER = ["Clone_ID", "Continuous_Sinkhole", "Delayed_Reply", "Hello_Flood", "Local_Repair", "Replay", "Selective_Forward", "Sinkhole", "Sybil", "Wormhole", "Worst_Parent"]
SIN_EFECTO = ("Delayed_Reply",)


def link_use(n, t_max=500):

    z = np.load(DIR / (n.replace("/", "_") + ".npz")); m = (z["t"] < t_max) & (z["dst"] != BC); e, c = np.unique(z["src"][m] * 100 + z["dst"][m], return_counts=True); return dict(zip(e.tolist(), (c / c.sum()).tolist()))


def unknown(win=5.0, per=150):


    import build_dataset as B, build_trace as T, torch
    B.WIN, B.STEP = win, win / 2; rng = np.random.default_rng(7); D = torch.load("data/radar.pt", weights_only=False); q0 = lambda n: int(n.split("/")[1]) - (111 if int(n.split("/")[1]) > 110 else 101)
    K = {n: link_use(n) for n in SIMS}; S, y, fo, o, G, info = D["samples"], D["y"].tolist(), D["fold"].tolist(), D["origin"].tolist(), list(D["groups"]), {}
    sw = lambda v: np.where(v == 17, 1, np.where(v == 1, 17, v))
    for ai, a in enumerate(OTHER):
        for net in NETS:
            n = f"{a}/{net}"; u = link_use(n); sim, best = max((sum(min(u.get(e, 0), v.get(e, 0)) for e in {**u, **v}), m) for m, v in K.items()); f = q0(best) if sim > .5 else net - 101; info[n] = [round(sim, 3), best, f]
            z = np.load(DIR / f"{a}_{net}.npz"); g = dict(t=z["t"], src=sw(z["src"]), dst=sw(z["dst"]), X=np.stack([z["kind"] == c for c in (1, 2, 3)], 1).astype(np.float32), t0=z["t"][0]); st, lo, hi = B.window_slices(g["t"])
            w = np.array([w for w in range(B.T - 1, len(st)) if hi[w] > lo[w]]); b, e = st[w - B.T + 1], st[w] + win; s = float(z["start"]); G.append((n.replace("/", ":"), 0))
            for c, p, m in ((5 + ai, w[b >= s], per), (0, w[e < s], per // 2)):
                for v in np.sort(rng.choice(p, min(m, len(p)), replace=False)):
                    S.append(T.build_sample(g, lo, hi, range(v - B.T + 1, v + 1))); y.append(c); fo.append(10 + f); o.append((len(G) - 1, int(v)))
    torch.save(dict(samples=S, y=torch.tensor(y), fold=torch.tensor(fo), origin=torch.tensor(o), classes=[*D["classes"], *OTHER], feats=D["feats"], groups=G), "data/radar_plus.pt"); json.dump(info, open(OUT / "radar_networks.json", "w"), indent=1)
    n0 = len(D["y"]); print(f"añadidas {len(y) - n0} muestras ({sum(c >= 5 for c in y[n0:])} de ataque) | por fold {np.bincount(np.array(fo[n0:]) - 10).tolist()} | redes ya usadas {sum(v[0] > .5 for v in info.values())}/55; parecido máximo de las nuevas {max([v[0] for v in info.values() if v[0] <= .5], default=0)}")


def show():
    for win in (0.5, 5.0):
        R = [json.load(open(OUT / f"radar_{win}_{k}.json")) for k in range(5)]; print(f"\n== ventanas de {win} s, red de test no vista")
        for m in R[0]:
            g = lambda c: np.array([r[m][c] for r in R]); print(f"{m:7s} AUC {g('auc').mean():.3f} ± {g('auc').std(ddof=1):.3f} {g('auc').round(2)} | solo normales tardías {g('auc_late').mean():.3f} | macro-F1 {g('f1').mean():.3f} | recall {g('recall').mean():.2f} FPR {g('fpr').mean():.2f} | {dict(zip(ATT, g('auc_by_attack').mean(0).round(2).tolist()))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["parse", "feats", "fold", "show", "data", "unknown"]); ap.add_argument("--zip"); ap.add_argument("--name"); ap.add_argument("--win", type=float, default=0.5); ap.add_argument("--k", type=int, default=0); ap.add_argument("--jobs", type=int, default=2); a = ap.parse_args()
    dict(parse=lambda: parse(a.zip, a.name), feats=lambda: feats(a.win), fold=lambda: fold(a.win, a.k, a.jobs), show=show, data=lambda: data(a.k), unknown=unknown)[a.what]()
