import json
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import traza as T

LEJOS = 9999; rad = lambda i: {1: 17, 17: 1}.get(i, i)


def iguales(a, b, hasta):

    n = [int((z["t"] < hasta).sum()) for z in (a, b)]; m = min(n); d = np.zeros(m, bool)
    for c in ("t", "src", "dst", "kind"):
        d |= np.abs(a[c][:m].astype(float) - b[c][:m]) > 1e-6
    return float(a["t"][np.argmax(d)]) if d.any() else None if n[0] == n[1] else float((a if n[0] > m else b)["t"][m])


def medidas(z, x, t0, t1, intervalo):

    m = (z["t"] >= t0) & (z["t"] < t1); s, d, k = z["src"][m], z["dst"][m], z["kind"][m]; T_ = t1 - t0; propio = T_ * 1000 / intervalo; rec, env = int(((d == x) & (k == 0)).sum()), int(((s == x) & (k == 0)).sum())
    return dict(recibe=rec, envia=env, reenvia=(env - propio) / rec if rec else np.nan, propio=env - rec, dis=int(((s == x) & (k == 2)).sum()), dio=int(((s == x) & (k == 3)).sum()), dao=int(((s == x) & (k == 1)).sum()), dio_red=int((k == 3).sum()), dao_red=int((k == 1).sum()), llega=int(((d == 17) & (k == 0)).sum()) / (16 * propio), total=int((s == x).sum()))


def bien(e, a, c, antes):

    return {"Blackhole": a["reenvia"] < .1 < .7 < c["reenvia"], "Selective_Forward": .3 < a["reenvia"] < .7 < c["reenvia"], "Rank": a["dio"] > c["dio"], "Sinkhole": a["dio"] > c["dio"], "Worst_Parent": a["dio"] > c["dio"], "Local_Repair": a["dio"] >= c["dio"] + 8,
            "Version": a["dio_red"] >= 1.5 * c["dio_red"] + 10, "DIS": a["dis"] >= 150, "DIO_Flood": a["dio"] >= 150, "Random_Rank": a["dio"] >= c["dio"] + 8, "Data_Flood": a["propio"] > 5 * c["propio"], "Gradual_Sinkhole": a["dio"] >= c["dio"] + 8, "DAO_Flood": a["dao"] >= 150, "OnOff_Blackhole": .3 < a["reenvia"] < .7 < c["reenvia"], "Sinkhole_Blackhole": a["reenvia"] < .1 and a["dio"] > c["dio"], "Radio_OnOff": 0 < a["envia"] < .75 * c["envia"], "Apagado": a["total"] == 0 < c["total"], "Nuevo": antes["total"] == 0 < a["envia"], "Trafico": a["propio"] > 1.6 * c["propio"], "Radio": True, "Reparacion": a["dio_red"] >= 1.5 * c["dio_red"] + 10}[e]


def trazas(plan, carpeta):
    P = json.loads(Path(plan).read_text(encoding="utf-8")); D = Path(carpeta); mal = 0; print(f"{'simulación':24s} nodo inicio  idéntica hasta el inicio | recibe reenvía propios  DIS  DIO  DAO | red: DIO  DAO  entrega | resultado   (entre paréntesis, la limpia a la misma hora)")
    for r in sorted({q["red"] for q in P["sims"].values()}):
        L = np.load(D / f"Limpia_{r:02d}.npz"); L = {c: L[c] for c in ("t", "src", "dst", "kind")}
        for n, q in P["sims"].items():
            if q["red"] != r or q["esc"] == "Limpia":
                continue
            z = np.load(D / f"{n}.npz"); z = {c: z[c] for c in ("t", "src", "dst", "kind")}; ini = q["inicio"] - P["t0"]; d = None if q["esc"] == "Nuevo" else iguales(z, L, ini); x = rad(q["nodo"] or 1); a, c, b = (medidas(u, x, t, t + 300, P["intervalo"]) for u, t in ((z, ini + 5), (L, ini + 5), (z, ini - 300))); ok = bien(q["esc"], a, c, b) and d is None; mal += not ok
            v = lambda k, f="{:.0f}": f"{f.format(a[k])} ({f.format(c[k])})"
            print(f"{n:24s} {q['nodo']:4d} {ini:6.1f}  {'sí' if d is None and q['esc'] != 'Nuevo' else '—' if d is None else f'NO, desde {d:.1f} s':24s} | {v('recibe')} {v('reenvia', '{:.2f}')} {v('propio')} | {v('dis')} {v('dio')} {v('dao')} | {v('dio_red')} {v('dao_red')} {v('llega', '{:.2f}')} | {'BIEN' if ok else 'REVISAR'}")
    print("por revisar:", mal); return mal


def tshark(crudo, sims):


    F = {0: "udp", 1: "icmpv6.type==155 && (icmpv6.code==2 || icmpv6.code==3)", 2: "icmpv6.type==155 && icmpv6.code==0", 3: "icmpv6.type==155 && icmpv6.code==1"}
    for n in sims:
        f = Path(crudo) / n / "radio-log.pcap"; L, fcs = T.leer(f); C = Counter(T.clase(q[3]) for _, b in L if len(b) > 9 for q in [T.marco(b)] if q); b = f.read_bytes()
        with TemporaryDirectory() as d:
            g = Path(d) / "copia.pcap"; g.write_bytes(b[:20] + struct.pack(">I" if b[0] == 0xA1 else "<I", 195 if fcs else 230) + b[24:]); S = {k: len(subprocess.run(["tshark", "-r", str(g), "-Y", f"({v}) && !(icmpv6.type < 128)", "-T", "fields", "-e", "frame.number"], capture_output=True, text=True, check=True).stdout.splitlines()) for k, v in F.items()}
        print(f"{n}: nuestro {[C[k] for k in F]}, tshark {[S[k] for k in F]} (datos, DAO, DIS, DIO) {'IGUAL' if all(C[k] == S[k] for k in F) else 'DISTINTO'}; de otro tipo {C[None]}")


if __name__ == "__main__":
    if sys.argv[1] == "trazas":
        sys.exit(int(trazas(*sys.argv[2:4]) > 0))
    tshark(sys.argv[2], sys.argv[3:])
