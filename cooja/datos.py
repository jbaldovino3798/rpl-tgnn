import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(RAIZ), str(RAIZ / "audit_scripts")]
CONOCIDOS, DESCONOCIDOS, CAMBIOS = ("Blackhole", "Rank", "Version", "DIS"), ("Sinkhole", "Selective_Forward", "Local_Repair", "Worst_Parent"), ("Apagado", "Nuevo", "Trafico", "Radio", "Reparacion")
NUEVOS = ("DIO_Flood", "Random_Rank", "Data_Flood", "Gradual_Sinkhole")
TERCERA = ("DAO_Flood", "OnOff_Blackhole", "Sinkhole_Blackhole", "Radio_OnOff")


def una(q):
    import radar_denso as RD
    return RD.simulacion(*q)


def main(plan, trazas, salida, P=7):
    P_ = json.loads(Path(plan).read_text(encoding="utf-8"))["sims"]; redes = sorted({q["red"] for q in P_.values()}); assert len(redes) % 5 == 0
    G = [(f"{e}_{r:02d}", r, e) for E in ((*CONOCIDOS, "Limpia"), DESCONOCIDOS, NUEVOS if any(q["esc"] in NUEVOS for q in P_.values()) else (), TERCERA if any(q["esc"] in TERCERA for q in P_.values()) else (), CAMBIOS) for e in E for r in redes]; assert {g[0] for g in G} == set(P_), set(P_) ^ {g[0] for g in G}
    with ProcessPoolExecutor(P) as ex:
        L = list(ex.map(una, [(g[0], str(trazas)) for g in G], chunksize=2))
    D = Path(salida); D.mkdir(parents=True, exist_ok=True)
    for c, i in (("enl", 1), ("nodo", 2), ("tab", 3)):
        np.save(D / f"{c}.npy", np.concatenate([r[i] for r in L]).astype(np.float32))
    nombre = lambda r, e: f"Legitimate:{r:02d}" if e == "Limpia" else f"Legitimate:{r:02d}~{e}" if e in CAMBIOS else f"{e}:{r:02d}"; es = np.array([e in CAMBIOS for _, _, e in G]); t0 = np.array([r[6] for r in L])
    np.savez(D / "meta.npz", G=np.array([nombre(r, e) for _, r, e in G]), sim=np.concatenate([np.full(len(r[4]), i) for i, r in enumerate(L)]), w=np.concatenate([np.arange(len(r[4])) for r in L]), t=np.concatenate([r[4] for r in L]), hay=np.concatenate([r[5] for r in L]),
             inicio=np.where(es, np.nan, t0), cambio=np.where(es, t0, np.nan), malo=np.array([r[7] for r in L]), red=np.array([r for _, r, _ in G]), grupo=np.array([redes.index(r) * 5 // len(redes) for _, r, _ in G]))
    print(len(G), "simulaciones,", sum(len(r[4]) for r in L), "ventanas en", D)


if __name__ == "__main__":
    main(*sys.argv[1:4], *map(int, sys.argv[4:5]))
