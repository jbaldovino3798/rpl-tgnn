import os
import sys
from pathlib import Path

os.environ.setdefault("COOJA_AUSENTE", "1")
RAIZ = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(RAIZ), str(RAIZ / "cooja"), str(RAIZ / "audit_scripts")]
import datos as D
import entrena as E

m, v, n = os.environ["ELEGIDO"].split("|"); v = v.replace("fp32", ""); C, G = Path(os.environ["COMP"]), os.environ.get("GEMELO"); GRANDE = E.OUT / os.environ.get("GRANDE", "g50_40x_fabricados")
MODELOS = {("tgnnr", ""): (C / m, v), ("grande", ""): (GRANDE, ""), ("comite", ""): (C / m, v), ("solo", ""): (C / m.replace("dest", "solo"), v), ("fp32", ""): (C / m, ""), **{(x, "sin_memoria"): (E.OUT / f"{x}_sin_memoria", "") for x in ("tgcn", "rf", "xgb", "rf_nodo", "tgcn_paper")}}
if G:
    MODELOS["tgcn", "gemelo_comp"] = (C / G, v); MODELOS["tgcn", "gemelo_grande"] = (E.OUT / "g50_40x_tgcn_nodo_fabricados", "")
if n == "cuatro":
    del MODELOS["comite", ""]
if n == "una":
    E.UNA |= {("tgnnr", ""), ("solo", ""), ("fp32", ""), ("tgcn", "gemelo_comp")}
E.SIN_NODO |= {("tgcn", "sin_memoria")}; E.MED["atacante_des"] = .05
E.archivos = lambda a, q, s, p: [(MODELOS[a, q][0] / f"s{s}" / f"p{p[0]}{p[1]}.npz", MODELOS[a, q][1])]

if __name__ == "__main__":
    E.TODO = list(MODELOS); E.tabla(int(os.environ.get("COOJA_B", 1000)), un=dict(tercera=D.TERCERA, anteriores=D.DESCONOCIDOS + D.NUEVOS, nuevos=D.NUEVOS)[sys.argv[1]])
