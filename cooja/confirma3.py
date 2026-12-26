import json
import os
import sys
from pathlib import Path

os.environ.setdefault("COOJA_AUSENTE", "1")
RAIZ = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(RAIZ), str(RAIZ / "cooja"), str(RAIZ / "audit_scripts")]
import datos as D
import entrena as E

W, F = os.environ["MODELO3"], "_fabricados"
MODELOS = {("tgnnr", ""): [(W + F, "")], **{(m, "sin_memoria"): [(m + "_sin_memoria", "")] for m in ("tgcn", "rf", "xgb", "rf_nodo", "tgcn_paper")}, ("tgcn", "gemelo"): [(f"{W}_tgcn_nodo{F}", "")],
           **{(m, "mejor"): [tuple(x) for x in L] for m, L in json.loads((RAIZ / "cooja/mejores3.json").read_text(encoding="utf-8")).items()}, ("anterior", ""): [("g50_40" + F, "")],
           ("tgnnr", "sin_grafo"): [(f"{W}_sin_mensajes{F}", "")], ("tgnnr", "sin_memoria"): [(f"{W}_sin_memoria{F}", "")], ("tgnnr", "sin_fabricados"): [(W + "_reales", "")], ("tgnnr", "sin_extremos"): [(f"{W}_sin_extremos{F}", "")], ("tgnnr", "sin_arreglo"): [(f"{W}_sin_arreglo{F}", "")]}
if W != "g50_40x":
    MODELOS["tgnnr", "memoria_siempre"] = [("g50_40x" + F, "")]
else:
    MODELOS["tgnnr", "memoria_a_medias"] = [("gm50_40x" + F, "")]
E.SIN_NODO |= {("tgcn", "sin_memoria")}; E.MED["atacante_des"] = .05
E.archivos = lambda m, q, s, p: [(E.OUT / c / f"s{s}" / f"p{p[0]}{p[1]}.npz", v) for c, v in MODELOS[m, q]]

if __name__ == "__main__":
    E.TODO = list(MODELOS); E.tabla(int(os.environ.get("COOJA_B", 1000)), un=dict(tercera=D.TERCERA, anteriores=D.DESCONOCIDOS + D.NUEVOS)[sys.argv[1]])
