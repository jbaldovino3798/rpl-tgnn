import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = ["cooja", "."]


def corre(k, r, n=1000):
    d = T / f"k{k}r{r}"; q = subprocess.run([sys.executable, "-W", "ignore", "-X", "utf8", "cooja/a_c.py", str(C / M), "42", str(k), str(B), str(d), str(n)], env={**os.environ, "RED": str(r), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}, capture_output=True, text=True, encoding="utf-8"); assert q.returncode == 0, q.stderr[-1500:]; return json.loads((d / "resultado.json").read_text())


if __name__ == "__main__":
    import elige_compresion as L
    C, M, G, B, T = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), Path(sys.argv[5]); T.mkdir(parents=True, exist_ok=True)

    def pesa(m, b):

        f = T / f"{m}_{b}.bin"; D = [{q[2:]: z[q] for q in z.files if q.startswith("0|") and "rango." not in q} for o in range(1, 5) for z in [np.load(C / m / f"s42/w0{o}.npz")]]; f.write_bytes(b"".join(L.binario(w, b) for w in D)); return dict(archivo=f.stat().st_size, parametros=sum(x.size for x in D[0].values()))
    P = {f"{m}|{b}": pesa(m, b) for m, b in ((M, B), (M, 8), (M, 32), ("maestro", 32), (G, B))}; print(P, flush=True)
    with ThreadPoolExecutor(4) as ex:
        R = list(ex.map(lambda q: corre(*q), [(k, r) for k in range(5) for r in range(1, 5)]))
    t = [corre(0, r) for r in range(1, 5)]; ms = [float(x["tiempo"].split(",")[1].split()[0]) for x in t]
    O = dict(tamanos=P, redes=len(R), ventanas=sum(x["ventanas"] for x in R), programa_por_red=max(int(x["tamano"][0]) + int(x["tamano"][1]) for x in R), pesos_por_red=R[0]["bytes_pesos"], ram_estatica=int(R[0]["tamano"][2]), dif_max=max(x["dif_max_red"] for x in R), dif_max_nodo=max(x["dif_max_nodo"] for x in R), dif_media=float(np.mean([x["dif_media_red"] for x in R])), mismo_nodo=float(np.mean([x["mismo_nodo"] for x in R])), enlaces_max=max(x["enlaces_max"] for x in R), ms_por_red=ms, ms_comite=sum(ms))
    O["programa_comite"] = O["programa_por_red"] + 3 * O["pesos_por_red"]; Path("results/_audit/cooja3_compresion_c.json").write_text(json.dumps(O, indent=1), encoding="utf-8"); print(json.dumps(O, indent=1))
