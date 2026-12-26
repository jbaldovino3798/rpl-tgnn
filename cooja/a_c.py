import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("COOJA_AUSENTE", "1"); sys.path[:0] = ["cooja", "."]
import entrena as E

R, NE = E.R, 272


def cabecera(z, k, bits):

    w = {n.split("|")[1]: z[n] for n in z.files if n.startswith(f"{k}|")}; H = w["en.weight"].shape[0]; C = sum(n.endswith(".u.weight") for n in w); t = 2 ** (bits - 1) - 1; o, nb = [], 0; fl = lambda v: ",".join(f"{x:.9g}f" if "." in f"{x:.9g}" or "e" in f"{x:.9g}" else f"{x:.9g}.0f" for x in np.ravel(v))

    def capa(var, n, dentro=False):
        nonlocal nb
        x = w[n + ".weight"]; s = np.maximum(np.abs(x).max(1), 1e-12) / t; q = np.round(x / s[:, None]).astype(int).ravel(); a, b = map(float, w["rango." + n]); e = max(b - a, 1e-9) / 255; v = var.replace("[", "").replace("]", "")
        if bits == 4:
            q = np.r_[q, np.zeros(len(q) % 2, int)].reshape(-1, 2); q = ((q[:, 0] & 15) | ((q[:, 1] & 15) << 4)).astype(np.uint8).astype(np.int8)
        o.append(f"static const int8_t {v}_w[] = {{{','.join(map(str, q))}}};\nstatic const float {v}_s[] = {{{fl(s)}}}, {v}_b[] = {{{fl(w[n + '.bias'])}}};"); nb += len(q) + 4 * len(s) * 2; return f"{{{v}_w, {v}_s, {v}_b, {np.float32(e):.9g}f, {int(np.round(-a / e))}, {x.shape[1]}, {x.shape[0]}}}"
    D = {v: capa(v, n) for v, n in dict(EN="en", EE="ee", NO0="nodo.0", NO3="nodo.3", RE0="red.0", RE3="red.3").items()}; M = [[capa(f"M{c}{d}", f"capas.{c}.m{d + 1}") for d in range(2)] for c in range(C)]; U = [capa(f"U{c}", f"capas.{c}.u") for c in range(C)]
    tam = f"#define N {R.N}\n#define T {R.T}\n#define F {w['en.weight'].shape[1]}\n#define FE {w['ee.weight'].shape[1]}\n#define NE {NE}\n"; ln = [np.stack([w[f"capas.{c}.ln.{x}"] for c in range(C)]) for x in ("weight", "bias")]; nb += 8 * H * C
    pone = "\n".join([f"static const capa_t {v} = {d};" for v, d in D.items()] + [f"static const capa_t M_[{C}][2] = {{{','.join('{' + ','.join(m) + '}' for m in M)}}};", f"static const capa_t U_[{C}] = {{{','.join(U)}}};"] + [f"static const float {n}[{C}][{H}] = {{{','.join('{' + fl(r) + '}' for r in x)}}};" for n, x in zip(("LNW", "LNB"), ln)])
    return tam, f'#include "tam.h"\n#define H {H}\n#define CAPAS {C}\n#define BITS {bits}\n#define ENT {max(5 * H, 3 * H + 4)}\n' + "\n".join(o) + "\n#define CAPAS_TABLA \\\n" + pone.replace("\n", " \\\n") + "\n", nb


if __name__ == "__main__":
    mod, s, k, bits, sal = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]); n = int(sys.argv[6]) if len(sys.argv) > 6 else 2000; v = (k + int(os.environ.get('RED', 1))) % 5; p = f"{min(k, v)}{max(k, v)}"; sal.mkdir(parents=True, exist_ok=True)
    tam, cab, nb = cabecera(np.load(mod / f"s{s}/w{p}.npz"), k, bits); (sal / "tam.h").write_text(tam); (sal / "modelo.h").write_text(cab); c = Path("cooja/c/modelo.c").read_text(encoding="utf-8").replace("uint16_t m, n; } capa_t;", "uint16_t m, n; } capa_t;\nCAPAS_TABLA"); (sal / "modelo.c").write_text(c, encoding="utf-8"); (sal / "prueba.c").write_text(Path("cooja/c/prueba.c").read_text(encoding="utf-8"), encoding="utf-8")
    d = E.Datos(); q = np.sort(np.random.default_rng(1).choice(len(d.un[k]), n, replace=False)); g = d.grafo(d.un[k][q], 2); b = bytearray(); P = g["p"]
    for a in range(n):
        x, y = P[a], P[a + 1]; b += np.int32(y - x).tobytes() + g["x"][a].numpy().tobytes() + g["i"][x:y].numpy().astype(np.uint8).tobytes() + g["j"][x:y].numpy().astype(np.uint8).tobytes() + g["e"][x:y].numpy().tobytes()
    (sal / "ventanas.bin").write_bytes(b); m = "/mnt/" + str(sal.resolve()).replace("\\", "/").replace(":", "", 1); m = m[:5] + m[5].lower() + m[6:]
    r = subprocess.run(["wsl.exe", "-d", "Ubuntu-22.04", "-e", "bash", "-c", f"cd '{m}' && gcc -Os -std=gnu11 -Wall -c modelo.c -o m.o && size m.o && gcc -O2 prueba.c m.o -lm -o prueba && ./prueba < ventanas.bin > salida.bin"], capture_output=True, text=True); print(r.stdout, r.stderr); O = np.fromfile(sal / "salida.bin", np.float32).reshape(n, 5 + R.N); z = np.load(mod / f"s{s}/p{p}.npz"); A, B = z[f"Puq{bits}_{k}"][q], z[f"Quq{bits}_{k}"][q]
    res = dict(ventanas=n, enlaces_max=int(np.diff(P).max()), bytes_pesos=nb, tamano=r.stdout.splitlines()[-1].split()[:3], tiempo=r.stderr.strip().splitlines()[-1], dif_max_red=float(np.abs(O[:, :5] - A).max()), dif_media_red=float(np.abs(O[:, :5] - A).mean()), dif_max_nodo=float(np.abs(O[:, 5:] - B).max()), mismo_nodo=float((O[:, 6:].argmax(1) == B[:, 1:].argmax(1)).mean())); print(json.dumps(res, indent=1)); (sal / "resultado.json").write_text(json.dumps(res, indent=1))
