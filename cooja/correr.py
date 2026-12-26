import argparse
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

R = Path.home() / "redes"; GUARDA = ("radio-log.pcap", "events.log", "script.log")


def una(crudo, n, q, libres):
    w = libres.get(); t = time.time()
    try:
        tmp = w / "salida"; shutil.rmtree(tmp, ignore_errors=True); shutil.copy(crudo / f"{n}.csc", w / f"{n}.csc")
        r = subprocess.run([R / "cooja/build/install/cooja/bin/cooja", f"-nogui={w / n}.csc", f"-contiki={R / 'contiki-ng'}", f"-cooja={R / 'cooja'}", f"-datatrace={tmp}", f"-logdir={w}"], cwd=w, capture_output=True, text=True)
        guion = (tmp / "script.log").read_text() if (tmp / "script.log").exists() else ""
        T = [int(l.split("\t")[0]) / 1e6 for l in guion.splitlines() if "\tpon " in l]; a_tiempo = not q["inicio"] or any(abs(t - q["inicio"]) < .002 for t in T)
        if r.returncode or "TEST OK" not in guion or "ERROR" in guion or not a_tiempo:
            (crudo / f"{n}.fallo.txt").write_text(f"código {r.returncode}, a tiempo: {a_tiempo}\n{guion[-3000:]}\n{r.stdout[-6000:]}\n{r.stderr[-3000:]}"); return f"FALLO {n}: ver {n}.fallo.txt"
        d = crudo / f"{n}.tmp"; shutil.rmtree(d, ignore_errors=True); d.mkdir()
        for f in GUARDA:
            shutil.copy(tmp / f, d / f)
        d.rename(crudo / n); return f"OK {n} {time.time() - t:.0f} s, {(crudo / n / GUARDA[0]).stat().st_size / 1e6:.1f} MB"
    finally:
        libres.put(w)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("crudo", type=Path); a.add_argument("--par", type=int, default=6); a.add_argument("--solo", nargs="*"); a = a.parse_args()
    P = json.loads((a.crudo / "plan.json").read_text())["sims"]; S = [n for n in P if (not a.solo or n in a.solo) and not (a.crudo / n).exists()]; print(len(S), "simulaciones", flush=True); libres = Queue()
    for i in range(a.par):
        w = R / f"w{i}"; shutil.rmtree(w, ignore_errors=True); shutil.copytree(R / "base", w); libres.put(w)
    with ThreadPoolExecutor(a.par) as ex:
        for m in ex.map(lambda n: una(a.crudo, n, P[n], libres), S):
            print(m, flush=True)
    print("FIN")
