import argparse
import json
import random
from pathlib import Path
from xml.sax.saxutils import escape

N, ALCANCE, VECINOS, T0, DUR = 17, 50, 5, 900, 1500
CONOCIDOS, DESCONOCIDOS = ("Blackhole", "Rank", "Version", "DIS"), ("Sinkhole", "Selective_Forward", "Local_Repair", "Worst_Parent")
NUEVOS = ("DIO_Flood", "Random_Rank", "Data_Flood", "Gradual_Sinkhole")
TERCERA = ("DAO_Flood", "OnOff_Blackhole", "Sinkhole_Blackhole", "Radio_OnOff")
CAMBIOS = ("Apagado", "Nuevo", "Trafico", "Radio", "Reparacion")
cerca = lambda a, b: (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 <= ALCANCE ** 2


def topologia(r):

    q = random.Random(f"red-{r}")
    while True:
        P, falla = [(50, 50)], 0
        while len(P) < N and falla < 1600:
            p = (q.randint(0, 500), q.randint(0, 500)); v = [a for a in P if cerca(a, p)]; bien = 0 < len(v) <= VECINOS and all(sum(cerca(a, b) for b in P if b != a) < VECINOS for a in v) and p not in P
            P, falla = (P + [p], 0) if bien else (P, falla + 1)
        if len(P) == N:
            return P


def saltos(P, sin=None):

    d, cola = {1: 0}, [1]
    for a in cola:
        for b in range(1, N + 1):
            if b not in d and b != sin and cerca(P[a - 1], P[b - 1]):
                d[b] = d[a] + 1; cola.append(b)
    return d


def acciones(esc, x, t, intervalo):

    A = lambda nombre, valor=1, b=1, i=x: f"pon({i}, 'network_attacks_{nombre}', {valor}, {b});"; muere, vuelve = A("toggle_radio") + f" pon({x}, 'app_dead', 1, 1);", A("toggle_radio") + f" pon({x}, 'app_dead', 0, 1);"
    return {"Limpia": [], "Blackhole": [(t, A("udp_drop_rate", 100) + A("udp_drop_fwd"))], "Selective_Forward": [(t, A("udp_drop_rate", 50) + A("udp_drop_fwd"))],
            "Rank": [(t - 1, A("fake_rank_as_current_rank")), (t, f"pon({x}, 'network_attacks_rpl_dio_fake_rank', 2 * lee({x}, 'network_attacks_rpl_dio_fake_rank'), 2);" + A("rpl_dio_reset"))],
            "Sinkhole": [(t, A("rpl_dio_fake_rank", 128, 2) + A("rpl_dio_only_parent") + A("rpl_dio_reset"))], "Version": [(t, A("rpl_vna"))], "DIS": [(t, A("rpl_dfa_period", 1000, 4) + A("rpl_dfa"))],
            "Worst_Parent": [(t, A("worst_parent") + A("rpl_dio_fake_rank", 128, 2) + A("rpl_dio_reset"))], "Local_Repair": [(t, A("rpl_dio_reset"))] + [(t + 30 * i, A("local_repair_dio_send") + A("rpl_dio_reset") + A("rpl_dio_send")) for i in range(1, 60) if t + 30 * i < T0 + DUR],
            "DIO_Flood": [(t + i, A("rpl_dio_send")) for i in range(int(T0 + DUR - t))], "Random_Rank": [(t, A("rpl_dio_random_rank") + A("rpl_dio_reset"))] + [(t + 30 * i, A("rpl_dio_reset")) for i in range(1, 60) if t + 30 * i < T0 + DUR], "Data_Flood": [(t, f"pon({x}, 'app_interval_ms', {intervalo // 10}, 2);")],
            "Gradual_Sinkhole": [(t - 1, A("fake_rank_as_current_rank")), (t, A("rpl_dio_only_parent") + A("rpl_dio_reset"))] + [(t + 30 * i, f"pon({x}, 'network_attacks_rpl_dio_fake_rank', Math.max(128, lee({x}, 'network_attacks_rpl_dio_fake_rank') - 64), 2);" + A("rpl_dio_reset")) for i in range(1, 60) if t + 30 * i < T0 + DUR],
            "DAO_Flood": [(t, f"pon({x}, 'app_dao_flood', 1, 1);")], "OnOff_Blackhole": [(t, A("udp_drop_rate", 100))] + [(t + 30 * i + .1, A("udp_drop_fwd", 1 - i % 2)) for i in range(60) if t + 30 * i + .1 < T0 + DUR],
            "Sinkhole_Blackhole": [(t, A("rpl_dio_fake_rank", 128, 2) + A("rpl_dio_only_parent") + A("rpl_dio_reset") + A("udp_drop_rate", 100) + A("udp_drop_fwd"))], "Radio_OnOff": [(t + 30 * i, vuelve if i % 2 else muere) for i in range(60) if t + 30 * i < T0 + DUR],
            "Apagado": [(t, muere)], "Nuevo": [(2, muere), (t, vuelve)], "Trafico": [(t, f"pon({x}, 'app_interval_ms', {intervalo // 2}, 2);")], "Radio": [(t, "sim.getRadioMedium().SUCCESS_RATIO_RX = 0.8; log.log('pon todos SUCCESS_RATIO_RX 0.8\\n');")],
            "Reparacion": [(t, A("rpl_dag_version_bump", i=1) + A("rpl_dio_reset", i=1))]}[esc]


def guion(A, intervalo):

    A = [(1.5, f"for (var i = 2; i <= {N}; i++) {{ pon(i, 'app_interval_ms', {intervalo}, 2); }}")] + A
    return f"""TIMEOUT({(T0 + DUR + 60) * 1000});
function memoria(i) {{ return new org.contikios.cooja.mote.memory.VarMemory(sim.getMoteWithID(i).getMemory()); }}
function lee(i, nombre) {{ var m = memoria(i); return m.getInt16ValueOf(m.getVariable(nombre).addr); }}
function en(ms, nombre) {{ GENERATE_MSG(ms - sim.getSimulationTimeMillis(), nombre); }}
function pon(i, nombre, valor, bytes) {{
  var m = memoria(i);
  if (!m.variableExists(nombre)) {{ log.log("ERROR: falta la variable " + nombre + "\\n"); log.testFailed(); }}
  var a = m.getVariable(nombre).addr;
  if (bytes == 1) {{ m.setInt8ValueOf(a, valor); }} else if (bytes == 2) {{ m.setInt16ValueOf(a, valor); }} else {{ m.setInt32ValueOf(a, valor); }}
  log.log("pon " + i + " " + nombre + " " + valor + "\\n");
}}
var E = [
{chr(10).join(f"  function() {{ {c} }}," for _, c in A)}
  function() {{ log.testOK(); }}
];
{chr(10).join(f'en({round(s * 1000)}, "ev{i}");' for i, (s, _) in enumerate(A))}
en({(T0 + DUR) * 1000}, "ev{len(A)}");
while (true) {{
  YIELD();
  if (msg.startsWith("ev")) {{ E[parseInt(msg.substring(2))](); }}
}}
"""


COMUNES = "interfaces.Position interfaces.Battery interfaces.RimeAddress interfaces.Mote2MoteRelations interfaces.MoteAttributes " + " ".join("contikimote.interfaces.Contiki" + c for c in "Vib MoteID RS232 Beeper IPAddress Radio Button PIR Clock LED CFS EEPROM".split())


def csc(nombre, semilla, P, texto):
    I = "".join(f"      <moteinterface>org.contikios.cooja.{c}</moteinterface>\n" for c in COMUNES.split())
    tipo = lambda i, f: f"    <motetype>\n      org.contikios.cooja.contikimote.ContikiMoteType\n      <identifier>mtype{i}</identifier>\n      <description>{f}</description>\n      <source>[CONFIG_DIR]/app/{f}.c</source>\n      <commands>make -j$(CPUS) {f}.cooja TARGET=cooja</commands>\n{I}    </motetype>\n"
    nodo = lambda i, p: f"    <mote>\n      <interface_config>\n        org.contikios.cooja.interfaces.Position\n        <x>{p[0]}</x>\n        <y>{p[1]}</y>\n        <z>0.0</z>\n      </interface_config>\n      <interface_config>\n        org.contikios.cooja.contikimote.interfaces.ContikiMoteID\n        <id>{i}</id>\n      </interface_config>\n      <motetype_identifier>mtype{1 if i == 1 else 2}</motetype_identifier>\n    </mote>\n"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<simconf>
  <simulation>
    <title>{nombre}</title>
    <randomseed>{semilla}</randomseed>
    <motedelay_us>1000000</motedelay_us>
    <radiomedium>
      org.contikios.cooja.radiomediums.UDGM
      <transmitting_range>{ALCANCE}.0</transmitting_range>
      <interference_range>100.0</interference_range>
      <success_ratio_tx>1.0</success_ratio_tx>
      <success_ratio_rx>1.0</success_ratio_rx>
    </radiomedium>
    <events>
      <logoutput>40000</logoutput>
      <datatrace>true</datatrace>
    </events>
{tipo(1, "udp-server")}{tipo(2, "udp-client")}{"".join(nodo(i, p) for i, p in enumerate(P, 1))}  </simulation>
  <plugin>
    org.contikios.cooja.plugins.ScriptRunner
    <plugin_config>
      <script>
{escape(texto)}</script>
      <active>true</active>
    </plugin_config>
    <width>600</width>
    <z>0</z>
    <height>700</height>
    <location_x>0</location_x>
    <location_y>0</location_y>
  </plugin>
</simconf>
"""


def escribe(crudo, plan, r, esc, x, t):
    n = f"{esc}_{r:02d}"; q = plan["redes"][str(r)]; (crudo / f"{n}.csc").write_text(csc(n, q["semilla"], q["pos"], guion(acciones(esc, x, t, plan["intervalo"]), plan["intervalo"])), encoding="utf-8", newline="\n")
    plan["sims"][n] = dict(red=r, esc=esc, ataque=esc in CONOCIDOS + DESCONOCIDOS + NUEVOS + TERCERA, inicio=t, nodo=x)


def limpia(f, intervalo):

    import numpy as np
    z = np.load(f); m = (z["kind"] == 0) & (z["dst"] != 9999) & (z["t"] >= 100) & (z["t"] < 500); d = z["dst"][m]; c = np.bincount(np.where(d == 17, 1, np.where(d == 1, 17, d)), minlength=18); hijo = 400_000 / intervalo
    return c[1] / ((N - 1) * hijo), [i for i in range(2, N + 1) if c[i] >= hijo / 2]


def elige(r, esc, x, t, f, intervalo):

    if esc not in ("Blackhole", "Selective_Forward", "OnOff_Blackhole", "Sinkhole_Blackhole"):
        return x
    import numpy as np
    z = np.load(f); a = t - T0; m = (z["kind"] == 0) & (z["dst"] != 9999) & (z["t"] >= a - 60) & (z["t"] < a); d = z["dst"][m]; c = np.bincount(np.where(d == 17, 1, np.where(d == 1, 17, d)), minlength=18); S = [i for i in range(2, N + 1) if c[i] >= 30_000 / intervalo]
    return x if x in S else random.Random(f"relevo-{r}-{esc}").choice(S)


def relevo(crudo, trazas):

    fp = crudo / "plan.json"; plan = json.loads(fp.read_text(encoding="utf-8")); L = []
    for n, q in list(plan["sims"].items()):
        x = elige(q["red"], q["esc"], q["nodo"], q["inicio"], trazas / f"Limpia_{q['red']:02d}.npz", plan["intervalo"])
        if x != q["nodo"]:
            print(n, "nodo", q["nodo"], "->", x); escribe(crudo, plan, q["red"], q["esc"], x, q["inicio"]); L.append(n)
    fp.write_text(json.dumps(plan, indent=1), encoding="utf-8"); (crudo / "relevo.txt").write_text(" ".join(L))


def main():
    a = argparse.ArgumentParser(); a.add_argument("que", choices=["limpias", "resto", "relevo", "probar"]); a.add_argument("crudo", nargs="?"); a.add_argument("trazas", nargs="?"); a.add_argument("--redes", type=int); a.add_argument("--desde", type=int, default=1); a.add_argument("--intervalo", type=int, default=1000); a.add_argument("--nuevos", action="store_true", help="añade los cuatro ataques de la segunda ronda"); a.add_argument("--tercera", action="store_true", help="añade los cuatro de la tercera"); a = a.parse_args()
    if a.que == "probar":
        return probar()
    if a.que == "relevo":
        return relevo(Path(a.crudo), Path(a.trazas))
    crudo = Path(a.crudo); crudo.mkdir(parents=True, exist_ok=True); fp = crudo / "plan.json"
    if a.que == "limpias":
        assert not fp.exists(), f"ya existe {fp}"; R = range(a.desde, a.desde + (a.redes or 20)); plan = dict(t0=T0, dur=DUR, intervalo=a.intervalo, redes={str(r): dict(semilla=1000 + r, pos=topologia(r)) for r in R}, sims={})
        for r in R:
            escribe(crudo, plan, r, "Limpia", 0, 0)
    else:
        plan = json.loads(fp.read_text(encoding="utf-8")); assert len(plan["sims"]) == len(plan["redes"]), "los ataques ya están escritos"; L = {int(r): limpia(Path(a.trazas) / f"Limpia_{int(r):02d}.npz", plan["intervalo"]) for r in plan["redes"]}; usa = [r for r in sorted(L) if L[r][0] >= .9][: a.redes or 15]
        print("entrega por red:", {r: round(float(v[0]), 3) for r, v in L.items()}, "| se usan", usa); assert len(usa) == (a.redes or 15), "faltan redes: simular más limpias"
        plan["entrega"] = {r: float(v[0]) for r, v in L.items()}; plan["redes"] = {str(r): plan["redes"][str(r)] for r in usa}; plan["sims"] = {n: q for n, q in plan["sims"].items() if q["red"] in usa}
        for r in usa:
            P, pasan, q = plan["redes"][str(r)]["pos"], L[r][1], random.Random(f"eventos-{r}"); no_corta = [i for i in range(2, N + 1) if len(saltos(P, i)) == N - 1]; assert pasan and no_corta, r
            for esc in (*CONOCIDOS, *DESCONOCIDOS, *CAMBIOS, *(NUEVOS if a.nuevos else ()), *(TERCERA if a.tercera else ())):
                x = q.choice(pasan if esc in CONOCIDOS + DESCONOCIDOS + NUEVOS + TERCERA else no_corta if esc == "Nuevo" else range(2, N + 1)); t = T0 + round(q.uniform(500, 700), 1); escribe(crudo, plan, r, esc, {"Radio": 0, "Reparacion": 1}.get(esc, elige(r, esc, x, t, Path(a.trazas) / f"Limpia_{r:02d}.npz", plan["intervalo"])), t)
    fp.write_text(json.dumps(plan, indent=1), encoding="utf-8"); print(len(plan["sims"]), "simulaciones en", fp)


def probar():
    import xml.etree.ElementTree as ET
    H = []
    for r in range(1, 41):
        P = topologia(r); d = saltos(P); assert P == topologia(r) and len(d) == N and len(set(P)) == N and max(sum(cerca(a, b) for b in P if b != a) for a in P) <= VECINOS; H.append((max(d.values()), sum(d.values()) / (N - 1), len([i for i in range(2, N + 1) if len(saltos(P, i)) == N - 1])))
    print("40 redes: saltos máximos", sorted({h[0] for h in H}), "| media de saltos", f"{min(h[1] for h in H):.1f} a {max(h[1] for h in H):.1f}", "| nodos que se pueden quitar sin cortar la red", min(h[2] for h in H), "a", max(h[2] for h in H))
    for esc in ("Limpia", *CONOCIDOS, *DESCONOCIDOS, *NUEVOS, *TERCERA, *CAMBIOS):
        A = acciones(esc, 5, 1500.5, 1000); assert all(0 < s < T0 + DUR for s, _ in A); x = ET.fromstring(csc(esc, 1, topologia(1), guion(A, 1000)).encode()); assert len(x.findall(".//mote")) == N and "TIMEOUT(2460000);" in x.find(".//script").text and len({m.findtext(".//id") for m in x.findall(".//mote")}) == N
    print("22 guiones: XML válido")


if __name__ == "__main__":
    main()
