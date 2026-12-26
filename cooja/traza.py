import json
import struct
import sys
from pathlib import Path

import numpy as np

TODOS = 9999


def marco(b):

    f = b[0] | b[1] << 8
    if f & 7 != 1:
        return None
    assert f >> 12 & 3 < 2, "trama de 2015: no se esperaba"; dm, sm, p, L = f >> 10 & 3, f >> 14 & 3, 3, []
    for modo, pan in ((dm, dm > 0), (sm, sm > 0 and not f >> 6 & 1)):
        p += 2 * pan; n = {0: 0, 2: 2, 3: 8}[modo]; v = b[p:p + n]; p += n; L.append(TODOS if n == 2 and v == b"\xff\xff" else int.from_bytes(v[:2], "little") if n else -1)
    return L[1], L[0], b[2], b[p:]


def clase(b):

    if b[0] >> 3 == 0b11100:
        return None
    b = b[4:] if b[0] >> 3 == 0b11000 else b
    if b[0] == 0x41:
        nh, p = b[7], 41
    else:
        assert b[0] >> 5 == 3, f"no es IPHC: {b[0]:#x}"; tf, comp, hl, cid, sac, sam, m, dac, dam = b[0] >> 3 & 3, b[0] >> 2 & 1, b[0] & 3, b[1] >> 7, b[1] >> 6 & 1, b[1] >> 4 & 3, b[1] >> 3 & 1, b[1] >> 2 & 1, b[1] & 3
        p = 2 + cid + (4, 3, 1, 0)[tf]; nh = None if comp else b[p]; p += 0 if comp else 1; p += hl == 0
        p += (0 if sac else 16, 8, 2, 0)[sam] + ((6 if dac else 16, 6, 4, 1)[dam] if m else (0 if dac else 16, 8, 2, 0)[dam])
        while nh is None:
            if b[p] >> 3 == 0b11110:
                return 0
            assert b[p] >> 4 == 0b1110, f"encabezado desconocido: {b[p]:#x}"; mas = b[p] & 1; p += 1
            if not mas:
                nh = b[p]; p += 1
            p += 1 + b[p]
    while nh in (0, 43, 60):
        nh, p = b[p], p + 8 * (b[p + 1] + 1)
    return 0 if nh == 17 else {0: 2, 1: 3, 2: 1, 3: 1}.get(b[p + 1]) if nh == 58 and b[p] == 155 else None


def crc(b):

    c = 0
    for x in b:
        c ^= x
        for _ in range(8):
            c = c >> 1 ^ 0x8408 * (c & 1)
    return c


def leer(f):

    b = Path(f).read_bytes(); o = {b"\xa1\xb2\xc3\xd4": ">", b"\xd4\xc3\xb2\xa1": "<"}[b[:4]]; assert struct.unpack(o + "I", b[20:24])[0] in (195, 230); p, L = 24, []
    while p + 16 <= len(b):
        s, u, n, _ = struct.unpack(o + "4I", b[p:p + 16]); L.append((s + u / 1e6, b[p + 16:p + 16 + n])); p += 16 + n
    bien = [crc(x[:-2]) == int.from_bytes(x[-2:], "little") for _, x in L[:200] if len(x) > 9]; fcs = 2 if bien and all(bien) else 0; assert fcs or sum(bien) <= len(bien) / 10, "unas tramas traen FCS y otras no"
    return [(t, x[:len(x) - fcs]) for t, x in L], fcs


def traza(f):
    R, visto, otros = [], {}, 0
    for t, b in leer(f)[0]:
        q = marco(b) if len(b) > 9 else None
        if q is None:
            continue
        s, d, n, c = q; k = clase(c)
        if k is None:
            otros += 1; continue
        if t - visto.get((s, d, n, k), -9) < 2:
            visto[s, d, n, k] = t; continue
        visto[s, d, n, k] = t; R.append((t, s, TODOS if k > 1 else d, k))
    R.sort(key=lambda r: r[0]); return np.array(R, float).reshape(-1, 4), otros


def convertir(crudo, salida, *solo):
    P = json.loads((Path(crudo) / "plan.json").read_text(encoding="utf-8")); Path(salida).mkdir(parents=True, exist_ok=True); sw = lambda v: np.where(v == 17, 1, np.where(v == 1, 17, v))
    for n, q in P["sims"].items():
        if solo and n not in solo:
            continue
        f = Path(crudo) / n / "radio-log.pcap"
        if not f.exists():
            print("falta", n); continue
        R, otros = traza(f); R = R[R[:, 0] >= P["t0"]]; t, s, d, k = R.T; assert set(np.r_[s, d]) <= set([*range(1, 18), TODOS]), n
        np.savez_compressed(Path(salida) / f"{n}.npz", t=t - P["t0"], src=sw(s.astype(int)), dst=sw(d.astype(int)), kind=k.astype(int), start=np.float64(q["inicio"] - P["t0"] if q["inicio"] else np.nan), bad=np.int64(sw(q["nodo"]) if q["ataque"] else 0))
        print(f"{n:28s} {len(t):6d} transmisiones, {otros} de otro tipo | datos/DAO/DIS/DIO {np.bincount(k.astype(int), minlength=4).tolist()}")


def probar():
    dir8 = lambda i: struct.pack("<4H", i, i, i, i); uni = lambda s, d, n, c: b"\x61\xdc" + bytes([n]) + b"\xcd\xab" + dir8(d) + dir8(s) + c; todos = lambda s, n, c: b"\x41\xd8" + bytes([n]) + b"\xcd\xab\xff\xff" + dir8(s) + c
    dis, dio = b"\x7b\x3b\x3a\x1a\x9b\x00" + bytes(4), b"\x7b\x3b\x3a\x1a\x9b\x01" + bytes(60); hbh = b"\x06\x63\x04\x00\x00\x01\x00"
    dao = b"\x7e\xf7\x00\xe0\x3a" + hbh + b"\x9b\x02" + bytes(20); udp = b"\x7e\xf7\x00\xe1" + hbh + b"\xf0\x22\x3d\x16\x2e\x00\x00" + bytes(4); largo = b"\x41\x60\x00\x00\x00\x00\x10\x11\x40" + bytes(32) + bytes(16)
    ack = b"\x7e\xf7\x00\xe2\x3a" + b"\x06" + bytes(6) + b"\x9b\x03" + bytes(4); na = b"\x7b\x33\x3a\x88\x00" + bytes(20)
    for nombre, c, k in (("DIS", dis, 2), ("DIO", dio, 3), ("DAO con opción RPL", dao, 1), ("confirmación de DAO con ruta", ack, 1), ("UDP con opción RPL", udp, 0), ("UDP sin comprimir", largo, 0), ("primer fragmento", b"\xc0\x80\x00\x01" + udp, 0), ("otro fragmento", b"\xe0\x80\x00\x01\x05" + bytes(9), None), ("vecinos", na, None)):
        assert clase(c) == k, (nombre, clase(c), k)
    assert marco(uni(5, 3, 7, udp)) == (5, 3, 7, udp) and marco(todos(16, 9, dio)) == (16, TODOS, 9, dio) and marco(b"\x02\x00\x07") is None and marco(uni(17, 1, 0, dao))[:2] == (17, 1)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        F = [(1.0, uni(5, 3, 7, udp)), (1.004, b"\x02\x00\x07"), (1.01, uni(5, 3, 7, udp)), (1.02, uni(3, 1, 9, udp)), (5.0, uni(5, 3, 7, udp)), (6.0, todos(2, 1, dio)), (6.5, uni(2, 1, 2, dio)), (7.0, uni(4, 1, 3, na))]; f = Path(d) / "x.pcap"
        F[3], F[2] = F[2], F[3]; cab = struct.pack(">IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 4096, 195); sale = lambda G: f.write_bytes(cab + b"".join(struct.pack(">4I", int(t), round(t % 1 * 1e6), len(b), len(b)) + b for t, b in G))
        sale([(t, b + struct.pack("<H", crc(b))) for t, b in F]); con, n2 = leer(f); sale(F); sin, n0 = leer(f); assert con == sin and (n2, n0) == (2, 0) and [b for _, b in sin] == [b for _, b in F]; R, o = traza(f)
    assert crc(b"123456789") == 0x2189 and o == 1 and R[:, 1:].astype(int).tolist() == [[5, 3, 0], [3, 1, 0], [5, 3, 0], [2, TODOS, 3], [2, TODOS, 3]] and np.allclose(R[:, 0], [1, 1.02, 5, 6, 6.5]), (o, R); print("tramas de ejemplo: bien")


if __name__ == "__main__":
    probar() if sys.argv[1] == "probar" else convertir(*sys.argv[2:])
