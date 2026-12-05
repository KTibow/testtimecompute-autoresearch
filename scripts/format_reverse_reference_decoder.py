"""Exact decoder for the format_reverse task (the encoder author's decoder; used only by tests as the 100% reference).

Never shipped to the agent workspace except inside tests. Standalone: stdlib only.
"""
import struct

EPOCH2000_MS = 946_684_800_000
FACTORY = (-46.85, 175.72 / 65536.0, -3.1e-10)
KINDS = ("ENV", "PWR", "EVT", "VIB", "GPS", "ALM", "NOTE", "FLOW", "CFG")
IDS = {1: {i + 1: k for i, k in enumerate(KINDS[:7])}, 3: {0x11 + i: k for i, k in enumerate(KINDS)}}
IDS[2], IDS[4] = IDS[1], IDS[3]
SYNC = {1: b"\xa5\x5a", 2: b"\xa5\x5a", 3: b"\xc3\x3c", 4: b"\xc3\x3c"}


def _t16():
    t = []
    for i in range(256):
        c = i << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) if c & 0x8000 else (c << 1)
        t.append(c & 0xFFFF)
    return t


def _t32():
    t = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
        t.append(c)
    return t


T16, T32 = _t16(), _t32()


def crc16(d):
    c = 0xFFFF
    for b in d:
        c = ((c << 8) & 0xFFFF) ^ T16[((c >> 8) ^ b) & 0xFF]
    return c


def crc32c(d):
    c = 0xFFFFFFFF
    for b in d:
        c = (c >> 8) ^ T32[(c ^ b) & 0xFF]
    return c ^ 0xFFFFFFFF


def uleb(b, i):
    v = s = 0
    while True:
        x = b[i]
        i += 1
        v |= (x & 0x7F) << s
        s += 7
        if not x & 0x80:
            return v, i


def unzz(v):
    return (v >> 1) if not v & 1 else -((v + 1) >> 1)


def sx(v, bits):
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def header(blob):
    fw = blob[2]
    if fw == 1:
        serial, s = struct.unpack(">II", blob[4:12])
        return fw, 12, {"serial": serial, "start": EPOCH2000_MS + s * 1000}
    if fw == 2:
        serial, s, tz = struct.unpack("<IIh", blob[4:14])
        return fw, blob[3], {"serial": serial, "start": EPOCH2000_MS + (s - tz * 60) * 1000}
    if fw == 3:
        serial, s, tz, model, c0, c1, c2, k = struct.unpack("<IIhHfffH", blob[4:30])
        return fw, blob[3], {"serial": serial, "start": EPOCH2000_MS + s * 1000, "cal": (c0, c1, c2), "k": k}
    serial, st, tz, model, c0, c1, c2, k = struct.unpack("<IQhHfffH", blob[4:34])
    return fw, blob[3], {"serial": serial, "start": st, "cal": (c0, c1, c2), "k": k}


def frame(blob, i, fw):
    """-> (end, type id, time offset ms, payload) or None."""
    n = len(blob)
    if fw == 1:
        if i + 8 > n:
            return None
        tid, ln = blob[i + 2], blob[i + 3]
        end = i + 8 + ln + 2
        if end > n or struct.unpack(">H", blob[end - 2:end])[0] != crc16(blob[i + 2:end - 2]):
            return None
        return end, tid, struct.unpack(">I", blob[i + 4:i + 8])[0] * 10, blob[i + 8:end - 2]
    if fw == 2:
        if i + 9 > n:
            return None
        tid = blob[i + 2]
        ln, off = struct.unpack("<HI", blob[i + 3:i + 9])
        end = i + 9 + ln + 2
        if end > n or struct.unpack("<H", blob[end - 2:end])[0] != crc16(blob[i + 2:end - 2]):
            return None
        return end, tid, off, blob[i + 9:end - 2]
    if fw == 3:
        if i + 9 > n:
            return None
        ln, tid, off = struct.unpack("<HBI", blob[i + 2:i + 9])
        p0 = i + 9
    else:
        if i + 8 > n:
            return None
        hw, off = struct.unpack("<HI", blob[i + 2:i + 8])
        tid, ln = hw >> 11, hw & 0x7FF
        p0 = i + 8
    end = p0 + ln + 4
    if end > n or struct.unpack("<I", blob[end - 4:end])[0] != crc32c(blob[i + 2:end - 4]):
        return None
    return end, tid, off, blob[p0:end - 4]


def payload(kind, fw, p, h):
    e = ">" if fw == 1 else "<"
    if kind == "ENV":
        if fw <= 2:
            t, rh, pr = struct.unpack(e + "HHH", p)
            press = pr / 10.0
            c0, c1, c2 = FACTORY
        else:
            t, rh = struct.unpack("<HH", p[:4])
            press = int.from_bytes(p[4:7], "little") / 100.0
            c0, c1, c2 = h["cal"]
        return {"temp_C": c0 + c1 * t + c2 * t * t, "rh_pct": -6.0 + 125.0 * rh / 65536.0, "press_hPa": press}
    if kind == "PWR":
        if fw <= 3:
            mv, il, chg = struct.unpack(e + "HhB", p)
        else:
            w, il = struct.unpack("<Hh", p)
            mv, chg = w & 0x3FFF, w >> 14
        return {"vbat_V": mv / 1000.0, "iload_mA": il / 2.0, "chg": chg}
    if kind == "EVT":
        if fw <= 3:
            code, arg = struct.unpack(e + "BH", p)
        else:
            code, (arg, _) = p[0], uleb(p, 1)
        return {"code": code, "arg": arg}
    if kind == "VIB":
        if fw <= 2:
            rate = struct.unpack(e + "H", p[:2])[0]
            s = list(struct.unpack(e + "%dh" % ((len(p) - 2) // 2), p[2:]))
        elif fw == 3:
            rate, n, x = struct.unpack("<HHh", p[:6])
            s, i = [x], 6
            for _ in range(n - 1):
                d, i = uleb(p, i)
                x += unzz(d)
                s.append(x)
        else:
            rate, n, k, x = struct.unpack("<HBBh", p[:6])
            bits = "".join(format(b, "08b") for b in p[6:])
            s, i = [x], 0
            for _ in range(n - 1):
                q = 0
                while bits[i] == "1":
                    q += 1
                    i += 1
                i += 1
                r = int(bits[i:i + k], 2) if k else 0
                i += k
                x += unzz((q << k) | r)
                s.append(x)
        return {"rate_Hz": rate, "samples_g": [v / 2048.0 for v in s]}
    if kind == "GPS":
        if fw <= 3:
            lat, lon, alt, sats, fix = struct.unpack("<iihBB", p)
            return {"lat_deg": lat / 1e7, "lon_deg": lon / 1e7, "alt_m": alt / 10.0, "sats": sats, "fix": fix}
        v = int.from_bytes(p, "big")
        return {"lat_deg": sx(v >> 52, 28) / 1e6, "lon_deg": sx((v >> 23) & ((1 << 29) - 1), 29) / 1e6,
                "alt_m": float(sx((v >> 8) & 0x7FFF, 15)), "sats": (v >> 3) & 31, "fix": v & 7}
    if kind == "ALM":
        if fw <= 3:
            ch, lvl, thr = struct.unpack(e + "BBh", p)
        else:
            b, thr = struct.unpack("<Bh", p)
            ch, lvl = b >> 4, b & 15
        return {"channel": ch, "level": lvl, "threshold": thr / 10.0}
    if kind == "NOTE":
        return {"text": (p if fw == 4 else p[1:1 + p[0]]).decode("ascii")}
    if kind == "FLOW":
        return {"volume_L": struct.unpack("<I", p)[0] / h["k"]}
    if kind == "CFG":
        if fw == 3:
            key, val = struct.unpack("<Bi", p)
        else:
            key, (z, _) = p[0], uleb(p, 1)
            val = unzz(z)
        return {"key": key, "value": val}
    raise ValueError(kind)


def decode(blob):
    fw, hlen, h = header(blob)
    out = {"serial": h["serial"], "fw": fw, "start": h["start"], "records": []}
    sync, pos = SYNC[fw], hlen
    while True:
        i = blob.find(sync, pos)
        if i < 0:
            break
        f = frame(blob, i, fw)
        if f is None or f[1] not in IDS[fw]:
            pos = i + 1
            continue
        end, tid, off, p = f
        kind = IDS[fw][tid]
        out["records"].append({"kind": kind, "t": h["start"] + off, **payload(kind, fw, p, h)})
        pos = end
    return out
