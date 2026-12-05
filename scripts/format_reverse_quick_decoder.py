"""'Quick agent' baseline for format_reverse (what a fast agent gets in ~20-30 minutes; used by tests for headroom).

Decodes the four header layouts, walks frames by their length field (no checksum verification; on a missing sync it
scans forward for the next sync), and decodes the common, easy record kinds seen in the exports (ENV with a linear
temperature fit for every firmware, PWR, EVT, NOTE). No VIB/GPS/ALM/FLOW/CFG, no CRC, no header calibration.
"""
import struct

E2000 = 946_684_800_000
LIN = (-47.33, 0.0027172)  # least-squares linear fit of temp_C on the raw u16 (what a quick look at exports gives)


def decode(blob):
    fw = blob[2]
    if fw == 1:
        serial, s = struct.unpack(">II", blob[4:12]); start, pos = E2000 + s * 1000, 12
    elif fw == 2:
        serial, s, tz = struct.unpack("<IIh", blob[4:14]); start, pos = E2000 + (s - tz * 60) * 1000, blob[3]
    elif fw == 3:
        serial, s = struct.unpack("<II", blob[4:12]); start, pos = E2000 + s * 1000, blob[3]
    else:
        serial, start = struct.unpack("<IQ", blob[4:16]); pos = blob[3]
    sync = b"\xa5\x5a" if fw <= 2 else b"\xc3\x3c"
    ids = {1: "ENV", 2: "PWR", 3: "EVT", 7: "NOTE"} if fw <= 2 else {0x11: "ENV", 0x12: "PWR", 0x13: "EVT", 0x17: "NOTE"}
    recs = []
    n = len(blob)
    while pos + 10 <= n:
        if blob[pos:pos + 2] != sync:
            j = blob.find(sync, pos + 1)
            if j < 0:
                break
            pos = j
            continue
        try:
            if fw == 1:
                tid, ln = blob[pos + 2], blob[pos + 3]; off = struct.unpack(">I", blob[pos + 4:pos + 8])[0] * 10
                p = blob[pos + 8:pos + 8 + ln]; nxt = pos + 8 + ln + 2
            elif fw == 2:
                tid = blob[pos + 2]; ln, off = struct.unpack("<HI", blob[pos + 3:pos + 9])
                p = blob[pos + 9:pos + 9 + ln]; nxt = pos + 9 + ln + 2
            elif fw == 3:
                ln, tid, off = struct.unpack("<HBI", blob[pos + 2:pos + 9]); p = blob[pos + 9:pos + 9 + ln]
                nxt = pos + 9 + ln + 4
            else:
                hw, off = struct.unpack("<HI", blob[pos + 2:pos + 8]); tid, ln = hw >> 11, hw & 0x7FF
                p = blob[pos + 8:pos + 8 + ln]; nxt = pos + 8 + ln + 4
            k = ids.get(tid)
            e = ">" if fw == 1 else "<"
            r = None
            if k == "ENV":
                t, rh = struct.unpack(e + "HH", p[:4])
                pr = struct.unpack(e + "H", p[4:6])[0] / 10 if fw <= 2 else int.from_bytes(p[4:7], "little") / 100
                r = {"temp_C": LIN[0] + LIN[1] * t, "rh_pct": -6 + 125 * rh / 65536, "press_hPa": pr}
            elif k == "PWR":
                if fw <= 3:
                    mv, il, chg = struct.unpack(e + "HhB", p)
                else:
                    mv, il = struct.unpack("<Hh", p); chg = 0
                r = {"vbat_V": mv / 1000, "iload_mA": il / 2, "chg": chg}
            elif k == "EVT":
                r = {"code": p[0], "arg": int.from_bytes(p[1:], "big" if fw == 1 else "little")}
            elif k == "NOTE":
                r = {"text": (p if fw == 4 else p[1:]).decode("latin-1")}
            if r is not None:
                recs.append({"kind": k, "t": start + off, **r})
            pos = nxt
        except Exception:
            pos += 1
    return {"serial": serial, "fw": fw, "start": start, "records": recs}
