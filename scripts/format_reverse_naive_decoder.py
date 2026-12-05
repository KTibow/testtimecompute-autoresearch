"""Minimal naive baseline for format_reverse: newest firmware (fw4) only, most common record kind (ENV) only.

Header-stored calibration is used (it is the obvious thing for fw4); frames are walked by length with no CRC check.
"""
import struct


def decode(blob):
    if blob[2] != 4:
        return {"serial": None, "fw": None, "start": None, "records": []}
    serial, start, tz, model, c0, c1, c2 = struct.unpack("<IQhHfff", blob[4:32])
    pos, recs = blob[3], []
    while pos + 8 <= len(blob) and blob[pos:pos + 2] == b"\xc3\x3c":
        hw, off = struct.unpack("<HI", blob[pos + 2:pos + 8])
        tid, ln = hw >> 11, hw & 0x7FF
        p = blob[pos + 8:pos + 8 + ln]
        if tid == 0x11 and len(p) == 7:
            t, rh = struct.unpack("<HH", p[:4])
            recs.append({"kind": "ENV", "t": start + off, "temp_C": c0 + c1 * t + c2 * t * t,
                         "rh_pct": -6 + 125 * rh / 65536, "press_hPa": int.from_bytes(p[4:7], "little") / 100})
        pos += 8 + ln + 4
    return {"serial": serial, "fw": 4, "start": start, "records": recs}
