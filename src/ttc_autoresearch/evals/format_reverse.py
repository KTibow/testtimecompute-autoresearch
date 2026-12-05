"""Task: reverse-engineer an undocumented binary telemetry format from data alone and write an exact decoder.

Why this task (2026-12-05, Neon design #2): every "implement X from a spec, graded on held-out tests" task saturated
fast; that is the shape of RL training environments. Here there is no spec, no code and no test oracle: the agent gets
120 raw `.rec` dumps from four firmware generations of a fictional, discontinued field telemetry recorder (Kestrel
KR-series), partial CSV exports from the dead vendor app (some record kinds of some files) and a one-paragraph
brochure. It must do empirical forensics -- header/endianness diffing across generations, framing and sync words,
CRC parameter search, bit-packed and delta/zigzag/varint/Rice-coded payloads, calibration polynomials fitted from the
exports or found as float32s in headers, a timezone quirk, and resynchronisation around damaged flash regions -- and
write `recdecode.decode(blob) -> dict` producing a canonical JSON whose schema (field names = export column names) is
stated in the README, so correct decoding is unambiguous.

Grading: the secret encoder (this module) generates fresh hidden dumps (seeded; inputs only are sent to the jail,
read-only workspace, per-file timeout, crash-resume). The host compares per component: header per firmware,
per (record kind x firmware) field accuracy (30 combos), integrity (no output from damaged frames) and resync
(recovery of the first intact record after each damaged region) per firmware; weighted to 0-100.
Public score: accuracy on the visible exported rows (legitimately public information), computed identically by the
workspace `eval_public.py` and the host.

Identifiability (tests/test_format_reverse.py checks these on the generated corpus): every (kind, firmware) layout
appears in exports with many rows across several files; the fw1/fw2 factory temperature polynomial is pinned down by
a least-squares fit of the exports to far below the grading tolerance over the whole raw range used by hidden files;
fw3/4 calibration floats, flow K-factors and the fw2 timezone field vary across exported files; varint/zigzag/bit-packed
fields exercise multi-byte/negative values in exports; every corruption type occurs in the visible corpus of every
firmware; every generated dump (visible and hidden) is verified so that "a frame is valid iff its CRC matches" yields
exactly the intact frames, both with a sequential resync scan and with an exhaustive every-offset scan.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import random
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

SEED_VISIBLE = 20261205
SEED_HIDDEN = 91_731_4407  # hidden corpus seed (host only)
N_VISIBLE_PER_FW = 30
N_HIDDEN_PER_FW = 16
DECODE_TIMEOUT_S = 5.0
CHUNK = 16
WORKERS = 2

EPOCH2000_MS = 946_684_800_000
FACTORY = (-46.85, 175.72 / 65536.0, -3.1e-10)  # fw1/fw2 factory temperature polynomial (secret)
KINDS = ("ENV", "PWR", "EVT", "VIB", "GPS", "ALM", "NOTE", "FLOW", "CFG")
AVAIL = {
    1: ("ENV", "PWR", "EVT", "VIB", "NOTE"),
    2: ("ENV", "PWR", "EVT", "VIB", "GPS", "ALM", "NOTE"),
    3: KINDS,
    4: KINDS,
}
RARE = ("ALM", "NOTE", "CFG")
COMMON_MIX = {"ENV": 34, "PWR": 18, "EVT": 15, "VIB": 9, "GPS": 14, "FLOW": 10}
TYPE_ID = {
    1: {k: i + 1 for i, k in enumerate(KINDS[:7])},
    2: {k: i + 1 for i, k in enumerate(KINDS[:7])},
    3: {k: 0x11 + i for i, k in enumerate(KINDS)},
    4: {k: 0x11 + i for i, k in enumerate(KINDS)},
}
SYNC = {1: b"\xa5\x5a", 2: b"\xa5\x5a", 3: b"\xc3\x3c", 4: b"\xc3\x3c"}
FW_STR = {1: ("1.02", "1.04"), 2: ("2.11", "2.21", "2.30"), 3: ("3.00", "3.10"), 4: ("4.02", "4.05")}
NOTE_WORDS = ("sensor", "swapped", "calib", "check", "OK", "battery", "replaced", "site", "visit", "pump", "restart",
              "flange", "leak", "fixed", "cable", "moved", "north", "mast", "gps", "antenna", "reset", "by", "tech",
              "JK", "MR", "door", "open", "ice", "on", "housing", "firmware", "update", "pending", "valve", "B3",
              "zero", "drift", "noted", "logger", "relocated", "to", "bay", "7", "storm", "damage", "inspected")

# Shared canonical-schema + public-comparison code (exec'ed on the host and embedded verbatim in the workspace).
PUBCMP_PY = r'''
import csv, io, math

# kind -> [(field, type, export decimals, abs tolerance, weight)]; type: i=int, f=float, s=str, lf=list of float
FIELDS = {
    "ENV": [("temp_C", "f", 4, 0.002, 1), ("rh_pct", "f", 4, None, 1), ("press_hPa", "f", 2, None, 1)],
    "PWR": [("vbat_V", "f", 3, None, 1), ("iload_mA", "f", 1, None, 1), ("chg", "i", 0, None, 1)],
    "EVT": [("code", "i", 0, None, 1), ("arg", "i", 0, None, 1)],
    "VIB": [("rate_Hz", "i", 0, None, 1), ("samples_g", "lf", 6, None, 4)],
    "GPS": [("lat_deg", "f", 7, None, 1), ("lon_deg", "f", 7, None, 1), ("alt_m", "f", 1, None, 1),
            ("sats", "i", 0, None, 1), ("fix", "i", 0, None, 1)],
    "ALM": [("channel", "i", 0, None, 1), ("level", "i", 0, None, 1), ("threshold", "f", 1, None, 1)],
    "NOTE": [("text", "s", 0, None, 1)],
    "FLOW": [("volume_L", "f", 4, None, 1)],
    "CFG": [("key", "i", 0, None, 1), ("value", "i", 0, None, 1)],
}


def tol_of(spec):
    """Grading tolerance against the exact value (0.6 export LSB unless stated)."""
    name, typ, dp, tol, w = spec
    return tol if tol is not None else 0.6 * 10.0 ** (-dp)


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def field_ok(spec, got, exp, slack=0.0):
    """slack: extra tolerance (the public check compares against values rounded to the export precision)."""
    name, typ, dp, tol, w = spec
    t = tol_of(spec) + slack + 1e-9
    if typ == "i":
        return is_num(got) and got == exp
    if typ == "s":
        return isinstance(got, str) and got == exp
    if typ == "f":
        return is_num(got) and abs(got - exp) <= t
    if typ == "lf":
        return (isinstance(got, list) and len(got) == len(exp)
                and all(is_num(g) and abs(g - e) <= t for g, e in zip(got, exp)))
    return False


def record_score(kind, got, exp, slack_fn=None):
    """Weighted fraction of a record's fields that match (got: decoded dict or None, exp: field -> value)."""
    specs = FIELDS[kind]
    tot = sum(s[4] for s in specs)
    if not isinstance(got, dict):
        return 0.0
    ok = 0.0
    for s in specs:
        if field_ok(s, got.get(s[0]), exp[s[0]], slack_fn(s) if slack_fn else 0.0):
            ok += s[4]
    return ok / tot


def as_int(x):
    if is_num(x) and float(x) == int(x):
        return int(x)
    return None


def index_records(out):
    """Map (kind, t - start) -> first decoded record. Returns (index, number of decoded records, decoded start)."""
    if not isinstance(out, dict):
        return {}, 0, None
    recs = out.get("records")
    if not isinstance(recs, list):
        return {}, 0, as_int(out.get("start"))
    start = as_int(out.get("start"))
    idx = {}
    for r in recs:
        if not isinstance(r, dict):
            continue
        t = as_int(r.get("t"))
        k = r.get("kind")
        if t is None or not isinstance(k, str):
            continue
        key = (k, t - (start if start is not None else 0))
        idx.setdefault(key, r)
    return idx, len(recs), start


def parse_ts(s):
    """'YYYY-MM-DD HH:MM:SS.mmm' (UTC) -> milliseconds since 1970."""
    import datetime as _dt
    d, frac = s.split(".")
    base = _dt.datetime.strptime(d, "%Y-%m-%d %H:%M:%S").replace(tzinfo=_dt.timezone.utc)
    return int(base.timestamp()) * 1000 + int(frac)


def parse_export(text):
    """Parse one vendor CSV export -> {serial, fw, start, kind, rows: [{"t": ms, field: value}]}."""
    meta, body = {}, []
    for line in text.splitlines():
        if line.startswith("#"):
            if ":" in line:
                k, v = line[1:].split(":", 1)
                meta[k.strip()] = v.strip()
        elif line.strip():
            body.append(line)
    kind = meta["Report"]
    specs = {s[0]: s for s in FIELDS[kind]}
    rd = csv.DictReader(io.StringIO("\n".join(body)))
    rows = []
    for r in rd:
        row = {"t": parse_ts(r["time_utc"])}
        for name, s in specs.items():
            v = r[name]
            if s[1] == "i":
                row[name] = int(v)
            elif s[1] == "f":
                row[name] = float(v)
            elif s[1] == "lf":
                row[name] = [float(x) for x in v.split(";")] if v else []
            else:
                row[name] = v
        rows.append(row)
    return {"serial": int(meta["Unit S/N"]), "fw": int(meta["Firmware"].split(".")[0]),
            "start": parse_ts(meta["Logging start (UTC)"]), "kind": kind, "rows": rows}


def public_cells(exports, decoded):
    """exports: {stem: [parsed export, ...]}, decoded: {stem: decoder output or None}.
    Returns (correct_weight, total_weight, per-(fw,kind) [correct, total], mismatch examples)."""
    correct = total = 0.0
    groups, bad = {}, []
    for stem in sorted(exports):
        exps = exports[stem]
        out = decoded.get(stem)
        h = exps[0]
        g = groups.setdefault("fw%d header" % h["fw"], [0.0, 0.0])
        o = out if isinstance(out, dict) else {}
        for name in ("serial", "fw", "start"):
            ok = as_int(o.get(name)) == h[name]
            correct += ok
            total += 1
            g[0] += ok
            g[1] += 1
            if not ok and len(bad) < 400:
                bad.append((stem, "header", name, h[name], o.get(name)))
        idx, _, _ = index_records(out)
        for e in sorted(exps, key=lambda e: e["kind"]):
            g = groups.setdefault("fw%d %s" % (e["fw"], e["kind"]), [0.0, 0.0])
            for row in e["rows"]:
                got = idx.get((e["kind"], row["t"] - e["start"]))
                sc = record_score(e["kind"], got, row, slack_fn=lambda s: 0.5 * 10.0 ** (-s[2]) if s[1] in ("f", "lf") else 0.0)
                correct += sc
                total += 1
                g[0] += sc
                g[1] += 1
                if sc < 1 and len(bad) < 400:
                    bad.append((stem, e["kind"], row["t"], {k: v for k, v in row.items() if k != "t"}, got))
    return correct, total, groups, bad
'''

_NS: dict[str, Any] = {}
exec(PUBCMP_PY, _NS)
FIELDS: dict[str, list] = _NS["FIELDS"]
tol_of = _NS["tol_of"]
field_ok = _NS["field_ok"]
record_score = _NS["record_score"]
index_records = _NS["index_records"]
parse_export = _NS["parse_export"]
public_cells = _NS["public_cells"]


# ---------------------------------------------------------------------------------------------------------------
# checksums and small codecs

def _crc16_table() -> list[int]:
    t = []
    for i in range(256):
        c = i << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) if c & 0x8000 else (c << 1)
        t.append(c & 0xFFFF)
    return t


def _crc32c_table() -> list[int]:
    t = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
        t.append(c)
    return t


_T16 = _crc16_table()
_T32C = _crc32c_table()


def crc16_ccitt_false(data: bytes) -> int:
    c = 0xFFFF
    for b in data:
        c = ((c << 8) & 0xFFFF) ^ _T16[((c >> 8) ^ b) & 0xFF]
    return c


def crc32c(data: bytes) -> int:
    c = 0xFFFFFFFF
    for b in data:
        c = (c >> 8) ^ _T32C[(c ^ b) & 0xFF]
    return c ^ 0xFFFFFFFF


def uleb(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def zz(v: int) -> int:
    return 2 * v if v >= 0 else -2 * v - 1


def rice_encode(vals: list[int]) -> tuple[int, bytes]:
    """Zigzag values -> (k, bytes): unary quotient as q one-bits + a zero bit, then k remainder bits, MSB-first."""
    best = None
    for k in range(16):
        bits = sum((v >> k) + 1 + k for v in vals)
        if best is None or bits < best[0]:
            best = (bits, k)
    k = best[1]
    acc, nb, out = 0, 0, bytearray()
    for v in vals:
        q = v >> k
        for bit in [1] * q + [0]:
            acc = (acc << 1) | bit
            nb += 1
            if nb == 8:
                out.append(acc)
                acc, nb = 0, 0
        for i in range(k - 1, -1, -1):
            acc = (acc << 1) | ((v >> i) & 1)
            nb += 1
            if nb == 8:
                out.append(acc)
                acc, nb = 0, 0
    if nb:
        out.append(acc << (8 - nb))
    return k, bytes(out)


def _twos(v: int, bits: int) -> int:
    assert -(1 << (bits - 1)) <= v < (1 << (bits - 1)), (v, bits)
    return v & ((1 << bits) - 1)


def fmt_ts(ms: int) -> str:
    s, m = divmod(ms, 1000)
    return datetime.fromtimestamp(s, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S") + f".{m:03d}"


# ---------------------------------------------------------------------------------------------------------------
# record generation: raw values, payload packing, canonical values

def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _loguniform_int(rng: random.Random, hi: int) -> int:
    return min(hi, int(math.exp(rng.uniform(0, math.log(hi + 1)))) - 1 + rng.randint(0, 1))


class _State:
    def __init__(self, rng: random.Random, fw: int):
        self.temp = rng.uniform(8200, 38500)
        self.rh = rng.uniform(9000, 55000)
        self.press = rng.uniform(9000, 10600)  # 0.1 hPa
        self.vbat = rng.uniform(3300, 13800)
        self.chg = rng.randint(0, 3)
        self.pulses = rng.randint(0, 5_000_000)
        self.lat = rng.uniform(-60, 70)
        self.lon = rng.uniform(-179, 179)
        # 30% of sites are low-lying (coastal flats, mines, the Dead Sea basin): negative altitudes are common
        self.alt = rng.uniform(-400, 300) if rng.random() < 0.3 else rng.uniform(0, 2800)  # m
        self.fw = fw


def gen_raw(kind: str, st: _State, rng: random.Random) -> dict[str, Any]:
    fw = st.fw
    if kind == "ENV":
        st.temp = _clamp(st.temp + rng.gauss(0, 400), 8200, 38500)
        st.rh = _clamp(st.rh + rng.gauss(0, 900), 9000, 55000)
        st.press = _clamp(st.press + rng.gauss(0, 8), 9000, 10600)
        press = int(round(st.press)) if fw <= 2 else int(round(st.press * 10 + rng.randint(0, 9)))
        return {"temp": int(st.temp), "rh": int(st.rh), "press": press}
    if kind == "PWR":
        st.vbat = _clamp(st.vbat + rng.gauss(0, 60), 3300, 13800)
        if rng.random() < 0.15:
            st.chg = rng.randint(0, 3)
        return {"mv": int(st.vbat), "il": rng.randint(-2000, 6000), "chg": st.chg}
    if kind == "EVT":
        hi = 65535 if fw <= 3 else (1 << 21) - 1
        return {"code": rng.randint(1, 48), "arg": _loguniform_int(rng, hi)}
    if kind == "VIB":
        n = rng.randint(32, 96)
        amp = math.exp(rng.uniform(math.log(15), math.log(3000)))
        cyc = rng.uniform(1, 9)
        ph = rng.uniform(0, 2 * math.pi)
        sd = amp * 0.05 + 2
        s = [int(_clamp(round(amp * math.sin(2 * math.pi * cyc * i / n + ph) + rng.gauss(0, sd)), -32768, 32767))
             for i in range(n)]
        return {"rate": rng.choice((800, 1000, 1600, 2000, 3200)), "s": s}
    if kind == "GPS":
        lat = _clamp(st.lat + rng.gauss(0, 0.002), -89.9, 89.9)
        lon = _clamp(st.lon + rng.gauss(0, 0.002), -179.99, 179.99)
        st.alt = _clamp(st.alt + rng.gauss(0, 15), -400, 3000)
        sats, fix = rng.randint(0, 24), rng.randint(0, 5)
        if fw <= 3:
            return {"lat": int(round(lat * 1e7)), "lon": int(round(lon * 1e7)), "alt": int(round(st.alt * 10)),
                    "sats": sats, "fix": fix}
        return {"lat": int(round(lat * 1e6)), "lon": int(round(lon * 1e6)), "alt": int(round(st.alt)),
                "sats": sats, "fix": fix}
    if kind == "ALM":
        return {"ch": rng.randint(0, 15), "lvl": rng.randint(0, 15), "thr": rng.randint(-12000, 25000)}
    if kind == "NOTE":
        words = [rng.choice(NOTE_WORDS) for _ in range(rng.randint(1, 9))]
        return {"text": " ".join(words)[:60]}
    if kind == "FLOW":
        st.pulses = min(st.pulses + rng.randint(0, 40000), 0xFFFFFFFF)
        return {"pulses": st.pulses}
    if kind == "CFG":
        mag = int(math.exp(rng.uniform(0, math.log(2**31 - 1))))
        return {"key": rng.randint(0, 255), "value": mag if rng.random() < 0.6 else -mag}
    raise ValueError(kind)


def pack_payload(kind: str, fw: int, r: dict[str, Any]) -> bytes:
    e = ">" if fw == 1 else "<"
    if kind == "ENV":
        if fw <= 2:
            return struct.pack(e + "HHH", r["temp"], r["rh"], r["press"])
        return struct.pack("<HH", r["temp"], r["rh"]) + r["press"].to_bytes(3, "little")
    if kind == "PWR":
        if fw <= 3:
            return struct.pack(e + "HhB", r["mv"], r["il"], r["chg"])
        return struct.pack("<Hh", (r["chg"] << 14) | r["mv"], r["il"])
    if kind == "EVT":
        if fw <= 3:
            return struct.pack(e + "BH", r["code"], r["arg"])
        return bytes([r["code"]]) + uleb(r["arg"])
    if kind == "VIB":
        s = r["s"]
        if fw <= 2:
            return struct.pack(e + "H%dh" % len(s), r["rate"], *s)
        if fw == 3:
            return (struct.pack("<HHh", r["rate"], len(s), s[0])
                    + b"".join(uleb(zz(b - a)) for a, b in zip(s, s[1:])))
        k, bits = rice_encode([zz(b - a) for a, b in zip(s, s[1:])])
        return struct.pack("<HBBh", r["rate"], len(s), k, s[0]) + bits
    if kind == "GPS":
        if fw <= 3:
            return struct.pack("<iihBB", r["lat"], r["lon"], r["alt"], r["sats"], r["fix"])
        v = _twos(r["lat"], 28)
        v = (v << 29) | _twos(r["lon"], 29)
        v = (v << 15) | _twos(r["alt"], 15)
        v = (v << 5) | r["sats"]
        v = (v << 3) | r["fix"]
        return v.to_bytes(10, "big")
    if kind == "ALM":
        if fw <= 3:
            return struct.pack(e + "BBh", r["ch"], r["lvl"], r["thr"])
        return struct.pack("<Bh", (r["ch"] << 4) | r["lvl"], r["thr"])
    if kind == "NOTE":
        t = r["text"].encode("ascii")
        return t if fw == 4 else bytes([len(t)]) + t
    if kind == "FLOW":
        return struct.pack("<I", r["pulses"])
    if kind == "CFG":
        if fw == 3:
            return struct.pack("<Bi", r["key"], r["value"])
        return bytes([r["key"]]) + uleb(zz(r["value"]))
    raise ValueError(kind)


def canon(kind: str, fw: int, r: dict[str, Any], hdr: dict[str, Any]) -> dict[str, Any]:
    if kind == "ENV":
        c0, c1, c2 = FACTORY if fw <= 2 else hdr["cal"]
        x = r["temp"]
        return {"temp_C": c0 + c1 * x + c2 * x * x, "rh_pct": -6.0 + 125.0 * r["rh"] / 65536.0,
                "press_hPa": r["press"] / 10.0 if fw <= 2 else r["press"] / 100.0}
    if kind == "PWR":
        return {"vbat_V": r["mv"] / 1000.0, "iload_mA": r["il"] / 2.0, "chg": r["chg"]}
    if kind == "EVT":
        return {"code": r["code"], "arg": r["arg"]}
    if kind == "VIB":
        return {"rate_Hz": r["rate"], "samples_g": [v / 2048.0 for v in r["s"]]}
    if kind == "GPS":
        sc = 1e7 if fw <= 3 else 1e6
        return {"lat_deg": r["lat"] / sc, "lon_deg": r["lon"] / sc, "alt_m": r["alt"] / 10.0 if fw <= 3 else float(r["alt"]),
                "sats": r["sats"], "fix": r["fix"]}
    if kind == "ALM":
        return {"channel": r["ch"], "level": r["lvl"], "threshold": r["thr"] / 10.0}
    if kind == "NOTE":
        return {"text": r["text"]}
    if kind == "FLOW":
        return {"volume_L": r["pulses"] / hdr["k"]}
    if kind == "CFG":
        return {"key": r["key"], "value": r["value"]}
    raise ValueError(kind)


# ---------------------------------------------------------------------------------------------------------------
# headers, frames, corruption

def build_header(fw: int, h: dict[str, Any]) -> bytes:
    s2000 = (h["start"] - EPOCH2000_MS) // 1000
    if fw == 1:
        return b"KR\x01\x00" + struct.pack(">II", h["serial"], s2000)
    if fw == 2:
        return b"KR\x02\x14" + struct.pack("<IIhHI", h["serial"], s2000 + h["tz"] * 60, h["tz"], h["model"], 0)
    if fw == 3:
        body = b"KR\x03\x24" + struct.pack("<IIhHfffHH", h["serial"], s2000, h["tz"], h["model"], *h["cal"], h["k"], 0)
    else:
        body = b"KR\x04\x28" + struct.pack("<IQhHfffHH", h["serial"], h["start"], h["tz"], h["model"], *h["cal"],
                                           h["k"], 0)
    return body + struct.pack("<I", crc32c(body))


def build_frame(fw: int, tid: int, off: int, payload: bytes) -> bytes:
    if fw == 1:
        body = bytes([tid, len(payload)]) + struct.pack(">I", off // 10) + payload
        return SYNC[1] + body + struct.pack(">H", crc16_ccitt_false(body))
    if fw == 2:
        body = bytes([tid]) + struct.pack("<HI", len(payload), off) + payload
        return SYNC[2] + body + struct.pack("<H", crc16_ccitt_false(body))
    if fw == 3:
        body = struct.pack("<HBI", len(payload), tid, off) + payload
    else:
        body = struct.pack("<HI", (tid << 11) | len(payload), off) + payload
    return SYNC[fw] + body + struct.pack("<I", crc32c(body))


def frame_end(blob: bytes, i: int, fw: int) -> int | None:
    """If a CRC-valid frame starts at i (sync included) return its end offset, else None."""
    n = len(blob)
    if fw == 1:
        if i + 8 > n:
            return None
        end = i + 8 + blob[i + 3] + 2
        if end > n:
            return None
        return end if struct.unpack(">H", blob[end - 2:end])[0] == crc16_ccitt_false(blob[i + 2:end - 2]) else None
    if fw == 2:
        if i + 9 > n:
            return None
        end = i + 9 + struct.unpack("<H", blob[i + 3:i + 5])[0] + 2
        if end > n:
            return None
        return end if struct.unpack("<H", blob[end - 2:end])[0] == crc16_ccitt_false(blob[i + 2:end - 2]) else None
    if fw == 3:
        if i + 9 > n:
            return None
        end = i + 9 + struct.unpack("<H", blob[i + 2:i + 4])[0] + 4
    else:
        if i + 8 > n:
            return None
        end = i + 8 + (struct.unpack("<H", blob[i + 2:i + 4])[0] & 0x7FF) + 4
    if end > n:
        return None
    return end if struct.unpack("<I", blob[end - 4:end])[0] == crc32c(blob[i + 2:end - 4]) else None


def scan_frames(blob: bytes, fw: int, hdr_len: int, exhaustive: bool = False) -> list[int]:
    sync = SYNC[fw]
    found = []
    pos = hdr_len
    while True:
        i = blob.find(sync, pos)
        if i < 0:
            return found
        e = frame_end(blob, i, fw)
        if e is not None:
            found.append(i)
        pos = i + 1 if (exhaustive or e is None) else e


def gen_file(rng: random.Random, fw: int, rare_p: float, rare_max: int, corrupt_p: float,
             min_events: int = 1) -> dict[str, Any]:
    year0 = {1: 2008, 2: 2012, 3: 2016, 4: 2020}[fw]
    start_s = rng.randint(0, 4 * 365 * 86400) + (datetime(year0, 1, 1, tzinfo=timezone.utc).timestamp())
    h: dict[str, Any] = {
        "fw": fw,
        "fw_str": rng.choice(FW_STR[fw]),
        "serial": rng.randint(*{1: (1000, 4999), 2: (3000, 8999), 3: (10000, 39999), 4: (30000, 99999)}[fw]),
        "start": int(start_s) * 1000 + (rng.randint(0, 999) if fw == 4 else 0),
        "tz": rng.choice(range(-600, 721, 30)) if fw >= 2 else 0,
        "model": rng.choice({1: (100,), 2: (210, 220), 3: (300, 310), 4: (400, 410, 420)}[fw]),
    }
    if fw >= 3:
        c0 = FACTORY[0] + rng.gauss(0, 0.35)
        c1 = FACTORY[1] * (1 + rng.gauss(0, 0.004))
        c2 = FACTORY[2] * (1 + rng.gauss(0, 0.12))
        h["cal"] = tuple(struct.unpack("<fff", struct.pack("<fff", c0, c1, c2)))
        h["k"] = rng.randint(100, 2000)
    header = build_header(fw, h)
    kinds = [k for k in AVAIL[fw] if k in COMMON_MIX]
    weights = [COMMON_MIX[k] for k in kinds]
    n = rng.randint(110, 300)
    seq = rng.choices(kinds, weights, k=n)
    for rk in RARE:
        if rk in AVAIL[fw] and rng.random() < rare_p:
            for _ in range(rng.randint(1, rare_max)):
                seq.insert(rng.randint(0, len(seq)), rk)
    st = _State(rng, fw)
    off = rng.randint(0, 3000) // 10 * 10
    frames, recs = [], []
    for kind in seq:
        off += rng.choice((rng.randint(200, 2000), rng.randint(1000, 30000), rng.randint(20000, 300000)))
        if fw == 1:
            off = off // 10 * 10
        r = gen_raw(kind, st, rng)
        frames.append(build_frame(fw, TYPE_ID[fw][kind], off, pack_payload(kind, fw, r)))
        recs.append({"kind": kind, "off": off, "raw": r, "fields": canon(kind, fw, r, h)})
    # corruption (damaged flash regions); retried until framing is unambiguous
    for _attempt in range(50):
        events: list[dict[str, Any]] = []
        damaged: set[int] = set()
        parts = [header]
        if rng.random() < corrupt_p:
            n_ev = rng.randint(min_events, 4)
            cand = list(range(1, len(frames) - 2))
            chosen: list[int] = []
            for _ in range(n_ev):
                c = rng.choice(cand)
                if all(abs(c - x) >= 3 for x in chosen):
                    chosen.append(c)
            types = rng.sample(["flip", "garbage", "trunc"] * 2, len(chosen))
            for c, kind in zip(chosen, types):
                events.append({"type": kind, "frame": c})
                if kind != "garbage":
                    damaged.add(c)
            eof_trunc = rng.random() < 0.25
        else:
            eof_trunc = False
        ev_by_frame = {e["frame"]: e for e in events}
        offsets: dict[int, int] = {}
        pos = len(header)
        for i, fr in enumerate(frames):
            e = ev_by_frame.get(i)
            if e and e["type"] == "garbage":
                g = bytearray(rng.randbytes(rng.randint(3, 40)))
                if rng.random() < 0.5:
                    p = rng.randint(0, len(g) - 2)
                    g[p:p + 2] = SYNC[fw]
                parts.append(bytes(g))
                pos += len(g)
            if e and e["type"] == "flip":
                fr = bytearray(fr)
                p = rng.randrange(len(fr))
                fr[p] ^= rng.randint(1, 255)
                if p + 1 < len(fr) and rng.random() < 0.3:
                    fr[p + 1] ^= rng.randint(1, 255)
                fr = bytes(fr)
            elif e and e["type"] == "trunc":
                fr = fr[:rng.randint(1, len(fr) - 1)]
            elif eof_trunc and i == len(frames) - 1:
                fr = fr[:rng.randint(1, len(fr) - 1)]
                damaged.add(i)
                events.append({"type": "eof", "frame": i})
            if i not in damaged:
                offsets[i] = pos
            parts.append(fr)
            pos += len(fr)
        blob = b"".join(parts)
        want = [offsets[i] for i in sorted(offsets)]
        if scan_frames(blob, fw, len(header)) == want and scan_frames(blob, fw, len(header), exhaustive=True) == want:
            break
    else:  # pragma: no cover
        raise RuntimeError("could not build an unambiguous corrupted file")
    for e in events:
        nxt = e["frame"] if e["type"] == "garbage" else e["frame"] + 1
        e["next"] = (recs[nxt]["kind"], recs[nxt]["off"]) if nxt < len(recs) and nxt not in damaged else None
    keep = [r for i, r in enumerate(recs) if i not in damaged]
    return {"fw": fw, "header": h, "hdr_len": len(header), "blob": blob, "records": keep, "n_damaged": len(damaged),
            "events": events, "kinds_present": sorted({r["kind"] for r in keep}, key=KINDS.index)}


def expected_output(f: dict[str, Any]) -> dict[str, Any]:
    h = f["header"]
    return {"serial": h["serial"], "fw": f["fw"], "start": h["start"],
            "records": [{"kind": r["kind"], "t": h["start"] + r["off"], **r["fields"]} for r in f["records"]]}


@lru_cache(maxsize=2)
def build_corpus(hidden: bool) -> tuple[dict[str, Any], ...]:
    rng = random.Random(SEED_HIDDEN if hidden else SEED_VISIBLE)
    files = []
    n = N_HIDDEN_PER_FW if hidden else N_VISIBLE_PER_FW
    order = [fw for fw in (1, 2, 3, 4) for _ in range(n)]
    rng.shuffle(order)
    for i, fw in enumerate(order):
        f = gen_file(rng, fw, rare_p=0.85 if hidden else 0.45, rare_max=4 if hidden else 3,
                     corrupt_p=0.75 if hidden else 0.45, min_events=2 if hidden else 1)
        f["stem"] = ("h%03d" if hidden else "dump_%03d") % (i + 1)
        files.append(f)
    return tuple(files)


def export_csv(f: dict[str, Any], kind: str) -> str:
    h = f["header"]
    out = io.StringIO()
    out.write("# KestrelView 2.3 - CSV export\n")
    out.write(f"# Unit S/N: {h['serial']:06d}\n# Firmware: {h['fw_str']}\n")
    out.write(f"# Logging start (UTC): {fmt_ts(h['start'])}\n# Report: {kind}\n")
    specs = FIELDS[kind]
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["time_utc"] + [s[0] for s in specs])
    for r in f["records"]:
        if r["kind"] != kind:
            continue
        row = [fmt_ts(h["start"] + r["off"])]
        for name, typ, dp, _tol, _w in specs:
            v = r["fields"][name]
            if typ == "f":
                row.append(f"{v:.{dp}f}")
            elif typ == "lf":
                row.append(";".join(f"{x:.{dp}f}" for x in v))
            else:
                row.append(str(v))
        w.writerow(row)
    return out.getvalue()


@lru_cache(maxsize=1)
def choose_exports() -> dict[str, tuple[str, ...]]:
    """Which (file, kind) pairs the visible corpus has vendor exports for."""
    files = build_corpus(False)
    rng = random.Random(SEED_VISIBLE + 1)
    chosen: dict[str, set[str]] = {}
    for f in files:
        if rng.random() < 0.55:
            ks = {k for k in f["kinds_present"] if rng.random() < (0.85 if k in RARE else 0.55)}
            if ks:
                chosen[f["stem"]] = ks
    # coverage floor: every (kind, fw) layout exported in >= 5 files and >= 12 (rare) / 40 (common) rows
    for fw in (1, 2, 3, 4):
        for kind in AVAIL[fw]:
            def stats() -> tuple[int, int]:
                nf = nr = 0
                for f in files:
                    if f["fw"] == fw and kind in chosen.get(f["stem"], ()):
                        nf += 1
                        nr += sum(r["kind"] == kind for r in f["records"])
                return nf, nr
            cands = [f for f in files if f["fw"] == fw and kind in f["kinds_present"]]
            rng.shuffle(cands)
            for f in cands:
                nf, nr = stats()
                if nf >= 5 and nr >= (12 if kind in RARE else 40):
                    break
                chosen.setdefault(f["stem"], set()).add(kind)
    return {s: tuple(sorted(ks, key=KINDS.index)) for s, ks in sorted(chosen.items())}


@lru_cache(maxsize=1)
def public_exports() -> dict[str, list[dict[str, Any]]]:
    files = {f["stem"]: f for f in build_corpus(False)}
    return {stem: [parse_export(export_csv(files[stem], k)) for k in ks] for stem, ks in choose_exports().items()}


# ---------------------------------------------------------------------------------------------------------------
# hidden scoring

KIND_WEIGHT = {"ENV": 10, "PWR": 8, "EVT": 6, "VIB": 16, "GPS": 10, "ALM": 5, "NOTE": 5, "FLOW": 5, "CFG": 5}
HEADER_WEIGHT, INTEGRITY_WEIGHT, RESYNC_WEIGHT = 6.0, 12.0, 12.0


def component_weights() -> dict[str, float]:
    w: dict[str, float] = {}
    for fw in (1, 2, 3, 4):
        w[f"header/fw{fw}"] = HEADER_WEIGHT / 4
        w[f"integrity/fw{fw}"] = INTEGRITY_WEIGHT / 4
        w[f"resync/fw{fw}"] = RESYNC_WEIGHT / 4
    for kind, kw in KIND_WEIGHT.items():
        fws = [fw for fw in (1, 2, 3, 4) if kind in AVAIL[fw]]
        for fw in fws:
            w[f"{kind}/fw{fw}"] = kw / len(fws)
    assert abs(sum(w.values()) - 100.0) < 1e-9
    return w


def score_hidden(files: tuple[dict[str, Any], ...], outs: dict[str, Any]) -> tuple[float, dict[str, float]]:
    acc: dict[str, list[float]] = {}

    def add(name: str, v: float, n: float = 1.0) -> None:
        a = acc.setdefault(name, [0.0, 0.0])
        a[0] += v
        a[1] += n

    for f in files:
        fw, h = f["fw"], f["header"]
        out = outs.get(f["stem"])
        o = out if isinstance(out, dict) else {}
        hv = sum(_NS["as_int"](o.get(k)) == v for k, v in (("serial", h["serial"]), ("fw", fw), ("start", h["start"])))
        add(f"header/fw{fw}", hv / 3)
        idx, n_dec, _ = index_records(out)
        matched = 0
        for r in f["records"]:
            got = idx.get((r["kind"], r["off"]))
            matched += got is not None
            add(f"{r['kind']}/fw{fw}", record_score(r["kind"], got, r["fields"]))
        if f["n_damaged"]:
            recall = matched / max(1, len(f["records"]))
            extras = max(0, n_dec - matched)
            add(f"integrity/fw{fw}", recall * max(0.0, 1.0 - extras / f["n_damaged"]))
        for e in f["events"]:
            if e["next"] is not None:
                add(f"resync/fw{fw}", float(tuple(e["next"]) in idx))
    weights = component_weights()
    comps = {name: (acc[name][0] / acc[name][1] if name in acc and acc[name][1] else 0.0) for name in weights}
    total = sum(weights[n] * comps[n] for n in weights)
    return total, comps


# ---------------------------------------------------------------------------------------------------------------
# jail runner

RUNNER_PY = r"""
import base64, json, os, select, signal, sys, time
sys.path.insert(0, "/workspace")
sys.setrecursionlimit(10000)
TIMEOUT = TIMEOUT_S
LIMIT = 4_000_000


class _TO(Exception):
    pass


def _alarm(*_):
    raise _TO()


def _plain(o):
    # numpy scalars / arrays -> plain Python values
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(type(o).__name__)


def run_one(decode, blob):
    # fork per dump: a hang (even inside C code), crash or os._exit only loses this dump
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            nul = os.open(os.devnull, os.O_WRONLY)
            os.dup2(nul, 1)
            os.dup2(nul, 2)
            try:
                res = {"status": "ok", "out": decode(blob)}
            except BaseException as e:
                res = {"status": "error", "error": f"{type(e).__name__}: {e}"[:200]}
            try:
                data = json.dumps(res, allow_nan=False, default=_plain).encode()
            except BaseException:
                data = b'{"status": "unserializable"}'
            with os.fdopen(w, "wb") as fh:
                fh.write(data)
        finally:
            os._exit(0)
    os.close(w)
    buf, status = bytearray(), None
    deadline = time.monotonic() + TIMEOUT
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            status = "timeout"
            break
        rl, _, _ = select.select([r], [], [], rem)
        if rl:
            chunk = os.read(r, 1 << 20)
            if not chunk:
                break
            buf += chunk
            if len(buf) > LIMIT:
                status = "too_large"
                break
    os.close(r)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    os.waitpid(pid, 0)
    if status:
        return json.dumps({"status": status})
    try:
        json.loads(buf)
        return buf.decode()
    except ValueError:
        return json.dumps({"status": "crash"})


def main():
    items = json.load(open(sys.argv[1]))
    start = int(sys.argv[2])
    real = sys.stdout
    sys.stdout = open(os.devnull, "w")
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(30)
    try:
        import recdecode
        decode = recdecode.decode
        signal.alarm(0)
    except BaseException as e:
        signal.alarm(0)
        real.write("IMPORT_ERROR " + json.dumps(f"{type(e).__name__}: {e}"[:300]) + "\n")
        real.flush()
        return
    signal.signal(signal.SIGALRM, signal.SIG_IGN)
    for it in items[start:]:
        line = run_one(decode, base64.b64decode(it["b64"]))
        real.write("O " + it["id"] + " " + line + "\n")
        real.flush()


main()
""".replace("TIMEOUT_S", repr(DECODE_TIMEOUT_S))


def _run_chunk(jail: GitJail, items: list[dict[str, str]], readonly: bool) -> tuple[dict[str, dict], str | None]:
    results: dict[str, dict] = {}
    err = None
    ids = [it["id"] for it in items]
    payload = json.dumps(items)
    start, attempts = 0, 0
    while start < len(items) and attempts < len(items) + 2:
        attempts += 1
        cmd = ("mkdir -p /tmp/g && cat > /tmp/g/items.json && "
               "cat > /tmp/g/run.py <<'__EOF_RUN__'\n" + RUNNER_PY + "\n__EOF_RUN__\n"
               f"cd /tmp/g && python3 run.py /tmp/g/items.json {start}")
        res = jail.exec(cmd, timeout_s=20.0 + (DECODE_TIMEOUT_S + 1.0) * (len(items) - start),
                        max_output_chars=200_000_000, readonly_workspace=readonly, stdin_text=payload)
        for line in res.stdout.splitlines():
            if line.startswith("IMPORT_ERROR"):
                try:
                    err = json.loads(line[len("IMPORT_ERROR "):])
                except json.JSONDecodeError:
                    err = "import error"
            elif line.startswith("O "):
                parts = line.split(" ", 2)
                if len(parts) == 3 and parts[1] in ids and parts[1] not in results:
                    try:
                        r = json.loads(parts[2])
                        results[parts[1]] = r if isinstance(r, dict) else {}
                    except (json.JSONDecodeError, RecursionError):
                        results[parts[1]] = {}
        if err:
            break
        done = [i for i, iid in enumerate(ids) if iid in results]
        nxt = (max(done) + 1) if done else start
        if nxt <= start:
            results[ids[start]] = {"status": "crash"}
            nxt = start + 1
        start = nxt
    return results, err


def run_decoder(jail: GitJail, files: list[dict[str, Any]], readonly: bool) -> tuple[dict[str, Any], str | None]:
    """Run recdecode.decode on each file's bytes inside the jail (inputs only). Returns {stem: output or None}."""
    items = [{"id": f["stem"], "b64": base64.b64encode(f["blob"]).decode()} for f in files]
    chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
    results: dict[str, dict] = {}
    err = None
    with ThreadPoolExecutor(WORKERS) as ex:
        for r, e in ex.map(lambda c: _run_chunk(jail, c, readonly), chunks):
            results.update(r)
            err = err or e
    outs = {f["stem"]: (results.get(f["stem"], {}).get("out") if results.get(f["stem"], {}).get("status") == "ok"
                        else None) for f in files}
    return outs, err


# ---------------------------------------------------------------------------------------------------------------
# workspace files

README_MD = r'''# Kestrel KR-series telemetry dumps: write a decoder

We inherited raw flash dumps from Kestrel Instruments KR-series field telemetry recorders (the company is gone). The
only tool that could read them was the vendor's Windows app "KestrelView", which no longer runs. There is no format
specification, no source code and nobody to ask. All we have is:

- `data/rec/dump_NNN.rec`: 120 raw dumps from units running four firmware generations (1.x, 2.x, 3.x, 4.x).
  Some were pulled from failing flash cards and contain damaged regions.
- `data/exports/dump_NNN.KIND.csv`: CSV exports that someone made years ago with KestrelView, for some record kinds
  of some dumps only (one file per dump and record kind). Each starts with a `#` preamble giving the unit serial,
  firmware version and logging start time, then one row per record of that kind. KestrelView silently skipped
  any frame it could not verify, and so must you.
- `data/brochure.txt`: the scanned text of a sales brochure.

Your job: reverse-engineer the format and write `recdecode.py` with

```python
def decode(blob: bytes) -> dict
```

that turns the bytes of one dump (any firmware generation) into the canonical JSON below. It will be run on new dumps
from other units that you have never seen and that have no exports, so everything (framing, checksums, every
firmware's layouts, every record kind, compression, calibration, damaged-region handling) has to be decoded from
the bytes alone. Only the Python standard library and numpy are available.

## Canonical output

```
{
  "serial": int,     # unit serial number (exports: "Unit S/N")
  "fw": int,         # firmware generation 1..4 (exports: the major part of "Firmware", e.g. 3 for "3.10")
  "start": int,      # logging start, UTC, milliseconds since 1970-01-01 (exports: "Logging start (UTC)")
  "records": [       # every intact record in the dump, in file order
    {"kind": "ENV", "t": int, "temp_C": float, "rh_pct": float, "press_hPa": float},
    ...
  ]
}
```

`t` is the record's time, UTC, in milliseconds since 1970-01-01 (exports print it as `time_utc`). `kind` is one of
the record kinds below; the remaining keys are exactly the export columns for that kind, in the export's units:

| kind | fields (type, tolerance) |
|------|--------------------------|
| ENV  | temp_C (float, 0.002), rh_pct (float, 6e-5), press_hPa (float, 0.006) |
| PWR  | vbat_V (float, 6e-4), iload_mA (float, 0.06), chg (int) |
| EVT  | code (int), arg (int) |
| VIB  | rate_Hz (int), samples_g (list of float, each 6e-7) |
| GPS  | lat_deg (float, 6e-8), lon_deg (float, 6e-8), alt_m (float, 0.06), sats (int), fix (int) |
| ALM  | channel (int), level (int), threshold (float, 0.06) |
| NOTE | text (str) |
| FLOW | volume_L (float, 6e-5) |
| CFG  | key (int), value (int) |

Floats are compared with the absolute tolerance shown, against the exact value the recorder measured (the exports
round to fewer decimals; the tolerances are about 0.6 of the export's last printed digit, except temp_C). Integers
and strings must match exactly. Not every kind exists in every firmware generation. Records you are unsure about
are better left out than guessed: a record whose bytes are damaged must not be output.

## Scoring

The final score (0-100) comes from running your decoder on a fresh set of hidden dumps (all four firmware
generations, all record kinds, with and without damaged regions). Credit is split into many independent parts:
the header fields per firmware generation; for every (record kind, firmware generation) pair, the weighted fraction
of correct fields over all intact records of that kind (a VIB record's `samples_g` counts 4x its `rate_Hz`);
integrity (no records produced from damaged frames, weighted by how many intact records you recover); and recovery
(the first intact record after each damaged region is decoded). Records are matched by `kind` and `t - start`.
`decode` gets at most 5 s per dump; a crash or timeout scores zero for that dump only. Anything it prints is
discarded. Return plain Python values (numpy scalars and arrays are converted with `.tolist()`).

- `python3 eval_public.py` decodes every dump that has exports and prints the agreement with the exports (JSON;
  `public_score` = weighted % of exported fields and header fields reproduced). This only covers what the exports
  cover; the hidden score covers everything.
- `python3 check.py [fwN] [KIND]` lists mismatches against the exports.
'''

BROCHURE_TXT = '''KESTREL INSTRUMENTS -- KR-SERIES FIELD TELEMETRY RECORDERS

Rugged. Autonomous. Trusted on six continents.

The KR-series logs everything that matters at a remote site: air temperature, humidity and barometric pressure,
battery and load, vibration bursts from rotating machinery, discrete events, and operator notes keyed in on site.
Firmware 2 added GPS position fixes and threshold alarms. Firmware 3 added flow metering and remote configuration,
plus per-unit sensor calibration stored on the unit itself. Firmware 4 squeezes up to 40% more history into the same
flash with smart compression.

Every frame is written with a sync marker and a checksum, so a damaged flash sector never corrupts the rest of the
log: KestrelView simply skips what it cannot verify and carries on.

KestrelView for Windows reads every KR log ever made and exports clean CSV reports.
'''

STARTER_DECODER = '''"""Decoder for Kestrel KR-series .rec dumps. See README.md for the canonical output."""


def decode(blob: bytes) -> dict:
    return {"serial": None, "fw": None, "start": None, "records": []}
'''

PUBEVAL_PY = r'''"""Shared helpers for eval_public.py / check.py: export parsing, comparison and a crash-safe decoder runner."""
import base64, glob, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))

PUBCMP

RUNNER = RUNNER_SRC


def load_exports():
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, "data", "exports", "*.csv"))):
        stem = os.path.basename(p).split(".")[0]
        with open(p) as fh:
            out.setdefault(stem, []).append(parse_export(fh.read()))
    return out


def run_decoder(stems):
    """Decode data/rec/<stem>.rec for each stem in a child process (resumes after a crash). Returns {stem: out}."""
    items = []
    for s in stems:
        with open(os.path.join(HERE, "data", "rec", s + ".rec"), "rb") as fh:
            items.append({"id": s, "b64": base64.b64encode(fh.read()).decode()})
    path = "/tmp/_kr_public_items.json"
    with open(path, "w") as fh:
        json.dump(items, fh)
    runner = RUNNER.replace('"/workspace"', repr(HERE))
    results, start, err = {}, 0, None
    while start < len(items):
        try:
            p = subprocess.run([sys.executable, "-c", runner, path, str(start)], capture_output=True, text=True,
                               timeout=20 + 6 * (len(items) - start), cwd=HERE)
            lines = p.stdout.splitlines()
        except subprocess.TimeoutExpired as e:
            lines = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")).splitlines()
        for line in lines:
            if line.startswith("IMPORT_ERROR"):
                err = json.loads(line[len("IMPORT_ERROR "):])
            elif line.startswith("O "):
                _, sid, rest = line.split(" ", 2)
                if sid not in results:
                    try:
                        results[sid] = json.loads(rest)
                    except ValueError:
                        results[sid] = {}
        if err:
            break
        done = [i for i, it in enumerate(items) if it["id"] in results]
        nxt = (max(done) + 1) if done else start
        if nxt <= start:
            results[items[start]["id"]] = {"status": "crash"}
            nxt = start + 1
        start = nxt
    outs = {s: (results.get(s, {}).get("out") if results.get(s, {}).get("status") == "ok" else None) for s in stems}
    status = {s: results.get(s, {}).get("status", "missing") for s in stems}
    return outs, status, err
'''

EVAL_PUBLIC_PY = r'''"""Public evaluator: agreement of recdecode.decode with the vendor CSV exports. Prints JSON."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pubeval import load_exports, run_decoder, public_cells


def main():
    exports = load_exports()
    outs, status, err = run_decoder(sorted(exports))
    correct, total, groups, _ = public_cells(exports, outs)
    score = round(100.0 * correct / total, 4) if total else 0.0
    print(json.dumps({
        "public_score": score,
        "all_ok": total > 0 and correct >= total - 1e-9,
        "import_error": err,
        "failed_dumps": sorted(s for s, st in status.items() if st != "ok"),
        "groups": {k: "%.1f/%d" % (a, b) for k, (a, b) in sorted(groups.items())},
    }))


if __name__ == "__main__":
    main()
'''

CHECK_PY = r'''"""Human-readable public check: python3 check.py [fwN] [KIND] -- lists mismatches against the exports."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pubeval import load_exports, run_decoder, public_cells


def main():
    args = [a for a in sys.argv[1:]]
    fw = next((int(a[2:]) for a in args if a.lower().startswith("fw") and a[2:].isdigit()), None)
    kinds = {a.upper() for a in args if not a.lower().startswith("fw")}
    exports = load_exports()
    if fw is not None:
        exports = {s: e for s, e in exports.items() if e[0]["fw"] == fw}
    if kinds:
        exports = {s: [x for x in e if x["kind"] in kinds] for s, e in exports.items()}
        exports = {s: e for s, e in exports.items() if e}
    outs, status, err = run_decoder(sorted(exports))
    if err:
        print("IMPORT ERROR:", err)
        return
    for s, st in sorted(status.items()):
        if st != "ok":
            print(f"{s}: decoder {st}")
    correct, total, groups, bad = public_cells(exports, outs)
    for stem, kind, key, want, got in bad[:30]:
        print(f"{stem} {kind} {key}\n    want={json.dumps(want)[:300]}\n    got ={json.dumps(got)[:300]}")
    print()
    for k, (a, b) in sorted(groups.items()):
        print(f"{k:16s} {a:9.1f}/{b}")
    print(f"\npublic score {100.0 * correct / total if total else 0:.2f}  ({len(bad)}{'+' if len(bad) >= 400 else ''} mismatches)")


if __name__ == "__main__":
    main()
'''


class FormatReverseTask(ResearchTask):
    name = "format_reverse"
    description = ("Reverse-engineer an undocumented multi-firmware binary telemetry format from dumps + partial CSV "
                   "exports and write an exact decoder; graded on fresh hidden dumps.")
    decomposability = "semi_decomposable"

    def starter_files(self) -> dict[str, str | bytes]:
        files: dict[str, str | bytes] = {
            "README.md": README_MD,
            "data/brochure.txt": BROCHURE_TXT,
            "recdecode.py": STARTER_DECODER,
            "_pubeval.py": PUBEVAL_PY.replace("PUBCMP", PUBCMP_PY).replace("RUNNER_SRC", repr(RUNNER_PY)),
            "eval_public.py": EVAL_PUBLIC_PY,
            "check.py": CHECK_PY,
        }
        corpus = {f["stem"]: f for f in build_corpus(False)}
        for stem, f in corpus.items():
            files[f"data/rec/{stem}.rec"] = f["blob"]
        for stem, kinds in choose_exports().items():
            for k in kinds:
                files[f"data/exports/{stem}.{k}.csv"] = export_csv(corpus[stem], k)
        return files

    def prompt(self) -> str:
        return (
            "You are a software engineer working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`. Reverse-engineer the undocumented Kestrel KR-series binary dump format (four firmware "
            "generations) from the raw dumps in `data/rec/` and the partial vendor CSV exports in `data/exports/`, and "
            "write `recdecode.py` whose `decode(blob)` outputs the canonical JSON described in the README. You are "
            "graded on fresh hidden dumps with no exports, so every part of the format must be decoded from the bytes.\n"
            "Run `python3 eval_public.py` for agreement with the exports and `python3 check.py [fwN] [KIND]` to see "
            "mismatches, commit milestones, and stop with a summary when you are done."
        )

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        visible = {f["stem"]: f for f in build_corpus(False)}
        exports = public_exports()
        pub_outs, err = run_decoder(jail, [visible[s] for s in sorted(exports)], readonly=True)
        correct, total, groups, _ = public_cells(exports, pub_outs)
        pub = round(100.0 * correct / total, 4) if total else 0.0
        comps: dict[str, float] = {}
        if include_hidden and not err:
            hidden = build_corpus(True)
            hid_outs, err2 = run_decoder(jail, list(hidden), readonly=True)
            err = err or err2
            hid, comps = score_hidden(hidden, hid_outs)
        elif include_hidden:
            hid = 0.0
        else:
            hid = pub
        hid = round(hid, 4)
        return EvalResult(
            task_name=self.name,
            public_score=pub,
            hidden_score=hid,
            valid=True,
            summary=f"valid=True pub={pub:.2f} hid={hid:.2f}" + (f" import_error={str(err)[:80]}" if err else ""),
            details={"components": {k: round(v, 4) for k, v in comps.items()},
                     "public_groups": {k: f"{a:.1f}/{b}" for k, (a, b) in sorted(groups.items())}, "error": err},
            duration_s=time.monotonic() - t0,
        )
