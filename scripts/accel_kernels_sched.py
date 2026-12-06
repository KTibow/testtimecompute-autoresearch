"""Tiny straight-line list scheduler used to write the accel_kernels reference solutions (host-only helper).

sched(ops) packs a list of single ops (sequential semantics) into Kestrel-8 bundles: it respects register
RAW/WAR/WAW with the ISA latencies, unit limits, and memory ordering between ops of the same memory class (an op may
end with `@cls`; unannotated memory ops are all in class "*" which conflicts with every class). The last op may be a
branch; it is placed in the final bundle.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/ttc_autoresearch/evals/data/accel_kernels/workspace"))
from kestrel.asm import UNIT_LIMITS, _decode_bundle  # noqa: E402


def _decode(op: str, consts: dict[str, int]):
    labels = {name: 0 for name in re.findall(r"[A-Za-z_][\w.]*", op)}
    (d,) = _decode_bundle([op], consts, labels)
    return d


def sched(ops: list[str], consts: dict[str, int] | None = None, indent: str = "    ") -> str:
    consts = consts or {}
    bundles: list[list[str]] = []
    units: list[dict[str, int]] = []
    writes: list[set[int]] = []
    ready: dict[int, int] = {}       # reg -> cycle its latest value is ready
    last_read: dict[int, int] = {}   # reg -> latest cycle it is read
    last_write: dict[int, int] = {}
    mem_last_store: dict[str, int] = {}
    mem_last_load: dict[str, int] = {}
    branch = None
    floor = 0
    last_dma = -1
    for raw in ops:
        raw = raw.strip()
        if not raw:
            continue
        if raw == "--":              # scheduling barrier
            floor = len(bundles)
            continue
        cls = None
        if "@" in raw:
            raw, cls = raw.split("@")
            raw, cls = raw.strip(), cls.strip()
        mn, unit, dsts, srcs, lat, args = _decode(raw, consts)
        if unit == "B":
            branch = (raw, max([ready.get(r, 0) for r in srcs] + [last_write.get(r, -1) + 1 for r in srcs] + [0]))
            continue
        e = floor
        for r in srcs:
            e = max(e, ready.get(r, 0))
        for r in dsts:
            e = max(e, ready.get(r, 0), last_read.get(r, 0), last_write.get(r, -1) + 1)
        if unit == "M":
            c = cls or "*"
            is_store = mn in ("st", "vst", "vscatter")
            for k in set(mem_last_store) | set(mem_last_load):
                if k == c or "*" in (k, c):
                    if is_store:   # stores in one bundle apply in slot order, after the bundle's loads
                        e = max(e, mem_last_store.get(k, 0), mem_last_load.get(k, 0))
                    else:
                        e = max(e, mem_last_store.get(k, -1) + 1)
        if unit == "D":   # keep DMA ops in program order
            e = max(e, last_dma + 1)
        while True:
            while len(bundles) <= e:
                bundles.append([])
                units.append({u: 0 for u in UNIT_LIMITS})
                writes.append(set())
            if units[e][unit] < UNIT_LIMITS[unit] and not (set(dsts) & writes[e]):
                break
            e += 1
        bundles[e].append(raw)
        units[e][unit] += 1
        writes[e].update(dsts)
        for r in dsts:
            ready[r] = e + lat
            last_write[r] = e
        for r in srcs:
            last_read[r] = max(last_read.get(r, 0), e)
        if unit == "M":
            c = cls or "*"
            if mn in ("st", "vst", "vscatter"):
                mem_last_store[c] = max(mem_last_store.get(c, -1), e)
            else:
                mem_last_load[c] = max(mem_last_load.get(c, 0), e)
        if unit == "D":
            last_dma = e
    if branch is not None:
        while len(bundles) <= branch[1] or not bundles:
            bundles.append([])
        bundles[-1].append(branch[0])
    return "\n".join(indent + (" | ".join(b) if b else "nop") for b in bundles) + "\n"
