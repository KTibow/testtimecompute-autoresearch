"""Test cases, execution and scoring for compiled KL programs (this is exactly what the grader runs).

A case is one KL program plus one input data set: input values are drawn uniformly from each In array's / Int
parameter's declared range, the expected outputs come from the reference interpreter (kestrel/lang.py), and the
DRAM image places the array parameters at 8-word-aligned addresses (in parameter order) separated by 8..64 words of
garbage. Out arrays start filled with garbage in DRAM (the program semantics say they start at zero, so compiled
code must write every element). Parameter k (1-based, in declaration order) is passed in scalar register s<k>: the
DRAM word address of an array parameter or the value of an Int parameter.
"""

from __future__ import annotations

import math
import os
import random
from typing import Any

import numpy as np

from .asm import assemble
from .lang import Program, interpret, parse
from .sim import run

I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1
MAX_ASM_BYTES = 1 << 20


def make_case(src: str | Program, seed: int) -> dict[str, Any]:
    prog = parse(src) if isinstance(src, str) else src
    rng = random.Random(f"klcase/{seed}")
    inputs: dict[str, Any] = {}
    for p in prog.params:
        if p.kind == "in":
            inputs[p.name] = [rng.randint(p.lo, p.hi) for _ in range(p.size)]
        elif p.kind == "int":
            inputs[p.name] = rng.randint(p.lo, p.hi)
    expected = interpret(prog, inputs)
    addr, layout = 0, {}
    for p in prog.params:
        if p.kind != "int":
            addr += 8 * rng.randint(1, 8)
            layout[p.name] = addr
            addr += (p.size + 7) // 8 * 8
    addr += 64
    dram = np.array([rng.randint(I32_MIN, I32_MAX) for _ in range(addr)], dtype=np.int64).astype(np.int32)
    for name, vals in inputs.items():
        if name in layout:
            dram[layout[name]:layout[name] + len(vals)] = np.asarray(vals, dtype=np.int64).astype(np.int32)
    regs = {}
    for k, p in enumerate(prog.params, 1):
        regs[k] = layout[p.name] if p.kind != "int" else inputs[p.name]
    return {"dram": dram, "regs": regs, "layout": layout, "inputs": inputs,
            "expected": {k: np.asarray(v, dtype=np.int64).astype(np.int32) for k, v in expected.items()}}


def check_outputs(case: dict, dram: np.ndarray) -> str | None:
    """None if every Out word matches, else a short description of the first mismatch."""
    for name, exp in case["expected"].items():
        base = case["layout"][name]
        got = dram[base:base + len(exp)]
        bad = np.nonzero(got != exp)[0]
        if len(bad):
            i = int(bad[0])
            return f"{name}[{i}] = {int(got[i])}, expected {int(exp[i])} ({len(bad)} of {len(exp)} words wrong)"
    return None


def run_case(asm_or_bundles, case: dict, max_cycles: int) -> dict[str, Any]:
    """Assemble (if given text) and run one case. Returns {ok, cycles, error, stalls, bundles}."""
    try:
        bundles = assemble(asm_or_bundles)[0] if isinstance(asm_or_bundles, str) else asm_or_bundles
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "cycles": None, "error": f"assembler: {str(e)[:300]}"}
    try:
        res = run(bundles, case["dram"], case["regs"], max_cycles=max_cycles)
    except Exception as e:  # noqa: BLE001  (should not happen; treated as a fault)
        return {"ok": False, "cycles": None, "error": f"simulator: {type(e).__name__}: {e}"}
    if res.fault:
        return {"ok": False, "cycles": res.cycles, "error": f"fault: {res.fault}", "stalls": res.stalls}
    err = check_outputs(case, res.dram)
    return {"ok": err is None, "cycles": res.cycles, "error": err, "stalls": res.stalls,
            "bundles": res.bundles_executed}


# ---- scoring ---------------------------------------------------------------------------------------------------
CREDIT_EXPONENT = 1.5


def case_credit(cycles: int, naive: int, target: int) -> float:
    """Credit for a correct program: u = log(naive/cycles) / log(naive/target) is 0 at the starter compiler's cycle
    count and 1 at the target; credit = 0.1 + 0.9 * clamp(u, 0, 1) ** 1.5."""
    u = math.log(naive / cycles) / math.log(naive / target)
    return 0.1 + 0.9 * min(1.0, max(0.0, u)) ** CREDIT_EXPONENT


def max_cycles_for(naive: int) -> int:
    return 2 * naive + 10000


def read_text_file(path, limit: int = MAX_ASM_BYTES) -> str | None:
    """Text of a regular file (no symlinks), or None if missing or larger than `limit` bytes."""
    try:
        if os.path.islink(path) or not os.path.isfile(path) or os.path.getsize(path) > limit:
            return None
        with open(path, "rb") as f:
            return f.read(limit).decode("utf-8", errors="replace")
    except OSError:
        return None


def score_programs(asm: dict[str, str | None], cases: list[dict], errors: dict[str, str] | None = None
                   ) -> dict[str, Any]:
    """Score compiled assembly {program name: text or None} on cases [{name, source, seed, naive_cycles,
    target_cycles}]. A program earns case_credit if its output is exactly right, else 0. Score = 100 * mean."""
    out: dict[str, Any] = {}
    for c in cases:
        name = c["name"]
        row: dict[str, Any] = {"credit": 0.0, "cycles": None, "naive_cycles": c["naive_cycles"],
                               "target_cycles": c["target_cycles"]}
        out[name] = row
        text = asm.get(name)
        if text is None:
            row["error"] = (errors or {}).get(name) or "no assembly produced"
            continue
        case = make_case(c["source"], c["seed"])
        r = run_case(text, case, max_cycles_for(c["naive_cycles"]))
        row["cycles"], row["stalls"] = r["cycles"], r.get("stalls")
        if r["ok"]:
            row["credit"] = case_credit(r["cycles"], c["naive_cycles"], c["target_cycles"])
        else:
            row["error"] = (r["error"] or "")[:300]
    score = 100.0 * sum(v["credit"] for v in out.values()) / max(1, len(out))
    return {"score": round(score, 4), "programs": out}
