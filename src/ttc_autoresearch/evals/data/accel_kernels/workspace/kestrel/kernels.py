"""The 10 Kestrel-8 kernels: argument conventions, shape constraints, reference semantics, case generation, scoring.

Every kernel receives its arguments in scalar registers (DRAM word addresses of arrays, then sizes); all other
registers start at 0, the scratchpad starts zeroed, and output arrays in DRAM start filled with garbage. A kernel
must write every output word. Arithmetic is 32-bit two's complement (wrap-around) unless stated otherwise.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .asm import assemble
from .sim import run

I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1


def wrap(a) -> np.ndarray:
    a = np.asarray(a, dtype=np.int64)
    return ((a + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


@dataclass
class Kernel:
    name: str
    regs: tuple[str, ...]            # register order s1, s2, ...: array names or size-parameter names
    outputs: tuple[str, ...]         # array names that are outputs
    sizes: Callable[[dict], dict]    # params -> {array name: length}
    gen: Callable[[dict, random.Random], dict]       # params, rng -> input arrays (lists of ints)
    ref: Callable[[dict, dict], dict]                # params, inputs -> outputs (int arrays)
    check: Callable[[dict], None]    # raises ValueError if params violate the documented constraints
    doc: str


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _ints(rng: random.Random, n: int, lo: int, hi: int) -> list[int]:
    return [rng.randint(lo, hi) for _ in range(n)]


def _vals(rng: random.Random, n: int, mode: str) -> list[int]:
    if mode == "full":
        return [rng.randint(I32_MIN, I32_MAX) for _ in range(n)]
    if mode == "small":
        return _ints(rng, n, -1000, 1000)
    return _ints(rng, n, -(1 << 20), 1 << 20)


# ---- 1. dot ----------------------------------------------------------------------------------------------------
def _dot_ref(p, a):
    x, y = np.array(a["x"], np.int64), np.array(a["y"], np.int64)
    return {"out": wrap([int(wrap(x * y).sum())])}


# ---- 2. gemv ---------------------------------------------------------------------------------------------------
def _gemv_ref(p, a):
    A = np.array(a["A"], np.int64).reshape(p["m"], p["n"])
    return {"y": wrap(A @ np.array(a["x"], np.int64))}


# ---- 3. gemm ---------------------------------------------------------------------------------------------------
def _gemm_ref(p, a):
    A = np.array(a["A"], np.int64).reshape(p["M"], p["K"])
    B = np.array(a["B"], np.int64).reshape(p["K"], p["N"])
    return {"C": wrap(A @ B).reshape(-1)}


# ---- 4. conv3x3 ------------------------------------------------------------------------------------------------
def _conv_ref(p, a):
    H, W = p["H"], p["W"]
    img = np.zeros((H + 2, W + 2), np.int64)
    img[1:-1, 1:-1] = np.array(a["img"], np.int64).reshape(H, W)
    w = np.array(a["w"], np.int64).reshape(3, 3)
    acc = np.zeros((H, W), np.int64)
    for di in range(3):
        for dj in range(3):
            acc += w[di, dj] * img[di:di + H, dj:dj + W]
    return {"out": np.clip((acc + 64) >> 7, 0, 255).reshape(-1)}


# ---- 5. scan ---------------------------------------------------------------------------------------------------
def _scan_ref(p, a):
    return {"y": wrap(np.cumsum(np.array(a["x"], np.int64)))}


# ---- 6. hist ---------------------------------------------------------------------------------------------------
def _hist_ref(p, a):
    return {"counts": np.bincount(np.array(a["x"]), minlength=256)}


# ---- 7. transpose ----------------------------------------------------------------------------------------------
def _transpose_ref(p, a):
    return {"B": np.array(a["A"], np.int64).reshape(p["R"], p["C"]).T.reshape(-1)}


# ---- 8. fir ----------------------------------------------------------------------------------------------------
def _fir_ref(p, a):
    n, T = p["n"], p["T"]
    x, h = np.array(a["x"], np.int64), np.array(a["h"], np.int64)
    y = np.zeros(n, np.int64)
    for k in range(T):
        y += h[k] * x[k:k + n]
    return {"y": wrap(y)}


# ---- 9. spmv ---------------------------------------------------------------------------------------------------
def _spmv_ref(p, a):
    rp, col, val, x = a["rowptr"], a["col"], np.array(a["val"], np.int64), np.array(a["x"], np.int64)
    y = [int(wrap((val[rp[i]:rp[i + 1]] * x[col[rp[i]:rp[i + 1]]]).sum())) for i in range(p["m"])]
    return {"y": np.array(y, np.int64)}


def _spmv_gen(p, rng):
    m, n = p["m"], p["n"]
    lens = [rng.choice([0, 1, 2, 3, 5, 8, 9, 13, 16, 17, 24, 31]) if rng.random() < 0.3 else rng.randint(0, 12)
            for _ in range(m)]
    while sum(lens) > p.get("nnz_max", 4096):
        i = rng.randrange(m)
        lens[i] //= 2
    rowptr = [0]
    col: list[int] = []
    for ln in lens:
        cols = sorted(rng.sample(range(n), min(ln, n)))
        col += cols
        rowptr.append(len(col))
    nnz = len(col)
    return {"rowptr": rowptr, "col": col, "val": _vals(rng, nnz, p.get("vals", "small")),
            "x": _vals(rng, n, p.get("vals", "small"))}


# ---- 10. median3x3 ---------------------------------------------------------------------------------------------
def _median_ref(p, a):
    H, W = p["H"], p["W"]
    img = np.zeros((H + 2, W + 2), np.int64)
    img[1:-1, 1:-1] = np.array(a["img"], np.int64).reshape(H, W)
    stack = np.stack([img[di:di + H, dj:dj + W] for di in range(3) for dj in range(3)])
    return {"out": np.sort(stack, axis=0)[4].reshape(-1)}


def _img_check(p):
    _req(4 <= p["H"] <= 64 and 8 <= p["W"] <= 128 and p["W"] % 8 == 0 and p["H"] * p["W"] <= 2048,
         "need 4<=H<=64, 8<=W<=128, W%8==0, H*W<=2048")


KERNELS: dict[str, Kernel] = {k.name: k for k in [
    Kernel("dot", ("x", "y", "out", "n"), ("out",),
           lambda p: {"x": p["n"], "y": p["n"], "out": 1},
           lambda p, r: {"x": _vals(r, p["n"], p.get("vals", "mid")), "y": _vals(r, p["n"], p.get("vals", "mid"))},
           _dot_ref,
           lambda p: _req(512 <= p["n"] <= 8192 and p["n"] % 64 == 0, "need 512<=n<=8192, n%64==0"),
           "out[0] = sum_i x[i]*y[i]   (wrap-around int32)"),
    Kernel("gemv", ("A", "x", "y", "m", "n"), ("y",),
           lambda p: {"A": p["m"] * p["n"], "x": p["n"], "y": p["m"]},
           lambda p, r: {"A": _vals(r, p["m"] * p["n"], p.get("vals", "small")),
                         "x": _vals(r, p["n"], p.get("vals", "small"))},
           _gemv_ref,
           lambda p: _req(8 <= p["m"] <= 64 and p["m"] % 8 == 0 and 32 <= p["n"] <= 256 and p["n"] % 8 == 0,
                          "need 8<=m<=64, m%8==0, 32<=n<=256, n%8==0"),
           "y[i] = sum_j A[i*n+j]*x[j]   (A is m x n row-major)"),
    Kernel("gemm", ("A", "B", "C", "M", "N", "K"), ("C",),
           lambda p: {"A": p["M"] * p["K"], "B": p["K"] * p["N"], "C": p["M"] * p["N"]},
           lambda p, r: {"A": _vals(r, p["M"] * p["K"], p.get("vals", "small")),
                         "B": _vals(r, p["K"] * p["N"], p.get("vals", "small"))},
           _gemm_ref,
           lambda p: _req(all(8 <= p[k] <= 32 and p[k] % 8 == 0 for k in "MNK"), "need M,N,K in {8,16,24,32}"),
           "C[i*N+j] = sum_k A[i*K+k]*B[k*N+j]   (all row-major)"),
    Kernel("conv3x3", ("img", "w", "out", "H", "W"), ("out",),
           lambda p: {"img": p["H"] * p["W"], "w": 9, "out": p["H"] * p["W"]},
           lambda p, r: {"img": _ints(r, p["H"] * p["W"], 0, 255), "w": _ints(r, 9, -128, 127)},
           _conv_ref, _img_check,
           "acc = sum_{di,dj in -1..1} w[(di+1)*3+(dj+1)] * img[i+di][j+dj] (zero outside the image);\n"
           "out[i*W+j] = clamp((acc + 64) >> 7, 0, 255)   (arithmetic shift)"),
    Kernel("scan", ("x", "y", "n"), ("y",),
           lambda p: {"x": p["n"], "y": p["n"]},
           lambda p, r: {"x": _vals(r, p["n"], p.get("vals", "mid"))},
           _scan_ref,
           lambda p: _req(512 <= p["n"] <= 8192 and p["n"] % 64 == 0, "need 512<=n<=8192, n%64==0"),
           "y[i] = x[0] + ... + x[i]   (inclusive prefix sum, wrap-around int32)"),
    Kernel("hist", ("x", "counts", "n"), ("counts",),
           lambda p: {"x": p["n"], "counts": 256},
           lambda p, r: {"x": ([r.choice([7, 7, 7, 200, r.randint(0, 255)]) for _ in range(p["n"])]
                               if p.get("vals") == "skew" else _ints(r, p["n"], 0, 255))},
           _hist_ref,
           lambda p: _req(512 <= p["n"] <= 8192 and p["n"] % 64 == 0, "need 512<=n<=8192, n%64==0"),
           "counts[v] = number of i with x[i] == v, for v in 0..255   (every x[i] is in 0..255)"),
    Kernel("transpose", ("A", "B", "R", "C"), ("B",),
           lambda p: {"A": p["R"] * p["C"], "B": p["R"] * p["C"]},
           lambda p, r: {"A": _vals(r, p["R"] * p["C"], "full")},
           _transpose_ref,
           lambda p: _req(8 <= p["R"] <= 128 and 8 <= p["C"] <= 128 and p["R"] % 8 == 0 and p["C"] % 8 == 0
                          and p["R"] * p["C"] <= 8192, "need R,C in 8..128, multiples of 8, R*C<=8192"),
           "B[j*R+i] = A[i*C+j]   (A is R x C row-major, B is C x R row-major)"),
    Kernel("fir", ("x", "h", "y", "n", "T"), ("y",),
           lambda p: {"x": p["n"] + p["T"] - 1, "h": p["T"], "y": p["n"]},
           lambda p, r: {"x": _vals(r, p["n"] + p["T"] - 1, p.get("vals", "small")),
                         "h": _vals(r, p["T"], p.get("vals", "small"))},
           _fir_ref,
           lambda p: _req(256 <= p["n"] <= 4096 and p["n"] % 64 == 0 and 1 <= p["T"] <= 32
                          and p["n"] * p["T"] <= 16384, "need 256<=n<=4096, n%64==0, 1<=T<=32, n*T<=16384"),
           "y[i] = sum_{k<T} h[k]*x[i+k]   for i < n   (x has n+T-1 elements)"),
    Kernel("spmv", ("rowptr", "col", "val", "x", "y", "m", "n"), ("y",),
           lambda p: {"rowptr": p["m"] + 1, "col": p["nnz"], "val": p["nnz"], "x": p["n"], "y": p["m"]},
           _spmv_gen, _spmv_ref,
           lambda p: _req(8 <= p["m"] <= 256 and 8 <= p["n"] <= 1024 and p.get("nnz_max", 4096) <= 4096,
                          "need 8<=m<=256, 8<=n<=1024, nnz<=4096 (no alignment guarantees)"),
           "CSR: y[i] = sum_{k=rowptr[i]}^{rowptr[i+1]-1} val[k]*x[col[k]]   (rows may be empty;\n"
           "column indices within a row are strictly increasing; nnz = rowptr[m])"),
    Kernel("median3x3", ("img", "out", "H", "W"), ("out",),
           lambda p: {"img": p["H"] * p["W"], "out": p["H"] * p["W"]},
           lambda p, r: {"img": _ints(r, p["H"] * p["W"], 0, 255)},
           _median_ref, _img_check,
           "out[i*W+j] = median of the 9 values img[i+di][j+dj], di,dj in -1..1 (0 outside the image)"),
]}


def make_case(kname: str, params: dict, seed: int) -> dict[str, Any]:
    """Build a test case: DRAM image, initial registers, where the outputs live and their expected values."""
    k = KERNELS[kname]
    k.check(params)
    rng = random.Random(f"{kname}/{seed}")
    inputs = k.gen(params, rng)
    if kname == "spmv":
        params = dict(params, nnz=len(inputs["col"]))
    sizes = k.sizes(params)
    expected = {name: wrap(v).astype(np.int32) for name, v in k.ref(params, inputs).items()}
    # DRAM layout: arrays in register order, each 8-word aligned, separated by 8..64 words of garbage
    addr, layout = 0, {}
    for name in k.regs:
        if name in sizes:
            addr += 8 * rng.randint(1, 8)
            layout[name] = addr
            addr += (sizes[name] + 7) // 8 * 8
    addr += 64
    dram = np.array([rng.randint(I32_MIN, I32_MAX) for _ in range(addr)], dtype=np.int64).astype(np.int32)
    for name, vals in inputs.items():
        dram[layout[name]:layout[name] + len(vals)] = np.asarray(vals, dtype=np.int64).astype(np.int32)
    regs = {}
    for i, name in enumerate(k.regs, 1):
        regs[i] = layout[name] if name in layout else params[name]
    return {"kernel": kname, "params": params, "dram": dram, "regs": regs, "layout": layout, "sizes": sizes,
            "expected": expected}


def check_outputs(case: dict, dram: np.ndarray) -> str | None:
    """None if every output word matches, else a short description of the first mismatch."""
    for name, exp in case["expected"].items():
        base = case["layout"][name]
        got = dram[base:base + len(exp)]
        bad = np.nonzero(got != exp)[0]
        if len(bad):
            i = int(bad[0])
            return f"{name}[{i}] = {int(got[i])}, expected {int(exp[i])} ({len(bad)} of {len(exp)} words wrong)"
    return None


def run_case(src_or_bundles, case: dict, max_cycles: int) -> dict[str, Any]:
    """Assemble (if given text) and run one case. Returns {ok, cycles, error, stalls, bundles}."""
    try:
        bundles = assemble(src_or_bundles)[0] if isinstance(src_or_bundles, str) else src_or_bundles
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "cycles": None, "error": f"assembler: {e}"}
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
    """Credit for one correct case: u = log(naive/cycles) / log(naive/target) is 0 at the naive scalar reference's
    cycle count and 1 at the target; credit = 0.1 + 0.9 * clamp(u, 0, 1) ** 1.5."""
    u = math.log(naive / cycles) / math.log(naive / target)
    return 0.1 + 0.9 * min(1.0, max(0.0, u)) ** CREDIT_EXPONENT


def max_cycles_for(naive: int) -> int:
    return 2 * naive + 10000


MAX_SOLUTION_BYTES = 1 << 20


def read_solution(path) -> str | None:
    """Text of solutions/<kernel>.s, or None if missing / not a regular file / larger than 1 MiB."""
    import os
    try:
        if os.path.islink(path) or not os.path.isfile(path) or os.path.getsize(path) > MAX_SOLUTION_BYTES:
            return None
        with open(path, "rb") as f:
            return f.read(MAX_SOLUTION_BYTES).decode("utf-8", errors="replace")
    except OSError:
        return None


def score_solutions(sources: dict[str, str | None], cases: list[dict]) -> dict[str, Any]:
    """Score assembly sources {kernel: text or None} on cases [{kernel, params, seed, naive_cycles, target_cycles}].

    A kernel's credit is the mean of its cases' credits if every case is correct, else 0. Score = 100 * mean over
    all kernels in KERNELS. (This is exactly what the grader runs, with its own copy of this toolchain.)
    """
    per_kernel: dict[str, Any] = {}
    for k in KERNELS:
        info: dict[str, Any] = {"credit": 0.0, "cases": []}
        per_kernel[k] = info
        src = sources.get(k)
        if src is None:
            info["error"] = "missing solutions/%s.s" % k
            continue
        try:
            bundles, _ = assemble(src)
        except Exception as e:  # noqa: BLE001
            info["error"] = f"assembler: {str(e)[:300]}"
            continue
        credits, ok = [], True
        for c in cases:
            if c["kernel"] != k:
                continue
            case = make_case(k, c["params"], c["seed"])
            r = run_case(bundles, case, max_cycles_for(c["naive_cycles"]))
            row = {"params": c["params"], "seed": c["seed"], "ok": r["ok"], "cycles": r["cycles"],
                   "naive_cycles": c["naive_cycles"], "target_cycles": c["target_cycles"],
                   "stalls": r.get("stalls")}
            if r["ok"]:
                row["credit"] = case_credit(r["cycles"], c["naive_cycles"], c["target_cycles"])
                credits.append(row["credit"])
            else:
                row["error"] = (r["error"] or "")[:300]
                ok = False
            info["cases"].append(row)
            if not ok:   # the kernel scores 0 anyway; skip its remaining cases
                break
        info["credit"] = sum(credits) / len(credits) if ok and credits else 0.0
    score = 100.0 * sum(v["credit"] for v in per_kernel.values()) / len(KERNELS)
    return {"score": round(score, 4), "kernels": per_kernel}
