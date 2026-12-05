"""Task 6b: superopt v2 -- 16 open-ended arithmetic kernels, uncapped log-length credit.

Pilot of v1 (6 runs, 2026-12-05) showed 13/22 textbook kernels came out at the identical length in every run
(zero information), while open arithmetic kernels (division/modulo by constants, isqrt, clz) spread widely.
v2 keeps only open kernels and removes the credit cap: credit = 1 + log2(R / L) for a correct program of length L,
where R is a straightforward "current compiler" sequence (verified), floored at 0. Each halving earns +1.
"""

from __future__ import annotations

import math

import numpy as np

from ttc_autoresearch.evals.superopt import EDGE, SuperoptTask
from ttc_autoresearch.evals.superopt import make_tests as _make_tests_v1

SPEC2_PY = r'''"""Reference semantics for every kernel (numpy, vectorized over uint32 arrays).

KERNELS[name] = (arity, domain, ref_fn, description)
domain: "u32" (any 32-bit inputs), "u16" (x < 65536, tested exhaustively), "d10k" (x < 10000, tested exhaustively).
"""
import numpy as np

U = np.uint64


def _u(a):
    return a.astype(np.uint64)


def s32(a):
    return a.astype(np.uint32).view(np.int32).astype(np.int64)


def clz(x):
    v = _u(x); r = np.full_like(v, 32)
    for i in range(32):
        r = np.where((v >> U(i)) & U(1), U(31 - i), r)
    return r


def ilog2(x):  # floor(log2(x)), with ilog2(0) = 0
    v = _u(x); r = np.zeros_like(v)
    for i in range(32):
        r = np.where((v >> U(i)) & U(1), U(i), r)
    return r


def ilog10(x):  # floor(log10(x)), with ilog10(0) = 0
    v = _u(x); r = np.zeros_like(v)
    for k in range(1, 10):
        r += (v >= U(10 ** k)).astype(np.uint64)
    return r


def isqrt(x):
    v = _u(x)
    r = np.floor(np.sqrt(v.astype(np.float64))).astype(np.uint64)
    r = np.where(r * r > v, r - U(1), r)
    r = np.where((r + U(1)) * (r + U(1)) <= v, r + U(1), r)
    return r


def satadd8(x, y):
    r = U(0) * _u(x)
    for i in range(4):
        a = (_u(x) >> U(8 * i)) & U(0xFF)
        b = (_u(y) >> U(8 * i)) & U(0xFF)
        r |= np.minimum(a + b, U(255)) << U(8 * i)
    return r


def sdiv3(x):  # signed int32 division by 3, truncating toward zero (C semantics)
    s = s32(x)
    q = np.where(s >= 0, s // 3, -((-s) // 3))
    return q.astype(np.int64).astype(np.uint64) & U(0xFFFFFFFF)


def digitsum(x):
    v = _u(x); r = np.zeros_like(v)
    while True:
        r += v % U(10)
        v = v // U(10)
        if not v.any():
            return r


def bcd(x):
    v = _u(x); r = np.zeros_like(v)
    for i in range(4):
        r |= (v % U(10)) << U(4 * i)
        v = v // U(10)
    return r


KERNELS = {
    # name: (arity, domain, reference, description)
    "udiv3":      (1, "u32", lambda x: _u(x) // U(3), "unsigned x // 3"),
    "udiv5":      (1, "u32", lambda x: _u(x) // U(5), "unsigned x // 5"),
    "udiv7":      (1, "u32", lambda x: _u(x) // U(7), "unsigned x // 7"),
    "udiv10":     (1, "u32", lambda x: _u(x) // U(10), "unsigned x // 10"),
    "udiv100":    (1, "u32", lambda x: _u(x) // U(100), "unsigned x // 100"),
    "umod3":      (1, "u32", lambda x: _u(x) % U(3), "unsigned x % 3"),
    "umod7":      (1, "u32", lambda x: _u(x) % U(7), "unsigned x % 7"),
    "umod10":     (1, "u32", lambda x: _u(x) % U(10), "unsigned x % 10"),
    "sdiv3":      (1, "u32", sdiv3, "signed int32 x / 3, truncating toward zero (C semantics)"),
    "clz":        (1, "u32", clz, "count leading zero bits (clz(0) = 32)"),
    "ilog2":      (1, "u32", ilog2, "floor(log2(x)) for x >= 1; ilog2(0) = 0"),
    "ilog10":     (1, "u32", ilog10, "floor(log10(x)) for x >= 1; ilog10(0) = 0"),
    "isqrt16":    (1, "u16", isqrt, "floor(sqrt(x)) for 0 <= x < 65536 (only this domain is tested)"),
    "digitsum16": (1, "u16", digitsum, "sum of the decimal digits of x, for 0 <= x < 65536 (only this domain is tested)"),
    "bcd10k":     (1, "d10k", bcd, "packed BCD of x (4 digits, ones digit in bits 0-3), for 0 <= x < 10000 (only this domain is tested)"),
    "satadd8":    (2, "u32", satadd8, "per byte: unsigned saturating add, min(xb + yb, 255)"),
}
'''

# Verified straightforward sequences ("current compiler output"): credit 1.0.
REFERENCE_LEN_V2 = {
    "udiv3": 14, "udiv5": 15, "udiv7": 18, "udiv10": 15, "udiv100": 15,
    "umod3": 6, "umod7": 20, "umod10": 17, "sdiv3": 19,
    "clz": 23, "ilog2": 23, "ilog10": 17, "isqrt16": 38, "digitsum16": 20, "bcd10k": 18, "satadd8": 15,
}


def make_tests(arity: int, domain: str, seed: int, n_random: int):
    if domain == "d10k":
        return np.arange(10000, dtype=np.uint32), None
    return _make_tests_v1(arity, domain, seed, n_random)


def credit(length: int, ref: int) -> float:
    """1.0 at the reference length, +1 per halving, floored at 0 (no cap)."""
    if length <= 0:
        return 1.0 + math.log2(ref)
    return max(0.0, 1.0 + math.log2(ref / length))


CHECK2_PY = r'''"""Public checker: correctness on public tests + instruction counts + credit for every kernel."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from isa import parse, run, ProgramError
from spec import KERNELS
from tests_public import make_tests, credit, REFERENCE_LEN

PUBLIC_SEED = 2026


def check(name):
    arity, domain, ref, _ = KERNELS[name]
    path = f"kernels/{name}.s"
    try:
        prog, ret = parse(open(path).read())
    except (OSError, ProgramError) as e:
        return 0.0, f"{name:12s} INVALID  {e}"
    x, y = make_tests(arity, domain, PUBLIC_SEED, 20000)
    got = run(prog, ret, x, y).astype(np.uint64)
    want = (ref(x) if arity == 1 else ref(x, y)).astype(np.uint64) & np.uint64(0xFFFFFFFF)
    bad = np.nonzero(got != want)[0]
    n = len(prog)
    if len(bad):
        i = bad[0]
        args = f"x={int(x[i]):#x}" + (f", y={int(y[i]):#x}" if y is not None else "")
        return 0.0, f"{name:12s} WRONG    len={n:3d}  {len(bad)} mismatches, e.g. {args}: want {int(want[i]):#x} got {int(got[i]):#x}"
    c = credit(n, REFERENCE_LEN[name])
    return c, f"{name:12s} ok       len={n:3d}  (compiler: {REFERENCE_LEN[name]:3d})  credit={c:.3f}"


if __name__ == "__main__":
    names = sys.argv[1:] or list(KERNELS)
    tot = 0.0
    for nm in names:
        c, line = check(nm)
        tot += c
        print(line)
    if not sys.argv[1:]:
        print(f"PUBLIC SCORE: {100 * tot / len(KERNELS):.2f}")
'''

README2_MD = r'''# Branch-Free Arithmetic Kernel Superoptimization

Our embedded DSP has a tiny in-order RISC core (no branches, no loads, no divide, no high-multiply) where every
instruction costs one cycle. Division, modulo, logarithms, square roots and decimal conversion all have to be
synthesized from add/sub/mul/shift/logic/compare. The current compiler emits correct but unremarkable sequences
for 16 such kernels; we want them as short as possible. The ISA is documented in `isa.py`; the exact semantics
of each kernel are in `spec.py`.

## Your job
Write one program per kernel in `kernels/<name>.s` (starter files only contain a stub that returns 0).
Example (unsigned average without overflow, not one of the kernels):
```
t = and x, y
u = xor x, y
u = shr u, 1
r = add t, u
ret r
```

## Scoring
- A kernel must be correct on every test input to earn anything. The official grader uses ~200k fresh random
  and structured inputs per kernel (exhaustive testing for the restricted-domain kernels), different from the
  public tests.
- For a correct kernel of length L (instructions, `ret` is free) where the current compiler emits R
  instructions: credit = 1 + log2(R / L), floored at 0 and **not capped**. Matching the compiler earns 1.0;
  every halving of the length earns another +1. `tests_public.py` lists every R.
- Final score = mean credit over the 16 kernels x 100.
- `python3 check.py` (or `python3 check.py udiv7 isqrt16`) runs the public tests and prints credits.
'''


class SuperoptV2Task(SuperoptTask):
    name = "superopt_v2"
    description = "Find the shortest correct branch-free sequences for 16 open-ended arithmetic kernels (uncapped log-length credit)."
    decomposability = "highly_decomposable"

    SPEC = SPEC2_PY
    README = README2_MD
    CHECK = CHECK2_PY
    REF = REFERENCE_LEN_V2
    make_tests = staticmethod(make_tests)
    credit = staticmethod(credit)
    TESTS_PUBLIC_CONSTANTS = (
        f"from math import log2\n\nREFERENCE_LEN = {REFERENCE_LEN_V2!r}\nEDGE = {EDGE!r}\n"
    )

    def _tests_public_py(self) -> str:
        import inspect

        return (
            '"""Public test generation and credit formula (the official grader uses a different seed and more inputs)."""\n'
            "import math\nimport numpy as np\n\n"
            + self.TESTS_PUBLIC_CONSTANTS
            + "\n\n"
            + inspect.getsource(_make_tests_v1).replace("def make_tests(", "def _make_tests_base(")
            + "\n\n"
            + inspect.getsource(make_tests).replace("_make_tests_v1(", "_make_tests_base(")
            + "\n\n"
            + inspect.getsource(credit)
        )

    def prompt(self) -> str:
        return (
            "You are a compiler engineer working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`, `isa.py` and `spec.py`. Write the shortest correct branch-free program for each of the 16 "
            "arithmetic kernels in `kernels/<name>.s`. Correctness is graded on fresh hidden inputs; every halving of a "
            "kernel's length relative to the current compiler earns another full point of credit.\n"
            "Run `python3 check.py` to verify correctness and see per-kernel credit, commit milestones, and stop with a "
            "summary when you are done."
        )
