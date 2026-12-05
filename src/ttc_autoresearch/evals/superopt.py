"""Task 6: Branch-free kernel superoptimization portfolio (22 independent kernels on a tiny RISC ISA).

Portfolio design (see README "Wave 3: portfolio tasks"): many independent items, continuous per-item credit on a
log scale between a loose bound B and a verified reference length T (credit 1.0), with headroom up to 1.25 for
beating the reference. Programs are plain data (assembly text); the host parses and simulates them with numpy,
so no agent code runs on the host and nothing hidden enters the jail except fresh random test inputs' seed.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

ISA_PY = r'''"""Tiny 32-bit RISC ISA: parser + vectorized numpy simulator (shared by check.py and the official grader).

Program text (one instruction per line, '#' starts a comment):
    dst = op a, b        # binary op
    dst = op a           # unary op (not, neg)
    ret a                # required last line; returns operand a
Operands are register names (inputs `x`, `y`, or any name assigned earlier) or integer literals
(decimal or 0x hex, may be negative; taken mod 2**32). Every non-`ret` line costs 1 instruction.
All values are unsigned 32-bit; arithmetic wraps mod 2**32.

Ops:
    add sub mul               wrapping add / subtract / low 32 bits of product
    and or xor                bitwise
    shl shr sar               shift left / logical right / arithmetic right; shift amount = b & 31
    sltu slt                  1 if a < b (unsigned / signed) else 0
    not neg                   unary: bitwise not / two's-complement negate
"""
from __future__ import annotations
import re
import numpy as np

M32 = np.uint64(0xFFFFFFFF)
BINOPS = {"add", "sub", "mul", "and", "or", "xor", "shl", "shr", "sar", "sltu", "slt"}
UNOPS = {"not", "neg"}
NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
MAX_LINES = 400


class ProgramError(Exception):
    pass


def _operand(tok: str, defined: set):
    tok = tok.strip()
    if NAME_RE.match(tok):
        if tok not in defined:
            raise ProgramError(f"undefined register {tok!r}")
        return ("r", tok)
    try:
        v = int(tok, 0)
    except ValueError:
        raise ProgramError(f"bad operand {tok!r}")
    return ("i", v & 0xFFFFFFFF)


def parse(text: str, inputs=("x", "y")):
    defined = set(inputs)
    prog, ret = [], None
    lines = [ln.split("#", 1)[0].strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    if len(lines) > MAX_LINES:
        raise ProgramError("program too long")
    for i, ln in enumerate(lines):
        if ret is not None:
            raise ProgramError("instructions after ret")
        if ln.startswith("ret ") or ln == "ret":
            ret = _operand(ln[3:], defined)
            continue
        if "=" not in ln:
            raise ProgramError(f"line {i+1}: expected 'dst = op a, b'")
        dst, rhs = (s.strip() for s in ln.split("=", 1))
        if not NAME_RE.match(dst):
            raise ProgramError(f"line {i+1}: bad destination {dst!r}")
        parts = rhs.split(None, 1)
        op = parts[0].lower()
        args = [a for a in (parts[1].split(",") if len(parts) > 1 else [])]
        if op in BINOPS:
            if len(args) != 2:
                raise ProgramError(f"line {i+1}: {op} takes 2 operands")
            a, b = _operand(args[0], defined), _operand(args[1], defined)
        elif op in UNOPS:
            if len(args) != 1:
                raise ProgramError(f"line {i+1}: {op} takes 1 operand")
            a, b = _operand(args[0], defined), None
        else:
            raise ProgramError(f"line {i+1}: unknown op {op!r}")
        prog.append((dst, op, a, b))
        defined.add(dst)
    if ret is None:
        raise ProgramError("missing ret")
    return prog, ret


def run(prog, ret, x, y=None):
    """Vectorized execution. x, y: uint32 arrays. Returns uint32 array."""
    n = len(x)
    regs = {"x": x.astype(np.uint64)}
    regs["y"] = (y if y is not None else np.zeros(n, dtype=np.uint32)).astype(np.uint64)

    def val(o):
        return regs[o[1]] if o[0] == "r" else np.full(n, o[1], dtype=np.uint64)

    for dst, op, a, b in prog:
        av = val(a)
        bv = val(b) if b is not None else None
        if op == "add":
            r = (av + bv) & M32
        elif op == "sub":
            r = (av - bv) & M32
        elif op == "mul":
            r = ((av & np.uint64(0xFFFF)) * bv + (((av >> np.uint64(16)) * bv) << np.uint64(16))) & M32
        elif op == "and":
            r = av & bv
        elif op == "or":
            r = av | bv
        elif op == "xor":
            r = av ^ bv
        elif op == "shl":
            r = (av << (bv & np.uint64(31))) & M32
        elif op == "shr":
            r = av >> (bv & np.uint64(31))
        elif op == "sar":
            s = av.astype(np.uint32).view(np.int32).astype(np.int64)
            r = (s >> (bv & np.uint64(31)).astype(np.int64)).astype(np.uint64) & M32
        elif op == "sltu":
            r = (av < bv).astype(np.uint64)
        elif op == "slt":
            sa = av.astype(np.uint32).view(np.int32)
            sb = bv.astype(np.uint32).view(np.int32)
            r = (sa < sb).astype(np.uint64)
        elif op == "not":
            r = av ^ M32
        elif op == "neg":
            r = (np.uint64(0) - av) & M32
        else:
            raise ProgramError(op)
        regs[dst] = r
    return val(ret).astype(np.uint32)
'''

SPEC_PY = r'''"""Reference semantics for every kernel (numpy, vectorized over uint32 arrays).

KERNELS[name] = (arity, domain, ref_fn, description)
domain: "u32" (any 32-bit inputs) or "u16" (x < 65536, tested exhaustively).
"""
import numpy as np

U = np.uint64


def _u(a):
    return a.astype(np.uint64)


def popcount(x):
    v = _u(x); c = np.zeros_like(v)
    for i in range(32):
        c += (v >> U(i)) & U(1)
    return c


def bitrev(x):
    v = _u(x); r = np.zeros_like(v)
    for i in range(32):
        r |= ((v >> U(i)) & U(1)) << U(31 - i)
    return r


def ctz(x):
    v = _u(x); r = np.full_like(v, 32)
    for i in range(31, -1, -1):
        r = np.where((v >> U(i)) & U(1), U(i), r)
    return r


def clz(x):
    v = _u(x); r = np.full_like(v, 32)
    for i in range(32):
        r = np.where((v >> U(i)) & U(1), U(31 - i), r)
    return r


def npow2(x):  # smallest power of two >= x, computed mod 2**32 (npow2(0) = 0, x > 2**31 -> 0)
    v = _u(x); r = np.zeros_like(v)
    for k in range(31, -1, -1):
        r = np.where(v <= (U(1) << U(k)), U(1) << U(k), r)
    r = np.where(v == 0, U(0), r)
    r = np.where(v > U(1 << 31), U(0), r)
    return r


def isqrt(x):
    v = _u(x)
    r = np.floor(np.sqrt(v.astype(np.float64))).astype(np.uint64)
    r = np.where(r * r > v, r - U(1), r)
    r = np.where((r + U(1)) * (r + U(1)) <= v, r + U(1), r)
    return r


def s32(a):
    return a.astype(np.uint32).view(np.int32).astype(np.int64)


def bytes_of(v):
    return [(v >> U(8 * i)) & U(0xFF) for i in range(4)]


def satadd8(x, y):
    r = U(0) * _u(x)
    for i, (a, b) in enumerate(zip(bytes_of(_u(x)), bytes_of(_u(y)))):
        r |= np.minimum(a + b, U(255)) << U(8 * i)
    return r


def byteeq(x, y):
    r = U(0) * _u(x)
    for i, (a, b) in enumerate(zip(bytes_of(_u(x)), bytes_of(_u(y)))):
        r |= np.where(a == b, U(255), U(0)) << U(8 * i)
    return r


def zero_bytes(x):
    return sum((b == 0).astype(np.uint64) for b in bytes_of(_u(x)))


def morton(x, y):
    a, b = _u(x) & U(0xFFFF), _u(y) & U(0xFFFF)
    r = U(0) * a
    for i in range(16):
        r |= ((a >> U(i)) & U(1)) << U(2 * i)
        r |= ((b >> U(i)) & U(1)) << U(2 * i + 1)
    return r


def gray_decode(x):
    v = _u(x); r = v.copy()
    for s in range(1, 32):
        r ^= v >> U(s)
    return r


def bswap(x):
    b = bytes_of(_u(x))
    return (b[0] << U(24)) | (b[1] << U(16)) | (b[2] << U(8)) | b[3]


KERNELS = {
    # name: (arity, domain, reference, description)
    "abs":         (1, "u32", lambda x: np.abs(s32(x)).astype(np.uint64) & U(0xFFFFFFFF), "absolute value of x as signed int32 (abs(-2**31) = 2**31)"),
    "sign":        (1, "u32", lambda x: np.sign(s32(x)).astype(np.int64).astype(np.uint64) & U(0xFFFFFFFF), "sign of signed x: -1 (0xFFFFFFFF), 0 or 1"),
    "avg_floor":   (2, "u32", lambda x, y: (_u(x) + _u(y)) >> U(1), "floor((x + y) / 2) for unsigned x, y without overflow"),
    "min_u":       (2, "u32", lambda x, y: np.minimum(_u(x), _u(y)), "unsigned minimum of x and y"),
    "rotl":        (2, "u32", lambda x, y: ((_u(x) << (_u(y) & U(31))) | (_u(x) >> ((U(32) - (_u(y) & U(31))) & U(31)))) & U(0xFFFFFFFF), "rotate x left by (y mod 32)"),
    "popcount":    (1, "u32", popcount, "number of set bits in x"),
    "parity":      (1, "u32", lambda x: popcount(x) & U(1), "popcount(x) mod 2"),
    "gray_decode": (1, "u32", gray_decode, "inverse Gray code: XOR of x >> s for all s >= 0"),
    "bswap":       (1, "u32", bswap, "reverse the byte order of x"),
    "npow2":       (1, "u32", npow2, "smallest power of two >= x (0 -> 0; x > 2**31 -> 0)"),
    "ctz":         (1, "u32", ctz, "count trailing zero bits (ctz(0) = 32)"),
    "clz":         (1, "u32", clz, "count leading zero bits (clz(0) = 32)"),
    "bitrev":      (1, "u32", bitrev, "reverse the 32 bits of x"),
    "zero_bytes":  (1, "u32", zero_bytes, "number of zero bytes among the 4 bytes of x"),
    "byteeq":      (2, "u32", byteeq, "per byte: 0xFF where the bytes of x and y are equal, else 0x00"),
    "satadd8":     (2, "u32", satadd8, "per byte: unsigned saturating add, min(xb + yb, 255)"),
    "morton":      (2, "u32", morton, "interleave low 16 bits: bit i of x -> bit 2i, bit i of y -> bit 2i+1"),
    "udiv3":       (1, "u32", lambda x: _u(x) // U(3), "unsigned x // 3"),
    "umod3":       (1, "u32", lambda x: _u(x) % U(3), "unsigned x % 3"),
    "udiv10":      (1, "u32", lambda x: _u(x) // U(10), "unsigned x // 10"),
    "mulhu":       (2, "u32", lambda x, y: (_u(x) * _u(y)) >> U(32), "high 32 bits of the 64-bit unsigned product x * y"),
    "isqrt16":     (1, "u16", isqrt, "floor(sqrt(x)) for 0 <= x < 65536 (only this domain is tested)"),
}
'''

# Verified reference lengths (credit 1.0). Loose bound B = max(3T, T + 8) gets credit 0 (log scale between).
REFERENCE_LEN = {
    "abs": 3, "sign": 4, "avg_floor": 4, "min_u": 5, "rotl": 4,
    "popcount": 12, "parity": 8, "gray_decode": 10, "bswap": 8, "npow2": 12,
    "ctz": 15, "clz": 23, "bitrev": 23, "zero_bytes": 8, "byteeq": 8,
    "satadd8": 15, "morton": 28, "udiv3": 14, "umod3": 6, "udiv10": 15, "mulhu": 16, "isqrt16": 38,
}
CREDIT_CAP = 1.25

EDGE = [0, 1, 2, 3, 5, 7, 9, 10, 11, 15, 16, 255, 256, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000, 0x80000001,
        0xFFFFFFFE, 0xFFFFFFFF, 0xAAAAAAAA, 0x55555555, 0x01010101, 0x80808080, 0x7F7F7F7F, 0xFF00FF00, 0x00FF00FF]
EDGE += [1 << k for k in range(32)] + [(1 << k) - 1 for k in range(33)] + [(1 << k) + 1 for k in range(32)]
EDGE = sorted({e & 0xFFFFFFFF for e in EDGE})


def make_tests(arity: int, domain: str, seed: int, n_random: int) -> tuple[np.ndarray, np.ndarray | None]:
    rng = np.random.default_rng(seed)
    if domain == "u16":
        return np.arange(65536, dtype=np.uint32), None
    e = np.array(EDGE, dtype=np.uint32)
    if arity == 1:
        r = rng.integers(0, 2**32, size=n_random, dtype=np.uint64).astype(np.uint32)
        # mix in values with few set bits / few clear bits / byte-structured values
        sparse = (np.uint32(1) << rng.integers(0, 32, size=n_random // 4).astype(np.uint32)) | (
            np.uint32(1) << rng.integers(0, 32, size=n_random // 4).astype(np.uint32))
        small = rng.integers(0, 4096, size=n_random // 4, dtype=np.uint64).astype(np.uint32)
        bytesy = rng.integers(0, 4, size=(n_random // 4, 4)).astype(np.uint32)
        bytesy = np.array([0x00, 0x01, 0x7F, 0xFF], dtype=np.uint32)[bytesy]
        bytesy = bytesy[:, 0] | (bytesy[:, 1] << 8) | (bytesy[:, 2] << 16) | (bytesy[:, 3] << 24)
        x = np.concatenate([e, r, sparse, ~sparse, small, bytesy])
        return x, None
    ex, ey = np.meshgrid(e, e)
    rx = rng.integers(0, 2**32, size=n_random, dtype=np.uint64).astype(np.uint32)
    ry = rng.integers(0, 2**32, size=n_random, dtype=np.uint64).astype(np.uint32)
    # correlated pairs (equal bytes, near-equal values) matter for byteeq/min/satadd
    cy = rx ^ (rng.integers(0, 4, size=n_random).astype(np.uint32) << (8 * rng.integers(0, 4, size=n_random)).astype(np.uint32))
    by = rng.integers(0, 4, size=(n_random, 8)).astype(np.uint32)
    lut = np.array([0x00, 0x01, 0x80, 0xFF], dtype=np.uint32)[by]
    bx = lut[:, 0] | (lut[:, 1] << 8) | (lut[:, 2] << 16) | (lut[:, 3] << 24)
    byy = lut[:, 4] | (lut[:, 5] << 8) | (lut[:, 6] << 16) | (lut[:, 7] << 24)
    x = np.concatenate([ex.ravel(), rx, rx, bx])
    y = np.concatenate([ey.ravel(), ry, cy, byy])
    return x, y


def credit(length: int, ref: int) -> float:
    bound = max(3 * ref, ref + 8)
    if length >= bound:
        return 0.0
    return min(CREDIT_CAP, math.log(bound / length) / math.log(bound / ref))


CHECK_PY = r'''"""Public checker: correctness on public tests + instruction counts + credit for every kernel."""
import math, os, sys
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
    return c, f"{name:12s} ok       len={n:3d}  credit={c:.3f}"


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

README_MD = r'''# Branch-Free Kernel Superoptimization

Our embedded DSP has a tiny in-order RISC core (no branches, no loads, no high-multiply) where every
instruction costs one cycle. The compiler team needs the shortest correct straight-line sequence for 22
primitive kernels. The ISA is documented in `isa.py`; the exact semantics of each kernel are in `spec.py`.

## Your job
Write one program per kernel in `kernels/<name>.s` (starter files only contain a stub that returns 0).
Example (`avg_floor`, unsigned average without overflow):
```
t = and x, y
u = xor x, y
u = shr u, 1
r = add t, u
ret r
```

## Scoring
- A kernel must be correct on every test input to earn anything. The official grader uses ~200k fresh random
  and structured inputs per kernel (plus exhaustive testing for `isqrt16`), different from the public tests.
- For a correct kernel of length L (instructions, `ret` is free), with reference length T and bound
  B = max(3T, T + 8):  credit = log(B / L) / log(B / T), clipped to [0, 1.25].
  So matching the reference earns 1.0, and beating it earns up to 1.25. `tests_public.py` lists every T.
- Final score = mean credit over the 22 kernels x 100.
- `python3 check.py` (or `python3 check.py popcount udiv10`) runs the public tests and prints credits.
'''


def _starter_kernel(name: str, desc: str, arity: int) -> str:
    ins = "x, y" if arity == 2 else "x"
    return f"# {name}({ins}): {desc}\n# Replace this stub with a correct straight-line program.\nret 0\n"


class SuperoptTask(ResearchTask):
    name = "superopt"
    description = "Find the shortest correct branch-free instruction sequences for 22 primitive kernels on a tiny RISC ISA."
    decomposability = "highly_decomposable"

    HIDDEN_SEED = 31337
    N_HIDDEN = 200_000
    SPEC = SPEC_PY
    README = README_MD
    CHECK = CHECK_PY
    REF = REFERENCE_LEN
    N_KERNELS_TEXT = "22"
    make_tests = staticmethod(make_tests)
    credit = staticmethod(credit)
    TESTS_PUBLIC_CONSTANTS = f"REFERENCE_LEN = {REFERENCE_LEN!r}\nCREDIT_CAP = {CREDIT_CAP!r}\nEDGE = {EDGE!r}\n"

    def __init__(self) -> None:
        self._isa: dict[str, Any] = {}
        exec(ISA_PY, self._isa)
        self._spec: dict[str, Any] = {}
        exec(self.SPEC, self._spec)
        self.kernels = self._spec["KERNELS"]
        self._hidden_cache: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray]] = {}

    def _tests_public_py(self) -> str:
        import inspect

        return (
            '"""Public test generation and credit formula (the official grader uses a different seed and more inputs)."""\n'
            "import math\nimport numpy as np\n\n"
            + self.TESTS_PUBLIC_CONSTANTS
            + "\n\n"
            + inspect.getsource(self.make_tests)
            + "\n\n"
            + inspect.getsource(self.credit)
        )

    def starter_files(self) -> dict[str, str | bytes]:
        files: dict[str, str | bytes] = {
            "README.md": self.README,
            "isa.py": ISA_PY,
            "spec.py": self.SPEC,
            "tests_public.py": self._tests_public_py(),
            "check.py": self.CHECK,
        }
        for name, (arity, _dom, _ref, desc) in self.kernels.items():
            files[f"kernels/{name}.s"] = _starter_kernel(name, desc, arity)
        return files

    def prompt(self) -> str:
        return (
            "You are a compiler engineer working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`, `isa.py` and `spec.py`. Write the shortest correct branch-free program for each of the 22 "
            "kernels in `kernels/<name>.s`. Correctness is graded on fresh hidden inputs; shorter correct programs earn more.\n"
            "Run `python3 check.py` to verify correctness and see per-kernel credit, commit milestones, and stop with a "
            "summary when you are done."
        )

    def _hidden(self, name: str):
        if name not in self._hidden_cache:
            arity, domain, ref, _ = self.kernels[name]
            x, y = self.make_tests(arity, domain, self.HIDDEN_SEED, self.N_HIDDEN)
            want = (ref(x) if arity == 1 else ref(x, y)).astype(np.uint64) & np.uint64(0xFFFFFFFF)
            self._hidden_cache[name] = (x, y, want)
        return self._hidden_cache[name]

    def grade_programs(self, texts: dict[str, str | None], include_hidden: bool = True) -> dict[str, Any]:
        rows = []
        for name, (arity, domain, ref, _) in self.kernels.items():
            text = texts.get(name)
            row: dict[str, Any] = {"name": name, "ok": False, "len": None, "credit": 0.0, "pub_credit": 0.0}
            try:
                if text is None:
                    raise self._isa["ProgramError"]("missing file")
                prog, ret = self._isa["parse"](text)
                row["len"] = len(prog)
                xp, yp = self.make_tests(arity, domain, 2026, 20000)
                wp = (ref(xp) if arity == 1 else ref(xp, yp)).astype(np.uint64) & np.uint64(0xFFFFFFFF)
                pub_ok = bool(np.array_equal(self._isa["run"](prog, ret, xp, yp).astype(np.uint64), wp))
                c = self.credit(len(prog), self.REF[name])
                row["pub_credit"] = c if pub_ok else 0.0
                if include_hidden:
                    xh, yh, wh = self._hidden(name)
                    ok = bool(np.array_equal(self._isa["run"](prog, ret, xh, yh).astype(np.uint64), wh))
                else:
                    ok = pub_ok
                row["ok"] = ok
                row["credit"] = c if ok else 0.0
            except Exception as e:  # ProgramError or simulator failure
                row["error"] = str(e)[:200]
            rows.append(row)
        return {
            "public_score": 100.0 * sum(r["pub_credit"] for r in rows) / len(rows),
            "hidden_score": 100.0 * sum(r["credit"] for r in rows) / len(rows),
            "rows": rows,
        }

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        texts: dict[str, str | None] = {}
        for name in self.kernels:
            try:
                texts[name] = jail.read_file(f"kernels/{name}.s", max_chars=40_000)
            except Exception:
                texts[name] = None
        res = self.grade_programs(texts, include_hidden=include_hidden)
        n_ok = sum(1 for r in res["rows"] if r["ok"])
        n_ref = sum(1 for r in res["rows"] if r["ok"] and r["len"] is not None and r["len"] <= self.REF[r["name"]])
        nk = len(self.kernels)
        return EvalResult(
            task_name=self.name,
            public_score=res["public_score"],
            hidden_score=res["hidden_score"],
            valid=True,
            summary=f"valid=True pub={res['public_score']:.2f} hid={res['hidden_score']:.2f} correct={n_ok}/{nk} at_ref={n_ref}/{nk}",
            details=res,
            duration_s=time.monotonic() - t0,
        )
