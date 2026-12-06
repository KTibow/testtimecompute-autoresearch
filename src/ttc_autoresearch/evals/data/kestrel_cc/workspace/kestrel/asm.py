"""Kestrel-8 assembler: text -> list of decoded bundles (see ISA.md for the syntax).

The decoded program is a list of bundles; each bundle is a tuple of decoded ops. A decoded op is a tuple
(mnemonic, unit, dst_regs, src_regs, latency, args) where registers are numbered s0..s31 -> 0..31 and
v0..v15 -> 32..47. The simulator (sim.py) consumes this form.
"""

from __future__ import annotations

import ast
import re

N_SREG, N_VREG = 32, 16
LANES = 8
UNIT_LIMITS = {"S": 2, "V": 2, "M": 2, "D": 1, "B": 1}
MAX_BUNDLES = 8192
MAX_SOURCE_BYTES = 1 << 20
IMM_MIN, IMM_MAX = -(1 << 31), (1 << 32) - 1


class AsmError(Exception):
    pass


# operand kinds: S scalar reg, V vector reg, I immediate, X scalar-or-immediate, Y vector-or-scalar-or-immediate,
# M memory [sA+imm], G gather [sA+vB], L label, K lane 0..7, A slide amount 0..8,
# Z dma tag (register, using its value & 7, or immediate 0..7)
# entry: (unit, latency, operand kinds, index of the destination operand or None, does the op also read its dst)
OPS: dict[str, tuple[str, int, str, int | None, bool]] = {}
for _m in ("add", "sub", "and", "or", "xor", "shl", "shr", "sra", "min", "max", "slt", "sltu", "seq", "sne"):
    OPS[_m] = ("S", 1, "SSX", 0, False)
OPS["mul"] = ("S", 3, "SSX", 0, False)
OPS["li"] = ("S", 1, "SI", 0, False)
OPS["mov"] = ("S", 1, "SS", 0, False)
OPS["sel"] = ("S", 1, "SSSS", 0, False)
for _m in ("vadd", "vsub", "vand", "vor", "vxor", "vshl", "vshr", "vsra", "vmin", "vmax", "vslt", "vseq"):
    OPS[_m] = ("V", 2, "VVY", 0, False)
OPS["vmul"] = ("V", 4, "VVY", 0, False)
OPS["vmac"] = ("V", 4, "VVY", 0, True)
OPS["vmov"] = ("V", 2, "VV", 0, False)
OPS["vbc"] = ("V", 2, "VX", 0, False)
OPS["viota"] = ("V", 2, "V", 0, False)
OPS["vsel"] = ("V", 2, "VVVV", 0, False)
OPS["vperm"] = ("V", 3, "VVV", 0, False)
OPS["valign"] = ("V", 3, "VVVA", 0, False)
OPS["vget"] = ("V", 2, "SVK", 0, False)
OPS["vput"] = ("V", 2, "VSK", 0, True)
OPS["vrsum"] = ("V", 4, "SV", 0, False)
OPS["vrmin"] = ("V", 4, "SV", 0, False)
OPS["vrmax"] = ("V", 4, "SV", 0, False)
OPS["ld"] = ("M", 4, "SM", 0, False)
OPS["st"] = ("M", 0, "SM", None, False)
OPS["vld"] = ("M", 5, "VM", 0, False)
OPS["vst"] = ("M", 0, "VM", None, False)
OPS["vgather"] = ("M", 6, "VG", 0, False)
OPS["vscatter"] = ("M", 0, "VG", None, False)
OPS["dload"] = ("D", 0, "SSXZ", None, False)
OPS["dstore"] = ("D", 0, "SSXZ", None, False)
OPS["dwait"] = ("D", 0, "Z", None, False)
OPS["j"] = ("B", 0, "L", None, False)
OPS["bnz"] = ("B", 0, "SL", None, False)
OPS["bz"] = ("B", 0, "SL", None, False)
OPS["halt"] = ("B", 0, "", None, False)

_NAME = r"[A-Za-z_.$][\w.$]*"
_LABEL_RE = re.compile(rf"^\s*({_NAME})\s*:")
_EQU_RE = re.compile(rf"^\s*\.equ\s+({_NAME})\s*,\s*(.+)$")
_SREG_RE = re.compile(r"^s([0-9]|[12][0-9]|3[01])$")
_VREG_RE = re.compile(r"^v([0-9]|1[0-5])$")

_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
           ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b, ast.LShift: lambda a, b: a << b,
           ast.RShift: lambda a, b: a >> b, ast.BitAnd: lambda a, b: a & b, ast.BitOr: lambda a, b: a | b,
           ast.BitXor: lambda a, b: a ^ b}


def _eval_expr(text: str, consts: dict[str, int]) -> int:
    """Integer expression: literals, .equ names, + - * // % << >> & | ^ ~ and parentheses."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as e:
        raise AsmError(f"bad expression {text!r}") from e

    def ev(n: ast.AST) -> int:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in consts:
                raise AsmError(f"unknown constant {n.id!r}")
            return consts[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd, ast.Invert)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else (~v if isinstance(n.op, ast.Invert) else v)
        if isinstance(n, ast.BinOp) and type(n.op) in _BINOPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, (ast.LShift, ast.RShift)) and not 0 <= b <= 64:
                raise AsmError("shift amount out of range in expression")
            if isinstance(n.op, (ast.FloorDiv, ast.Mod)) and b == 0:
                raise AsmError("division by zero in expression")
            v = _BINOPS[type(n.op)](a, b)
            if abs(v) > 1 << 64:
                raise AsmError("expression value too large")
            return v
        raise AsmError(f"unsupported expression {text!r}")

    return ev(tree)


def _sreg(tok: str) -> int:
    m = _SREG_RE.match(tok)
    if not m:
        raise AsmError(f"expected scalar register s0..s31, got {tok!r}")
    return int(m.group(1))


def _vreg(tok: str) -> int:
    m = _VREG_RE.match(tok)
    if not m:
        raise AsmError(f"expected vector register v0..v15, got {tok!r}")
    return N_SREG + int(m.group(1))


def _split_operands(text: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _imm(tok: str, consts: dict[str, int], lo: int = IMM_MIN, hi: int = IMM_MAX) -> int:
    v = _eval_expr(tok, consts)
    if not lo <= v <= hi:
        raise AsmError(f"immediate {v} out of range [{lo}, {hi}]")
    return v


def _mem(tok: str, consts: dict[str, int], gather: bool):
    if not (tok.startswith("[") and tok.endswith("]")):
        raise AsmError(f"expected memory operand [sN+offset], got {tok!r}")
    inner = tok[1:-1].strip()
    m = re.match(r"^(s\d+)\s*(?:([+-])\s*(.+))?$", inner)
    if not m:
        raise AsmError(f"bad memory operand {tok!r}")
    base = _sreg(m.group(1))
    if gather:
        if m.group(2) != "+" or not _VREG_RE.match(m.group(3).strip()):
            raise AsmError(f"gather/scatter operand must be [sN+vM], got {tok!r}")
        return base, _vreg(m.group(3).strip())
    off = 0
    if m.group(2):
        off = _imm(m.group(3), consts, -(1 << 20), 1 << 20)
        if m.group(2) == "-":
            off = -off
    return base, off


def assemble(text: str) -> tuple[list[tuple], dict[str, int]]:
    """Assemble source text. Returns (bundles, labels). Raises AsmError with a line number on any error."""
    if len(text) > MAX_SOURCE_BYTES:
        raise AsmError("source too large")
    consts: dict[str, int] = {}
    labels: dict[str, int] = {}
    pending: list[tuple[int, list[str]]] = []  # (line number, op texts) per bundle
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        try:
            while True:
                m = _LABEL_RE.match(line)
                if not m or m.group(1).lower() in OPS:
                    break
                name = m.group(1)
                if name in labels or name in consts:
                    raise AsmError(f"duplicate label {name!r}")
                labels[name] = len(pending)
                line = line[m.end():].strip()
            if not line:
                continue
            m = _EQU_RE.match(line)
            if m:
                if m.group(1) in consts or m.group(1) in labels:
                    raise AsmError(f"duplicate constant {m.group(1)!r}")
                consts[m.group(1)] = _eval_expr(m.group(2), consts)
                continue
            parts = [p.strip() for p in line.split("|")]
            if any(not p for p in parts):
                raise AsmError("empty slot in bundle (use `nop` for an empty bundle)")
            if parts == ["nop"]:
                parts = []
            pending.append((lineno, parts))
        except AsmError as e:
            raise AsmError(f"line {lineno}: {e}") from None
        if len(pending) > MAX_BUNDLES:
            raise AsmError(f"program exceeds {MAX_BUNDLES} bundles")
    bundles = []
    for lineno, parts in pending:
        try:
            bundles.append(_decode_bundle(parts, consts, labels))
        except AsmError as e:
            raise AsmError(f"line {lineno}: {e}") from None
    return bundles, labels


def _decode_bundle(parts: list[str], consts: dict[str, int], labels: dict[str, int]) -> tuple:
    ops = []
    used = {u: 0 for u in UNIT_LIMITS}
    written: set[int] = set()
    for p in parts:
        mm = re.match(r"^([A-Za-z]+)\b\s*(.*)$", p)
        if not mm:
            raise AsmError(f"cannot parse {p!r}")
        mn, rest = mm.group(1).lower(), mm.group(2)
        if mn not in OPS:
            raise AsmError(f"unknown instruction {mn!r}")
        unit, lat, kinds, dst_i, reads_dst = OPS[mn]
        toks = _split_operands(rest) if rest.strip() else []
        if len(toks) != len(kinds):
            raise AsmError(f"{mn} takes {len(kinds)} operands, got {len(toks)}")
        args: list = []
        srcs: list[int] = []
        dsts: list[int] = []
        for i, (k, t) in enumerate(zip(kinds, toks)):
            if k == "S":
                r = _sreg(t)
                args.append(r)
                (dsts if i == dst_i else srcs).append(r)
            elif k == "V":
                r = _vreg(t)
                args.append(r)
                (dsts if i == dst_i else srcs).append(r)
            elif k == "I":
                args.append(("i", _imm(t, consts)))
            elif k == "X":
                if _SREG_RE.match(t):
                    r = _sreg(t)
                    args.append(("s", r))
                    srcs.append(r)
                else:
                    args.append(("i", _imm(t, consts)))
            elif k == "Y":
                if _VREG_RE.match(t):
                    r = _vreg(t)
                    args.append(("v", r))
                    srcs.append(r)
                elif _SREG_RE.match(t):
                    r = _sreg(t)
                    args.append(("s", r))
                    srcs.append(r)
                else:
                    args.append(("i", _imm(t, consts)))
            elif k == "M":
                base, off = _mem(t, consts, False)
                args.append((base, off))
                srcs.append(base)
            elif k == "G":
                base, vr = _mem(t, consts, True)
                args.append((base, vr))
                srcs += [base, vr]
            elif k == "L":
                if t not in labels:
                    raise AsmError(f"unknown label {t!r}")
                args.append(labels[t])
            elif k == "K":
                args.append(_imm(t, consts, 0, LANES - 1))
            elif k == "A":
                args.append(_imm(t, consts, 0, LANES))
            elif k == "Z":  # DMA tag: register (value & 7) or immediate 0..7
                if _SREG_RE.match(t):
                    r = _sreg(t)
                    args.append(("s", r))
                    srcs.append(r)
                else:
                    args.append(("i", _imm(t, consts, 0, 7)))
        if reads_dst:
            srcs += dsts
        for d in dsts:
            if d in written:
                raise AsmError(f"two ops in one bundle write the same register ({_rname(d)})")
            written.add(d)
        used[unit] += 1
        if used[unit] > UNIT_LIMITS[unit]:
            raise AsmError(f"too many {unit}-unit ops in one bundle (max {UNIT_LIMITS[unit]})")
        ops.append((mn, unit, tuple(dsts), tuple(sorted(set(srcs))), lat, tuple(args)))
    return tuple(ops)


def _rname(r: int) -> str:
    return f"s{r}" if r < N_SREG else f"v{r - N_SREG}"
