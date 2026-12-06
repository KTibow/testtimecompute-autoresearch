"""Hidden hardware for the silicon_isa task: a seeded, undocumented NPU (ISA encoding, semantics, timing) + simulator.

HOST-ONLY. Nothing in this module may be copied into a workspace: the agent only ever reaches the simulator through
the host-side service (silicon_isa.NpuService) and sees program bytes, outputs, cycle and stall counters.

Machine (all randomised from the seed unless stated):
  * 32-bit little-endian instruction words, Harvard: program memory <= 4096 words, execution starts at word 0.
  * Logical fields OP(6) D(5) A(5) T(16); the four chunks appear in a seeded order inside the word. I-format ops use
    T as a signed imm16; R-format ops split T into B(5) S(5) Z(6) (seeded order), Z must be zero, S is a sub-opcode.
  * 19 primary opcodes at seeded positions among 64; ALU (12) and VALU (7) sub-opcodes at seeded positions among 32.
    Register fields must be < NS (scalar, 12 or 16) / < NV (vector, 6 or 8); unused fields must be zero.
  * Data memory: 16384 int32 words, NB banks (addr % NB). Scalar LD/ST and the strided vector load VLDS go through the
    banked port: an access keeps its bank busy for BANK_BUSY cycles (same-bank lanes of one VLDS serialise). Aligned
    VLD/VST use a wide row port (no bank effects) but fault on addresses not divisible by VL.
  * Scalar: 32-bit two's-complement wrap. Vector: VL lanes (4 or 8) of 24 bits, either wrapping or saturating (seeded).
  * Timing: in-order single issue; an instruction waits for its source registers (RAW stall), occupies the issue slot
    for 1 cycle (+ bank serialisation), its result is ready LAT cycles after issue. Taken branches cost BR_PENALTY
    extra cycles, except DBNZ (zero-overhead loop branch).
Hidden high-leverage instructions (absent from the shipped example): DBNZ, VMAC (vector multiply-accumulate), VLDS
(strided/unaligned vector gather), VRED (horizontal lane sum), RQ (fused shift + ReLU + saturate to [0, 255]).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any

MEM_WORDS = 16384
MAX_PROGRAM_WORDS = 4096

# kinds (the decoder maps the seeded opcode numbers to these)
(K_LI, K_ADDI, K_LD, K_ST, K_BNE, K_BEQ, K_BLT, K_DBNZ, K_VLD, K_VST, K_RQ,
 K_ALU, K_VALU, K_VMAC, K_VLDS, K_VBC, K_VRED, K_HALT, K_NOP) = range(19)
K_TRAP = 99
PRIMARY = ["LI", "ADDI", "LD", "ST", "BNE", "BEQ", "BLT", "DBNZ", "VLD", "VST", "RQ",
           "ALU", "VALU", "VMAC", "VLDS", "VBC", "VRED", "HALT", "NOP"]
I_FORMAT = {"LI", "ADDI", "LD", "ST", "BNE", "BEQ", "BLT", "DBNZ", "VLD", "VST", "RQ"}
ALU_OPS = ["ADD", "SUB", "MUL", "AND", "OR", "XOR", "SHL", "SRA", "SRL", "MIN", "MAX", "SLT"]
VALU_OPS = ["VADD", "VSUB", "VMUL", "VMIN", "VMAX", "VSRA", "VAND"]
FIELD_W = {"OP": 6, "D": 5, "A": 5, "T": 16, "B": 5, "S": 5, "Z": 6}

TRAP_ILLEGAL_OP, TRAP_ILLEGAL_OPERAND = "ILLEGAL_OP", "ILLEGAL_OPERAND"


@dataclass(frozen=True)
class Isa:
    seed: str
    order: tuple[str, ...]           # OP/D/A/T chunks, most significant first
    torder: tuple[str, ...]          # B/S/Z inside T, most significant first
    opcode: dict[str, int]           # mnemonic -> 6-bit primary opcode
    alu: dict[str, int]              # ALU sub-op -> 5-bit code
    valu: dict[str, int]
    ns: int
    nv: int
    vl: int
    nb: int
    vec_saturate: bool
    bank_busy: int
    br_penalty: int
    lat: dict[str, int] = field(default_factory=dict)

    # ---- field positions -----------------------------------------------------------------------------------------
    def shifts(self) -> dict[str, int]:
        out, pos = {}, 32
        for f in self.order:
            pos -= FIELD_W[f]
            out[f] = pos
        tpos = out["T"] + 16
        for f in self.torder:
            tpos -= FIELD_W[f]
            out[f] = tpos
        return out

    def summary(self) -> dict[str, Any]:
        return {"order": self.order, "torder": self.torder, "ns": self.ns, "nv": self.nv, "vl": self.vl,
                "nb": self.nb, "vec_saturate": self.vec_saturate, "bank_busy": self.bank_busy,
                "br_penalty": self.br_penalty, "lat": self.lat}


def make_isa(seed: str) -> Isa:
    r = random.Random(f"silicon-isa/v1/{seed}")
    order = ["OP", "D", "A", "T"]
    r.shuffle(order)
    torder = ["B", "S", "Z"]
    r.shuffle(torder)
    ops = r.sample(range(64), len(PRIMARY))
    alu = r.sample(range(32), len(ALU_OPS))
    valu = r.sample(range(32), len(VALU_OPS))
    vl = r.choice([4, 8])
    lat = {"MUL": r.choice([3, 4]), "LD": r.choice([2, 3]), "RQ": 2, "VLD": r.choice([3, 4]), "VALU": 2,
           "VMUL": r.choice([3, 4]), "VMAC": r.choice([4, 5]), "VBC": 2, "VRED": r.choice([3, 4])}
    return Isa(seed=seed, order=tuple(order), torder=tuple(torder), opcode=dict(zip(PRIMARY, ops)),
               alu=dict(zip(ALU_OPS, alu)), valu=dict(zip(VALU_OPS, valu)), ns=r.choice([12, 16]),
               nv=r.choice([6, 8]), vl=vl, nb=r.choice([vl // 2, vl]), vec_saturate=r.random() < 0.5,
               bank_busy=r.choice([2, 3]), br_penalty=r.choice([2, 3]), lat=lat)


# ---- assembler (host-side generators only) ---------------------------------------------------------------------------
def encode(isa: Isa, op: str, d: int = 0, a: int = 0, b: int = 0, imm: int = 0, sub: str | None = None) -> int:
    sh = isa.shifts()
    w = isa.opcode[op] << sh["OP"] | (d & 31) << sh["D"] | (a & 31) << sh["A"]
    if op in I_FORMAT:
        if not -32768 <= imm <= 32767:
            raise ValueError(f"imm out of range: {imm}")
        w |= (imm & 0xFFFF) << sh["T"]
    else:
        s = 0
        if op == "ALU":
            s = isa.alu[sub]  # type: ignore[index]
        elif op == "VALU":
            s = isa.valu[sub]  # type: ignore[index]
        w |= (b & 31) << sh["B"] | s << sh["S"]
    return w


def to_bytes(words: list[int]) -> bytes:
    return b"".join((w & 0xFFFFFFFF).to_bytes(4, "little") for w in words)


def from_bytes(data: bytes) -> list[int]:
    if len(data) % 4:
        raise ValueError("program length must be a multiple of 4 bytes")
    return [int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)]


# ---- decoder ----------------------------------------------------------------------------------------------------------
def decode(isa: Isa, words: list[int]) -> list[tuple]:
    sh = isa.shifts()
    kind_of = {v: PRIMARY.index(k) for k, v in isa.opcode.items()}
    alu_of = {v: ALU_OPS.index(k) for k, v in isa.alu.items()}
    valu_of = {v: VALU_OPS.index(k) for k, v in isa.valu.items()}
    ns, nv = isa.ns, isa.nv
    out: list[tuple] = []
    for w in words:
        opv = (w >> sh["OP"]) & 63
        d = (w >> sh["D"]) & 31
        a = (w >> sh["A"]) & 31
        k = kind_of.get(opv)
        if k is None:
            out.append((K_TRAP, TRAP_ILLEGAL_OP))
            continue
        name = PRIMARY[k]
        if name in I_FORMAT:
            t = (w >> sh["T"]) & 0xFFFF
            imm = t - 0x10000 if t & 0x8000 else t
            if name == "LI":
                ok = d < ns and a == 0
            elif name == "DBNZ":
                ok = d < ns and a == 0
            elif name in ("VLD", "VST"):
                ok = d < nv and a < ns
            elif name == "RQ":
                ok = d < ns and a < ns and 0 <= imm <= 31
            else:
                ok = d < ns and a < ns
            out.append((k, d, a, 0, imm) if ok else (K_TRAP, TRAP_ILLEGAL_OPERAND))
            continue
        b = (w >> sh["B"]) & 31
        s = (w >> sh["S"]) & 31
        z = (w >> sh["Z"]) & 63
        if z:
            out.append((K_TRAP, TRAP_ILLEGAL_OP))
            continue
        if name == "ALU":
            sub = alu_of.get(s)
            if sub is None:
                out.append((K_TRAP, TRAP_ILLEGAL_OP))
                continue
            ok = d < ns and a < ns and b < ns
            out.append((k, d, a, b, sub) if ok else (K_TRAP, TRAP_ILLEGAL_OPERAND))
            continue
        if name == "VALU":
            sub = valu_of.get(s)
            if sub is None:
                out.append((K_TRAP, TRAP_ILLEGAL_OP))
                continue
            ok = d < nv and a < nv and b < nv
            out.append((k, d, a, b, sub) if ok else (K_TRAP, TRAP_ILLEGAL_OPERAND))
            continue
        if s:
            out.append((K_TRAP, TRAP_ILLEGAL_OP))
            continue
        if name == "VMAC":
            ok = d < nv and a < nv and b < nv
        elif name == "VLDS":
            ok = d < nv and a < ns and b < ns
        elif name == "VBC":
            ok = d < nv and a < ns and b == 0
        elif name == "VRED":
            ok = d < ns and a < nv and b == 0
        else:  # HALT, NOP
            ok = d == 0 and a == 0 and b == 0
        out.append((k, d, a, b, 0) if ok else (K_TRAP, TRAP_ILLEGAL_OPERAND))
    return out


# ---- simulator ----------------------------------------------------------------------------------------------------------
class SimTimeout(Exception):
    pass


def _w32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def run(isa: Isa, words: list[int], mem_init: list[tuple[int, list[int]]] | None = None, *,
        max_cycles: int = 1_000_000, deadline: float | None = None, want_regs: bool = False,
        dump_mem: list[tuple[int, int]] | None = None, mem_out: list[int] | None = None) -> dict[str, Any]:
    """Simulate a program. Returns status, pc, cycles, retired, stalls (+ registers / memory ranges on request).
    `mem_out`, if given, must be a list that receives the final memory (host-side grading)."""
    if len(words) > MAX_PROGRAM_WORDS:
        return {"status": "PROGRAM_TOO_LARGE", "pc": 0, "cycles": 0, "retired": 0,
                "stalls": {"raw": 0, "bank": 0, "branch": 0}}
    prog = decode(isa, words)
    n = len(prog)
    mem = [0] * MEM_WORDS
    for addr, vals in mem_init or []:
        mem[addr:addr + len(vals)] = [_w32(v) for v in vals]
    ns, nv, vl, nb = isa.ns, isa.nv, isa.vl, isa.nb
    sreg = [0] * ns
    vreg = [[0] * vl for _ in range(nv)]
    sready = [0] * ns
    vready = [0] * nv
    bank_free = [0] * nb
    bank_busy, br_pen = isa.bank_busy, isa.br_penalty
    L = isa.lat
    l_mul, l_ld, l_rq, l_vld, l_valu, l_vmul, l_vmac, l_vbc, l_vred = (
        L["MUL"], L["LD"], L["RQ"], L["VLD"], L["VALU"], L["VMUL"], L["VMAC"], L["VBC"], L["VRED"])
    lanes = range(vl)
    if isa.vec_saturate:
        def vn(x: int) -> int:
            return 8388607 if x > 8388607 else (-8388608 if x < -8388608 else x)
    else:
        def vn(x: int) -> int:
            x &= 0xFFFFFF
            return x - 0x1000000 if x & 0x800000 else x
    t = 0
    pc = 0
    retired = 0
    raw = bankst = brst = 0
    status = "HALT"
    check_every = 4096
    next_check = check_every

    while True:
        if pc < 0 or pc >= n:
            status = "PC_FAULT"
            break
        ins = prog[pc]
        k = ins[0]
        if k == K_TRAP:
            status = ins[1]
            break
        if t > max_cycles:
            status = "CYCLE_LIMIT"
            break
        retired += 1
        if retired >= next_check:
            next_check += check_every
            if deadline is not None and time.monotonic() > deadline:
                raise SimTimeout
        _, d, a, b, x = ins
        npc = pc + 1
        if k == K_ALU:
            r = sready[a]
            if sready[b] > r:
                r = sready[b]
            if r > t:
                raw += r - t
                t = r
            va, vb = sreg[a], sreg[b]
            lat = 1
            if x == 0:
                v = va + vb
            elif x == 1:
                v = va - vb
            elif x == 2:
                v = va * vb
                lat = l_mul
            elif x == 3:
                v = va & vb
            elif x == 4:
                v = va | vb
            elif x == 5:
                v = va ^ vb
            elif x == 6:
                v = va << (vb & 31)
            elif x == 7:
                v = va >> (vb & 31)
            elif x == 8:
                v = (va & 0xFFFFFFFF) >> (vb & 31)
            elif x == 9:
                v = va if va < vb else vb
            elif x == 10:
                v = va if va > vb else vb
            else:
                v = 1 if va < vb else 0
            sreg[d] = _w32(v)
            sready[d] = t + lat
            t += 1
        elif k == K_LD or k == K_ST:
            r = sready[a]
            if k == K_ST and sready[d] > r:
                r = sready[d]
            if r > t:
                raw += r - t
                t = r
            addr = sreg[a] + x
            if addr < 0 or addr >= MEM_WORDS:
                status = "MEM_FAULT"
                break
            bk = addr % nb
            if bank_free[bk] > t:
                bankst += bank_free[bk] - t
                t = bank_free[bk]
            bank_free[bk] = t + bank_busy
            if k == K_LD:
                sreg[d] = mem[addr]
                sready[d] = t + l_ld
            else:
                mem[addr] = sreg[d]
            t += 1
        elif k == K_ADDI:
            r = sready[a]
            if r > t:
                raw += r - t
                t = r
            sreg[d] = _w32(sreg[a] + x)
            sready[d] = t + 1
            t += 1
        elif k == K_LI:
            sreg[d] = x
            sready[d] = t + 1
            t += 1
        elif k == K_VMAC:
            r = vready[a]
            if vready[b] > r:
                r = vready[b]
            if vready[d] > r:
                r = vready[d]
            if r > t:
                raw += r - t
                t = r
            va, vb, vd = vreg[a], vreg[b], vreg[d]
            vreg[d] = [vn(vd[i] + va[i] * vb[i]) for i in lanes]
            vready[d] = t + l_vmac
            t += 1
        elif k == K_VLD or k == K_VST:
            r = sready[a]
            if k == K_VST and vready[d] > r:
                r = vready[d]
            if r > t:
                raw += r - t
                t = r
            addr = sreg[a] + x
            if addr % vl:
                status = "ALIGN_FAULT"
                break
            if addr < 0 or addr + vl > MEM_WORDS:
                status = "MEM_FAULT"
                break
            if k == K_VLD:
                vreg[d] = [vn(v) for v in mem[addr:addr + vl]]
                vready[d] = t + l_vld
            else:
                mem[addr:addr + vl] = vreg[d]
            t += 1
        elif k == K_VLDS:
            r = sready[a]
            if sready[b] > r:
                r = sready[b]
            if r > t:
                raw += r - t
                t = r
            base, stride = sreg[a], sreg[b]
            addrs = [base + i * stride for i in lanes]
            if min(addrs) < 0 or max(addrs) >= MEM_WORDS:
                status = "MEM_FAULT"
                break
            cnt: dict[int, int] = {}
            for ad in addrs:
                bk = ad % nb
                cnt[bk] = cnt.get(bk, 0) + 1
            s0 = t
            for bk in cnt:
                if bank_free[bk] > s0:
                    s0 = bank_free[bk]
            if s0 > t:
                bankst += s0 - t
                t = s0
            mx = max(cnt.values())
            for bk, c in cnt.items():
                bank_free[bk] = t + bank_busy * c
            extra = bank_busy * (mx - 1)
            bankst += extra
            vreg[d] = [vn(mem[ad]) for ad in addrs]
            vready[d] = t + extra + l_vld
            t += 1 + extra
        elif k == K_VALU:
            r = vready[a]
            if vready[b] > r:
                r = vready[b]
            if r > t:
                raw += r - t
                t = r
            va, vb = vreg[a], vreg[b]
            lat = l_valu
            if x == 0:
                res = [va[i] + vb[i] for i in lanes]
            elif x == 1:
                res = [va[i] - vb[i] for i in lanes]
            elif x == 2:
                res = [va[i] * vb[i] for i in lanes]
                lat = l_vmul
            elif x == 3:
                res = [min(va[i], vb[i]) for i in lanes]
            elif x == 4:
                res = [max(va[i], vb[i]) for i in lanes]
            elif x == 5:
                res = [va[i] >> (vb[i] & 31) for i in lanes]
            else:
                res = [va[i] & vb[i] for i in lanes]
            vreg[d] = [vn(v) for v in res]
            vready[d] = t + lat
            t += 1
        elif k == K_DBNZ:
            r = sready[d]
            if r > t:
                raw += r - t
                t = r
            v = _w32(sreg[d] - 1)
            sreg[d] = v
            sready[d] = t + 1
            t += 1
            if v != 0:
                npc = pc + x
        elif k == K_BNE or k == K_BEQ or k == K_BLT:
            r = sready[a]
            if sready[d] > r:
                r = sready[d]
            if r > t:
                raw += r - t
                t = r
            vd, va = sreg[d], sreg[a]
            t += 1
            if (vd != va) if k == K_BNE else ((vd == va) if k == K_BEQ else (vd < va)):
                npc = pc + x
                t += br_pen
                brst += br_pen
        elif k == K_VBC:
            r = sready[a]
            if r > t:
                raw += r - t
                t = r
            v = vn(sreg[a])
            vreg[d] = [v] * vl
            vready[d] = t + l_vbc
            t += 1
        elif k == K_VRED:
            r = vready[a]
            if r > t:
                raw += r - t
                t = r
            sreg[d] = _w32(sum(vreg[a]))
            sready[d] = t + l_vred
            t += 1
        elif k == K_RQ:
            r = sready[a]
            if r > t:
                raw += r - t
                t = r
            v = sreg[a] >> x
            sreg[d] = 0 if v < 0 else (255 if v > 255 else v)
            sready[d] = t + l_rq
            t += 1
        elif k == K_HALT:
            t += 1
            break
        else:  # NOP
            t += 1
        pc = npc

    res: dict[str, Any] = {"status": status, "pc": pc, "cycles": t, "retired": retired,
                           "stalls": {"raw": raw, "bank": bankst, "branch": brst}}
    if want_regs:
        res["sregs"] = list(sreg)
        res["vregs"] = [list(v) for v in vreg]
    if dump_mem:
        res["mem"] = [[ad, mem[ad:ad + cnt_]] for ad, cnt_ in dump_mem]
    if mem_out is not None:
        mem_out[:] = mem
    return res
