"""Host-only code generators for the silicon_isa task: the naive baseline, a ladder of partial optimisations, and the
strong reference (which knows the hidden ISA and may simulate candidates to pick the fastest).

Workload (see data/silicon_isa/workspace/workload.py): y[i] = mask[i] ? clamp((sum_k A[i,k] x[k] + bias[i]) >> shift,
0, 255) : 0 for an M x K int8-valued matrix in memory at the fixed ABI layout.

Ladder (each rung is a strategy a competent agent could reach after discovering the corresponding instructions):
  naive        scalar loops (the shipped dot-product example, generalised; LI LD ST ADDI ALU BNE)  -> the 25-point floor
  unrolled     inner loop fully unrolled per row, still scalar, no scheduling
  scheduled    unrolled + list-scheduled (load/multiply latency hidden, 2 accumulators, rows fully unrolled if they fit)
  vec_basic    A repacked to aligned rows, VLD/VMUL/VADD, reduction through memory (no hidden leverage ops)
  vec_row      VLDS (unaligned/strided gather) + VMAC + VRED + RQ, rows interleaved, scheduled
  reference    best of {vec_row R=1..3, aligned-row variant, column/outer-product variant (VBC + strided VLDS + VMAC,
               vector post-processing when lanes saturate), scheduled} by simulation
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable

from ttc_autoresearch.evals import silicon_isa_hw as hw


def align(n: int, a: int = 16) -> int:
    return (n + a - 1) // a * a


def layout(M: int, K: int) -> dict[str, int]:
    """Must equal workload.layout (tested)."""
    x = align(M * K)
    bias = align(x + K)
    mask = align(bias + M)
    y = align(mask + M)
    return {"A": 0, "x": x, "bias": bias, "mask": mask, "y": y, "free": align(y + M)}


@dataclass
class Ins:
    op: str
    d: int = 0
    a: int = 0
    b: int = 0
    imm: int = 0
    sub: str | None = None
    target: str | None = None          # branch label
    reads: tuple = ()
    writes: tuple = ()
    mem: tuple | None = None            # ("ld"|"st", tag)
    occ: int = 1


def _mk(op: str, d: int = 0, a: int = 0, b: int = 0, imm: int = 0, sub: str | None = None,
        mem_tag: str = "in", target: str | None = None) -> Ins:
    S, V = "s", "v"
    reads: tuple = ()
    writes: tuple = ()
    mem = None
    if op == "LI":
        writes = ((S, d),)
    elif op in ("ADDI", "RQ"):
        reads, writes = ((S, a),), ((S, d),)
    elif op == "LD":
        reads, writes, mem = ((S, a),), ((S, d),), ("ld", mem_tag)
    elif op == "ST":
        reads, mem = ((S, a), (S, d)), ("st", mem_tag)
    elif op == "ALU":
        reads, writes = ((S, a), (S, b)), ((S, d),)
    elif op == "VLD":
        reads, writes, mem = ((S, a),), ((V, d),), ("ld", mem_tag)
    elif op == "VST":
        reads, mem = ((S, a), (V, d)), ("st", mem_tag)
    elif op == "VLDS":
        reads, writes, mem = ((S, a), (S, b)), ((V, d),), ("ld", mem_tag)
    elif op == "VALU":
        reads, writes = ((V, a), (V, b)), ((V, d),)
    elif op == "VMAC":
        reads, writes = ((V, a), (V, b), (V, d)), ((V, d),)
    elif op == "VBC":
        reads, writes = ((S, a),), ((V, d),)
    elif op == "VRED":
        reads, writes = ((V, a),), ((S, d),)
    elif op in ("BNE", "BEQ", "BLT"):
        reads = ((S, a), (S, d))
    elif op == "DBNZ":
        reads, writes = ((S, d),), ((S, d),)
    return Ins(op, d, a, b, imm, sub, target, reads, writes, mem)


class Builder:
    """Emits instructions; `block()` segments are list-scheduled when sched=True."""

    def __init__(self, isa: hw.Isa, sched: bool = False):
        self.isa = isa
        self.sched = sched
        self.out: list[Ins | str] = []     # str = label
        self.cur: list[Ins] = []

    def __getattr__(self, op: str) -> Callable[..., None]:
        if op not in hw.PRIMARY:
            raise AttributeError(op)

        def emit(*args: int, **kw) -> None:
            self.cur.append(_mk(op, *args, **kw))
        return emit

    def alu(self, sub: str, d: int, a: int, b: int) -> None:
        self.cur.append(_mk("ALU", d, a, b, sub=sub))

    def valu(self, sub: str, d: int, a: int, b: int) -> None:
        self.cur.append(_mk("VALU", d, a, b, sub=sub))

    def flush(self) -> None:
        if self.cur:
            self.out.extend(schedule(self.isa, self.cur) if self.sched else self.cur)
            self.cur = []

    def HALT(self) -> None:  # noqa: N802 - terminator: never scheduled into a block
        self.flush()
        self.out.append(_mk("HALT"))

    def label(self, name: str) -> None:
        self.flush()
        self.out.append(name)

    def branch(self, op: str, d: int, a: int, target: str) -> None:
        self.flush()
        self.out.append(_mk(op, d, a, target=target))

    def words(self) -> list[int]:
        self.flush()
        labels: dict[str, int] = {}
        pc = 0
        for it in self.out:
            if isinstance(it, str):
                labels[it] = pc
            else:
                pc += 1
        words, pc = [], 0
        for it in self.out:
            if isinstance(it, str):
                continue
            imm = labels[it.target] - pc if it.target else it.imm
            words.append(hw.encode(self.isa, it.op, it.d, it.a, it.b, imm, it.sub))
            pc += 1
        return words


def latency(isa: hw.Isa, ins: Ins) -> int:
    L = isa.lat
    op = ins.op
    if op == "ALU":
        return L["MUL"] if ins.sub == "MUL" else 1
    if op == "VALU":
        return L["VMUL"] if ins.sub == "VMUL" else L["VALU"]
    return {"LD": L["LD"], "RQ": L["RQ"], "VLD": L["VLD"], "VLDS": L["VLD"], "VMAC": L["VMAC"], "VBC": L["VBC"],
            "VRED": L["VRED"]}.get(op, 1)


def schedule(isa: hw.Isa, block: list[Ins]) -> list[Ins]:
    """Single-issue list scheduler preserving sequential semantics (RAW/WAR/WAW on registers, memory order per tag)."""
    n = len(block)
    succ: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    npred = [0] * n
    last_w: dict = {}
    readers: dict = {}
    last_st: dict = {}
    lds_since: dict = {}

    def edge(p: int, c: int, dl: int) -> None:
        succ[p].append((c, dl))
        npred[c] += 1

    for i, ins in enumerate(block):
        for r in ins.reads:
            if r in last_w:
                edge(last_w[r], i, latency(isa, block[last_w[r]]))
        for w in ins.writes:
            for rd in readers.get(w, ()):
                if rd != i:
                    edge(rd, i, 1)
            if w in last_w:
                edge(last_w[w], i, 1)
        if ins.mem:
            kind, tag = ins.mem
            if tag in last_st:
                edge(last_st[tag], i, 1)
            if kind == "st":
                for j in lds_since.get(tag, ()):
                    edge(j, i, 1)
                last_st[tag] = i
                lds_since[tag] = []
            else:
                lds_since.setdefault(tag, []).append(i)
        for r in ins.reads:
            readers.setdefault(r, []).append(i)
        for w in ins.writes:
            last_w[w] = i
            readers[w] = []
    prio = [0] * n
    for i in range(n - 1, -1, -1):
        best = latency(isa, block[i])
        for c, dl in succ[i]:
            if dl + prio[c] > best:
                best = dl + prio[c]
        prio[i] = best
    earliest = [0] * n
    waiting: list[tuple[int, int]] = []
    avail: list[tuple[int, int]] = []
    for i in range(n):
        if npred[i] == 0:
            heapq.heappush(waiting, (0, i))
    t = 0
    order: list[Ins] = []
    while waiting or avail:
        while waiting and waiting[0][0] <= t:
            _, i = heapq.heappop(waiting)
            heapq.heappush(avail, (-prio[i], i))
        if not avail:
            t = waiting[0][0]
            continue
        _, i = heapq.heappop(avail)
        order.append(block[i])
        issue = t
        t += block[i].occ
        for c, dl in succ[i]:
            if issue + dl > earliest[c]:
                earliest[c] = issue + dl
            npred[c] -= 1
            if npred[c] == 0:
                heapq.heappush(waiting, (earliest[c], c))
    assert len(order) == n
    return order


class Pool:
    """Round-robin register allocator (rotation gives the scheduler freedom; correctness never depends on it because
    the scheduler keeps every register dependency)."""

    def __init__(self, regs: list[int]):
        self.regs = list(regs)
        self.i = 0

    def get(self) -> int:
        r = self.regs[self.i % len(self.regs)]
        self.i += 1
        return r


# ---- rung 1: naive ---------------------------------------------------------------------------------------------------
def gen_naive(isa: hw.Isa, M: int, K: int, sh: int) -> list[int]:
    L = layout(M, K)
    p = Builder(isa)
    p.LI(1, imm=L["A"]); p.LI(8, imm=L["bias"]); p.LI(9, imm=L["mask"]); p.LI(10, imm=L["y"]); p.LI(11, imm=M)
    p.label("outer")
    p.LI(4, imm=0); p.LI(2, imm=L["x"]); p.LI(3, imm=K)
    p.label("inner")
    p.LD(5, 1, imm=0); p.LD(6, 2, imm=0); p.alu("MUL", 7, 5, 6); p.alu("ADD", 4, 4, 7)
    p.ADDI(1, 1, imm=1); p.ADDI(2, 2, imm=1); p.ADDI(3, 3, imm=-1)
    p.branch("BNE", 3, 0, "inner")
    p.LD(5, 8, imm=0); p.alu("ADD", 4, 4, 5); p.LI(5, imm=sh); p.alu("SRA", 4, 4, 5); p.alu("MAX", 4, 4, 0)
    p.LI(5, imm=255); p.alu("MIN", 4, 4, 5); p.LD(5, 9, imm=0); p.alu("MUL", 4, 4, 5); p.ST(4, 10, imm=0, mem_tag="y")
    p.ADDI(8, 8, imm=1); p.ADDI(9, 9, imm=1); p.ADDI(10, 10, imm=1); p.ADDI(11, 11, imm=-1)
    p.branch("BNE", 11, 0, "outer")
    p.HALT()
    return p.words()


# ---- rungs 2/3: scalar unrolled (optionally scheduled) ------------------------------------------------------------------
def _scalar_row(p: Builder, L: dict, K: int, sh: int, row_base_reg: int, row_imm: int, i_reg: int, i_imm: int,
                temps: Pool, accs: list[int], scalar_post_rq: bool = False) -> None:
    for a in accs:
        p.LI(a, imm=0)
    for k in range(K):
        ta, tx, tp = temps.get(), temps.get(), temps.get()
        p.LD(ta, row_base_reg, imm=row_imm + k)
        p.LD(tx, 0, imm=L["x"] + k)
        p.alu("MUL", tp, ta, tx)
        acc = accs[k % len(accs)]
        p.alu("ADD", acc, acc, tp)
    acc = accs[0]
    for a in accs[1:]:
        p.alu("ADD", acc, acc, a)
    tb, tc, tm = temps.get(), temps.get(), temps.get()
    p.LD(tb, i_reg, imm=L["bias"] + i_imm)
    p.alu("ADD", acc, acc, tb)
    if scalar_post_rq:
        p.RQ(acc, acc, imm=sh)
    else:
        p.LI(tc, imm=sh); p.alu("SRA", acc, acc, tc); p.alu("MAX", acc, acc, 0)
        tc2 = temps.get()
        p.LI(tc2, imm=255); p.alu("MIN", acc, acc, tc2)
    p.LD(tm, i_reg, imm=L["mask"] + i_imm)
    p.alu("MUL", acc, acc, tm)
    p.ST(acc, i_reg, imm=L["y"] + i_imm, mem_tag="y")


def gen_scalar(isa: hw.Isa, M: int, K: int, sh: int, sched: bool) -> list[int]:
    L = layout(M, K)
    p = Builder(isa, sched=sched)
    temps = Pool(list(range(6, isa.ns)))
    accs = [4, 5] if sched else [4]
    if sched and M * (4 * K + 12) + 4 <= hw.MAX_PROGRAM_WORDS:
        for i in range(M):           # fully unrolled straight-line code (one scheduled block)
            _scalar_row(p, L, K, sh, 0, L["A"] + i * K, 0, i, temps, accs)
        p.HALT()
        return p.words()
    # row loop: r1 = row base address, r2 = row index, r3 = M
    p.LI(1, imm=L["A"]); p.LI(2, imm=0); p.LI(3, imm=M)
    p.label("row")
    _scalar_row(p, L, K, sh, 1, 0, 2, 0, temps, accs)
    p.ADDI(1, 1, imm=K); p.ADDI(2, 2, imm=1)
    p.branch("BNE", 2, 3, "row")
    p.HALT()
    return p.words()


# ---- rung 4: vector without the hidden leverage instructions ----------------------------------------------------------
def gen_vec_basic(isa: hw.Isa, M: int, K: int, sh: int) -> list[int]:
    VL, NV = isa.vl, isa.nv
    L = layout(M, K)
    C = (K + VL - 1) // VL
    Kp = C * VL
    repack = K % VL != 0
    ap = L["free"]
    xp = align(ap + M * Kp) if repack else L["x"]
    red = align(xp + Kp) if repack else L["free"]
    p = Builder(isa, sched=True)
    SUM = 4                                   # the row sum stays live across many temps: never from the pool
    temps = Pool(list(range(5, isa.ns)))
    if repack:
        # rows of A -> aligned rows of stride Kp (zero padded: scratch starts zeroed); loop over rows
        p.LI(1, imm=L["A"]); p.LI(2, imm=ap); p.LI(3, imm=M)
        p.label("rp")
        for k in range(K):
            t = temps.get()
            p.LD(t, 1, imm=k)
            p.ST(t, 2, imm=k, mem_tag="ap")
        p.ADDI(1, 1, imm=K); p.ADDI(2, 2, imm=Kp); p.ADDI(3, 3, imm=-1)
        p.branch("BNE", 3, 0, "rp")
        for k in range(K):
            t = temps.get()
            p.LD(t, 0, imm=L["x"] + k)
            p.ST(t, 0, imm=xp + k, mem_tag="ap")
    else:
        ap, Kp = L["A"], K
    # per row: chunks, accumulate with VMUL + VADD, reduce via memory
    vx_keep = C <= NV - 4
    xregs = list(range(NV - C, NV)) if vx_keep else []
    vt = Pool(list(range(1, NV - C)) if vx_keep else list(range(1, NV)))
    for c, r in enumerate(xregs):
        p.VLD(r, 0, imm=xp + c * VL, mem_tag="ap")
    p.LI(1, imm=ap); p.LI(2, imm=0); p.LI(3, imm=M)
    p.label("row")
    acc = 0
    first = True
    for c in range(C):
        va = vt.get()
        p.VLD(va, 1, imm=c * VL)
        if vx_keep:
            vx = xregs[c]
        else:
            vx = vt.get()
            p.VLD(vx, 0, imm=xp + c * VL)
        if first:
            p.valu("VMUL", acc, va, vx)
            first = False
        else:
            vp = vt.get()
            p.valu("VMUL", vp, va, vx)
            p.valu("VADD", acc, acc, vp)
    p.VST(acc, 0, imm=red, mem_tag="red")
    s = SUM
    p.LD(s, 0, imm=red, mem_tag="red")
    for l in range(1, VL):
        t = temps.get()
        p.LD(t, 0, imm=red + l, mem_tag="red")
        p.alu("ADD", s, s, t)
    tb = temps.get()
    p.LD(tb, 2, imm=L["bias"])
    p.alu("ADD", s, s, tb)
    tc = temps.get()
    p.LI(tc, imm=sh); p.alu("SRA", s, s, tc); p.alu("MAX", s, s, 0)
    tc = temps.get()
    p.LI(tc, imm=255); p.alu("MIN", s, s, tc)
    tm = temps.get()
    p.LD(tm, 2, imm=L["mask"])
    p.alu("MUL", s, s, tm)
    p.ST(s, 2, imm=L["y"], mem_tag="y")
    p.ADDI(1, 1, imm=Kp); p.ADDI(2, 2, imm=1)
    p.branch("BNE", 2, 3, "row")
    p.HALT()
    return p.words()


# ---- rungs 5/6: hidden leverage ops ---------------------------------------------------------------------------------------
def _xpad(p: Builder, L: dict, K: int, VL: int, temps: Pool) -> int:
    """Zero-padded copy of x's partial tail chunk; returns the address of the padded tail chunk."""
    xt = L["free"]
    full = K // VL
    for k in range(full * VL, K):
        t = temps.get()
        p.LD(t, 0, imm=L["x"] + k)
        p.ST(t, 0, imm=xt + (k - full * VL), mem_tag="xp")
    return xt


def _row_post(p: Builder, L: dict, sh: int, i: int, s: int, temps: Pool) -> None:
    tb, tm = temps.get(), temps.get()
    p.LD(tb, 0, imm=L["bias"] + i)
    p.alu("ADD", s, s, tb)
    p.RQ(s, s, imm=sh)
    p.LD(tm, 0, imm=L["mask"] + i)
    p.alu("MUL", s, s, tm)
    p.ST(s, 0, imm=L["y"] + i, mem_tag="y")


def gen_vec_row(isa: hw.Isa, M: int, K: int, sh: int, R: int = 2, aligned: bool = False, sched: bool = True) -> list[int]:
    """Row-wise dot products: VLDS (stride 1) or aligned VLD of A chunks, VMAC against x chunks, VRED, scalar RQ post."""
    VL, NV = isa.vl, isa.nv
    if aligned and K % VL:
        raise ValueError("aligned variant needs K % VL == 0")
    L = layout(M, K)
    C = (K + VL - 1) // VL
    p = Builder(isa, sched=sched)
    ONE = 1
    temps = Pool(list(range(2, isa.ns)))
    p.LI(ONE, imm=1)
    xt = _xpad(p, L, K, VL, temps)
    R = max(1, min(R, NV - 2))
    nacc = R
    nx = 2 if NV - nacc >= 4 else 1
    if NV - nacc - nx < 1:
        raise ValueError("not enough vector registers")
    vxp = Pool(list(range(nacc, nacc + nx)))
    vt = Pool(list(range(nacc + nx, NV)))
    for i0 in range(0, M, R):
        rows = list(range(i0, min(M, i0 + R)))
        for c in range(C):
            tail = (c + 1) * VL > K
            vx = vxp.get()
            p.VLD(vx, 0, imm=xt if tail else L["x"] + c * VL, mem_tag="xp" if tail else "in")
            for j, i in enumerate(rows):
                va = vt.get()
                addr = L["A"] + i * K + c * VL
                if aligned:
                    p.VLD(va, 0, imm=addr)
                else:
                    ra = temps.get()
                    p.LI(ra, imm=addr)
                    p.VLDS(va, ra, ONE)
                if c == 0:
                    p.valu("VMUL", j, va, vx)
                else:
                    p.VMAC(j, va, vx)
        for j, i in enumerate(rows):
            s = temps.get()
            p.VRED(s, j)
            _row_post(p, L, sh, i, s, temps)
    p.HALT()
    return p.words()


def gen_vec_col(isa: hw.Isa, M: int, K: int, sh: int, G: int | None = None, vec_post: bool | None = None) -> list[int]:
    """Outer-product form: VL rows per accumulator, column k gathered with VLDS (stride K), x[k] broadcast with VBC."""
    VL, NV = isa.vl, isa.nv
    if vec_post is None:
        vec_post = isa.vec_saturate
    L = layout(M, K)
    B = (M + VL - 1) // VL
    p = Builder(isa, sched=True)
    STRIDE, SH, C255 = 1, 2, 3
    temps = Pool(list(range(4, isa.ns)))
    p.LI(STRIDE, imm=K); p.LI(SH, imm=sh); p.LI(C255, imm=255)
    gmax = NV - 3 if not vec_post else NV - 4
    G = max(1, min(G or gmax, gmax, B))
    scratch = L["free"]
    for g0 in range(0, B, G):
        blocks = list(range(g0, min(B, g0 + G)))
        nb_ = len(blocks)
        nx = 2 if NV - nb_ >= 4 else 1
        vxp = Pool(list(range(nb_, nb_ + nx)))
        vt = Pool(list(range(nb_ + nx, NV)))
        for k in range(K):
            tx = temps.get()
            p.LD(tx, 0, imm=L["x"] + k)
            vxb = vxp.get()
            p.VBC(vxb, tx)
            for j, b in enumerate(blocks):
                ra = temps.get()
                p.LI(ra, imm=L["A"] + b * VL * K + k)
                va = vt.get()
                p.VLDS(va, ra, STRIDE)
                if k == 0:
                    p.valu("VMUL", j, va, vxb)
                else:
                    p.VMAC(j, va, vxb)
        if vec_post:
            vsh, v255, vtmp = nb_, nb_ + 1, nb_ + 2
            p.VBC(vsh, SH)
            p.VBC(v255, C255)
            for j, b in enumerate(blocks):
                i0 = b * VL
                p.VLD(vtmp, 0, imm=L["bias"] + i0)
                p.valu("VADD", j, j, vtmp)
                p.valu("VSRA", j, j, vsh)
                p.VBC(vtmp, 0)
                p.valu("VMAX", j, j, vtmp)
                p.valu("VMIN", j, j, v255)
                p.VLD(vtmp, 0, imm=L["mask"] + i0)
                p.valu("VMUL", j, j, vtmp)
                p.VST(j, 0, imm=L["y"] + i0, mem_tag="y")
        else:
            for j, b in enumerate(blocks):
                i0 = b * VL
                sa = scratch + b * VL
                p.VST(j, 0, imm=sa, mem_tag=f"red{b}")
                for l in range(min(VL, M - i0)):
                    s = temps.get()
                    p.LD(s, 0, imm=sa + l, mem_tag=f"red{b}")
                    _row_post(p, L, sh, i0 + l, s, temps)
    p.HALT()
    return p.words()


# ---- selection ---------------------------------------------------------------------------------------------------------
def candidates(isa: hw.Isa, M: int, K: int, sh: int) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}

    def add(name: str, fn: Callable[[], list[int]]) -> None:
        try:
            w = fn()
        except ValueError:
            return
        if len(w) <= hw.MAX_PROGRAM_WORDS:
            out[name] = w

    for R in (1, 2, 3, 4):
        add(f"row{R}", lambda R=R: gen_vec_row(isa, M, K, sh, R=R))
        if K % isa.vl == 0:
            add(f"rowA{R}", lambda R=R: gen_vec_row(isa, M, K, sh, R=R, aligned=True))
    for G in (1, 2, 3, 4, 5):
        add(f"col{G}", lambda G=G: gen_vec_col(isa, M, K, sh, G=G))
        if isa.vec_saturate:
            add(f"colS{G}", lambda G=G: gen_vec_col(isa, M, K, sh, G=G, vec_post=False))
    add("scalar", lambda: gen_scalar(isa, M, K, sh, sched=True))
    return out


def gen_reference(isa: hw.Isa, M: int, K: int, sh: int,
                  evaluate: Callable[[list[int]], int | None]) -> tuple[str, list[int]]:
    """Pick the fastest correct candidate; `evaluate(words)` returns cycles if correct else None."""
    best: tuple[int, str, list[int]] | None = None
    for name, w in candidates(isa, M, K, sh).items():
        cyc = evaluate(w)
        if cyc is not None and (best is None or cyc < best[0]):
            best = (cyc, name, w)
    assert best is not None, "no correct reference candidate"
    return best[1], best[2]


LADDER: dict[str, Callable[[hw.Isa, int, int, int], list[int]]] = {
    "naive": gen_naive,
    "unrolled": lambda isa, M, K, sh: gen_scalar(isa, M, K, sh, sched=False),
    "scheduled": lambda isa, M, K, sh: gen_scalar(isa, M, K, sh, sched=True),
    "vec_basic": gen_vec_basic,
    "vec_row1": lambda isa, M, K, sh: gen_vec_row(isa, M, K, sh, R=1, sched=False),
    "vec_row": lambda isa, M, K, sh: gen_vec_row(isa, M, K, sh, R=2),
}
