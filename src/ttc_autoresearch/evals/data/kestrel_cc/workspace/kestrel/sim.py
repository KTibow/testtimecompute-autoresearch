"""Kestrel-8 deterministic cycle-accurate simulator (the normative definition of the machine; see ISA.md).

run(bundles, dram, sregs, max_cycles) executes an assembled program and returns a RunResult with the cycle count,
the final DRAM image and a stall breakdown. Everything is deterministic: no randomness, no host timing.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from .asm import LANES, N_SREG, N_VREG

SPM_WORDS = 32768          # scratchpad size in 32-bit words
ROW_WORDS = 8              # a bank row is 8 consecutive words; row r = addr >> 3 lives in bank r & 7
N_BANKS = 8
BRANCH_PENALTY = 2         # extra cycles after a taken branch (j always taken)
DMA_SETUP = 2              # DMA engine cycles of per-request overhead
DMA_WORDS_PER_CYCLE = 8    # DMA engine transfer rate
DMA_LATENCY = 40           # cycles from the end of a request's transfer until its data has landed


class SimFault(Exception):
    pass


@dataclass
class RunResult:
    cycles: int
    dram: np.ndarray
    bundles_executed: int
    stalls: dict[str, int] = field(default_factory=dict)
    fault: str | None = None


def _w(x: int) -> int:
    return ((x + 0x80000000) & 0xFFFFFFFF) - 0x80000000


_I32 = np.int32


def _vec_operand(arg):
    kind, val = arg
    if kind == "v":
        return lambda S, V: V[val - N_SREG]
    if kind == "s":
        return lambda S, V: _I32(S[val])
    c = _I32(_w(val))
    return lambda S, V: c


def _sc_operand(arg):
    kind, val = arg
    if kind == "s":
        return lambda S: S[val]
    c = _w(val)
    return lambda S: c


_SCALAR_FUN = {
    "add": lambda a, b: _w(a + b), "sub": lambda a, b: _w(a - b), "and": lambda a, b: a & b,
    "or": lambda a, b: a | b, "xor": lambda a, b: a ^ b, "shl": lambda a, b: _w(a << (b & 31)),
    "shr": lambda a, b: _w((a & 0xFFFFFFFF) >> (b & 31)), "sra": lambda a, b: a >> (b & 31),
    "min": min, "max": max, "slt": lambda a, b: int(a < b),
    "sltu": lambda a, b: int((a & 0xFFFFFFFF) < (b & 0xFFFFFFFF)), "seq": lambda a, b: int(a == b),
    "sne": lambda a, b: int(a != b), "mul": lambda a, b: _w(a * b),
}

_VEC_FUN = {
    "vadd": np.add, "vsub": np.subtract, "vand": np.bitwise_and, "vor": np.bitwise_or, "vxor": np.bitwise_xor,
    "vmin": np.minimum, "vmax": np.maximum, "vmul": np.multiply,
    "vshl": lambda a, b: np.left_shift(a, np.bitwise_and(b, 31)),
    "vsra": lambda a, b: np.right_shift(a, np.bitwise_and(b, 31)),
    "vslt": lambda a, b: (a < b).astype(np.int32), "vseq": lambda a, b: (a == b).astype(np.int32),
}

_IOTA = np.arange(LANES, dtype=np.int32)


def _compile_compute(op):
    """Return fn(S, V) -> value for S/V-unit ops."""
    mn, unit, dsts, srcs, lat, args = op
    if unit == "S":
        if mn == "li":
            c = _w(args[1][1])
            return lambda S, V: c
        if mn == "mov":
            a = args[1]
            return lambda S, V: S[a]
        if mn == "sel":
            c, a, b = args[1], args[2], args[3]
            return lambda S, V: S[a] if S[c] != 0 else S[b]
        f = _SCALAR_FUN[mn]
        a = args[1]
        bk, bv = args[2]
        if bk == "s":
            return lambda S, V: f(S[a], S[bv])
        cb = _w(bv)
        return lambda S, V: f(S[a], cb)
    # vector unit
    if mn in _VEC_FUN or mn == "vshr":
        f = _VEC_FUN.get(mn)
        a = args[1] - N_SREG
        gb = _vec_operand(args[2])
        if mn == "vshr":
            def vshr(S, V, a=a, gb=gb):
                b = np.bitwise_and(np.broadcast_to(gb(S, V), (LANES,)).astype(np.int32), 31).astype(np.uint32)
                return np.right_shift(V[a].view(np.uint32), b).view(np.int32)
            return vshr
        return lambda S, V: f(V[a], gb(S, V))
    if mn == "vmac":
        d, a = args[0] - N_SREG, args[1] - N_SREG
        gb = _vec_operand(args[2])
        return lambda S, V: V[d] + V[a] * gb(S, V)
    if mn == "vmov":
        a = args[1] - N_SREG
        return lambda S, V: V[a]
    if mn == "vbc":
        gb = _sc_operand(args[1])
        return lambda S, V: np.full(LANES, gb(S), dtype=np.int32)
    if mn == "viota":
        return lambda S, V: _IOTA
    if mn == "vsel":
        c, a, b = (x - N_SREG for x in args[1:4])
        return lambda S, V: np.where(V[c] != 0, V[a], V[b])
    if mn == "vperm":
        a, b = args[1] - N_SREG, args[2] - N_SREG
        return lambda S, V: V[a][V[b] & 7]
    if mn == "valign":
        a, b, k = args[1] - N_SREG, args[2] - N_SREG, args[3]
        return lambda S, V: np.concatenate((V[a], V[b]))[k:k + LANES]
    if mn == "vget":
        a, k = args[1] - N_SREG, args[2]
        return lambda S, V: int(V[a][k])
    if mn == "vput":
        d, a, k = args[0] - N_SREG, args[1], args[2]

        def vput(S, V):
            r = V[d].copy()
            r[k] = S[a]
            return r
        return vput
    if mn == "vrsum":
        a = args[1] - N_SREG
        return lambda S, V: _w(int(V[a].sum(dtype=np.int64)))
    if mn == "vrmin":
        a = args[1] - N_SREG
        return lambda S, V: int(V[a].min())
    if mn == "vrmax":
        a = args[1] - N_SREG
        return lambda S, V: int(V[a].max())
    raise AssertionError(mn)


class _Bundle:
    __slots__ = ("check", "compute", "mem", "dma", "br", "nops")

    def __init__(self, ops):
        regs = set()
        self.compute = []   # (fn, dst, lat)
        self.mem = []       # (mnemonic, args, dst, lat)
        self.dma = None
        self.br = None
        for op in ops:
            mn, unit, dsts, srcs, lat, args = op
            regs.update(dsts)
            regs.update(srcs)
            if unit in ("S", "V"):
                self.compute.append((_compile_compute(op), dsts[0], lat))
            elif unit == "M":
                self.mem.append((mn, args, dsts[0] if dsts else None, lat))
            elif unit == "D":
                self.dma = (mn, args)
            else:
                self.br = (mn, args)
        self.check = tuple(sorted(regs))
        self.nops = len(ops)


def _mem_addrs(mn, args, S, V):
    """Return (first address, words touched as an array or None for contiguous, n words)."""
    if mn in ("vgather", "vscatter"):
        base, vr = args[1]
        return None, S[base] + V[vr - N_SREG].astype(np.int64)
    base, off = args[1]
    return S[base] + off, None


def run(bundles, dram: np.ndarray, sregs: dict[int, int] | None = None, max_cycles: int = 10_000_000) -> RunResult:
    """Run an assembled program. dram: int32 array (copied). sregs: initial scalar registers {index: value}."""
    prog = [_Bundle(b) for b in bundles]
    nprog = len(prog)
    dram = np.array(dram, dtype=np.int32, copy=True)
    ndram = len(dram)
    spm = np.zeros(SPM_WORDS, dtype=np.int32)
    S = [0] * N_SREG
    for k, v in (sregs or {}).items():
        S[k] = _w(int(v))
    V = [np.zeros(LANES, dtype=np.int32) for _ in range(N_VREG)]
    ready = [0] * (N_SREG + N_VREG)
    st = {"dependency": 0, "dma_wait": 0, "bank_conflict": 0, "branch": 0}
    events: list = []       # heap of (time, seq, kind, payload)
    seq = 0
    engine_free = 0
    tag_done = [0] * 8
    last_done = 0
    now = 0
    pc = 0
    executed = 0

    def process_events(upto):
        while events and events[0][0] <= upto:
            _, _, kind, p = heapq.heappop(events)
            if kind == "dram_read":       # dload: engine reads DRAM at request start
                buf, src, n = p
                buf.append(dram[src:src + n].copy())
            elif kind == "spm_write":     # dload: data lands in the scratchpad
                buf, dst = p
                data = buf[0]
                spm[dst:dst + len(data)] = data
            else:                         # dstore: engine reads the scratchpad at request start, writes DRAM
                dst, src, n = p
                dram[dst:dst + n] = spm[src:src + n]

    try:
        while True:
            if not 0 <= pc < nprog:
                raise SimFault(f"pc {pc} outside program (did you forget `halt`?)")
            b = prog[pc]
            executed += 1
            t = now
            for r in b.check:
                if ready[r] > t:
                    t = ready[r]
            st["dependency"] += t - now
            dma = b.dma
            if dma is not None and dma[0] == "dwait":
                tk, tv = dma[1][0]
                td = tag_done[(S[tv] & 7) if tk == "s" else tv]
                if td > t:
                    st["dma_wait"] += td - t
                    t = td
            if t > max_cycles:
                raise SimFault(f"cycle limit {max_cycles} exceeded")
            if events and events[0][0] <= t:
                process_events(t)
            # ---- memory unit: addresses + bank cost
            cost = 1
            mem = b.mem
            addrs = []
            if mem:
                rows = set()
                for mn, args, dst, lat in mem:
                    a0, many = _mem_addrs(mn, args, S, V)
                    if many is None:
                        n = 8 if mn in ("vld", "vst") else 1
                        if a0 < 0 or a0 + n > SPM_WORDS:
                            raise SimFault(f"scratchpad address {a0} out of range in {mn} (pc {pc})")
                        rows.add(a0 >> 3)
                        rows.add((a0 + n - 1) >> 3)
                    else:
                        if int(many.min()) < 0 or int(many.max()) >= SPM_WORDS:
                            raise SimFault(f"scratchpad address out of range in {mn} (pc {pc})")
                        rows.update((many >> 3).tolist())
                    addrs.append((a0, many))
                if len(rows) > 1:
                    cnt = [0] * N_BANKS
                    for r in rows:
                        cnt[r & 7] += 1
                    cost = max(cnt)
                    st["bank_conflict"] += cost - 1
            # ---- compute values from the pre-bundle state
            writes = []
            for fn, dst, lat in b.compute:
                writes.append((dst, fn(S, V), lat))
            stores = []
            for (mn, args, dst, lat), (a0, many) in zip(mem, addrs):
                if mn == "ld":
                    writes.append((dst, int(spm[a0]), lat))
                elif mn == "vld":
                    writes.append((dst, spm[a0:a0 + 8].copy(), lat))
                elif mn == "vgather":
                    writes.append((dst, spm[many], lat))
                elif mn == "st":
                    stores.append((a0, None, S[args[0]]))
                elif mn == "vst":
                    stores.append((a0, None, V[args[0] - N_SREG].copy()))
                else:
                    stores.append((None, many, V[args[0] - N_SREG].copy()))
            # ---- DMA issue
            if dma is not None and dma[0] != "dwait":
                mn, (ra, rb, ln, tg) = dma
                n = S[ln[1]] if ln[0] == "s" else _w(ln[1])
                tag = (S[tg[1]] & 7) if tg[0] == "s" else tg[1]
                if mn == "dload":
                    sp, dr = S[ra], S[rb]
                else:
                    dr, sp = S[ra], S[rb]
                if n < 0 or sp < 0 or sp + n > SPM_WORDS or dr < 0 or dr + n > ndram:
                    raise SimFault(f"{mn} range out of bounds: spm={sp} dram={dr} len={n} (pc {pc})")
                start = max(t + 1, engine_free)
                engine_free = start + DMA_SETUP + (n + DMA_WORDS_PER_CYCLE - 1) // DMA_WORDS_PER_CYCLE
                done = engine_free + DMA_LATENCY
                if done > tag_done[tag]:
                    tag_done[tag] = done
                if done > last_done:
                    last_done = done
                if mn == "dload":
                    buf: list = []
                    heapq.heappush(events, (start, seq, "dram_read", (buf, dr, n)))
                    heapq.heappush(events, (done, seq + 1, "spm_write", (buf, sp)))
                else:
                    heapq.heappush(events, (start, seq, "dstore", (dr, sp, n)))
                seq += 2
            # ---- branch condition (pre-bundle register values)
            br = b.br
            taken = False
            if br is not None:
                bmn, bargs = br
                if bmn == "j":
                    taken = True
                elif bmn == "bnz":
                    taken = S[bargs[0]] != 0
                elif bmn == "bz":
                    taken = S[bargs[0]] == 0
            # ---- commit
            fin = t + cost - 1
            for dst, val, lat in writes:
                if dst < N_SREG:
                    S[dst] = val
                else:
                    V[dst - N_SREG] = val
                ready[dst] = fin + lat
            for a0, many, val in stores:
                if many is None:
                    if isinstance(val, np.ndarray):
                        spm[a0:a0 + 8] = val
                    else:
                        spm[a0] = val
                else:
                    for addr, x in zip(many.tolist(), val.tolist()):
                        spm[addr] = x
            now = t + cost
            if br is None:
                pc += 1
            elif taken:
                now += BRANCH_PENALTY
                st["branch"] += BRANCH_PENALTY
                pc = bargs[-1]
            elif bmn == "halt":
                end = max(now, last_done)
                process_events(end)
                return RunResult(end, dram, executed, st)
            else:
                pc += 1
    except SimFault as e:
        return RunResult(now, dram, executed, st, fault=str(e))
