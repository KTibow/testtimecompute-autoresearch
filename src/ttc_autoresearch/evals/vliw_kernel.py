"""Task 1: Custom 4-Issue VLIW+SIMD Processor Kernel Optimization (Tightly Coupled Systems Research)."""

from __future__ import annotations

import json
import math
import time
from typing import Any

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

# The simulator code is shared between workspace (read/run by agent) and host grader (canonical copy).
ISA_SIMULATOR_PY = r'''"""Deterministic 4-Issue VLIW + 8-Wide SIMD Processor Simulator (VLIW-8x32).

Architecture:
- 32 scalar registers: r0..r31 (int32, r0 is writable general-purpose register; initialized to 0)
- 32 vector registers: v0..v31 (each 8 x int32; initialized to 0)
- Flat scratchpad SRAM: int32[32768], organized into 8 banks (bank = addr % 8)
- Each VLIW bundle is a dict with up to 4 parallel slots:
    "alu0": (op, ...)
    "alu1": (op, ...)
    "vec":  (op, ...)
    "mem":  (op, ...)
    "ctrl": (op, ...)   # optional control flow (jmp / jnz / jz / halt)

Execution semantics (per bundle):
- All source operands in a bundle read register values from the START of the bundle
  (true VLIW parallel semantics; writes become visible on the NEXT bundle!).
- Writing the same register from two slots in the same bundle is illegal (ValueError).
- Load-use latency: any register written by a MEM load (ld / vld / vgather) is ready
  3 cycles later (i.e. if issued at cycle t, reading it before cycle t+3 stalls until t+3).
- Memory bank / alignment costs (cycles occupied by bundle):
    - ld / st: 1 cycle
    - vld / vst (8 contiguous words): 1 cycle if addr % 8 == 0, else 2 cycles
    - vgather / vscatter (8 lane addresses): max number of lanes hitting the same bank (1..8 cycles)
- Control flow:
    - ("jmp", target_idx) or ("jnz", r_cond, target_idx) or ("jz", r_cond, target_idx)
    - Taken branch incurs +2 penalty cycles (not-taken = 0 penalty).
    - ("halt",) ends execution.
- Labels: bundle list may contain string labels like "loop:" which are resolved before execution.

Supported ops:
  ALU (alu0 / alu1):
    ("movi", rd, imm)
    ("mov", rd, rs)
    ("add", rd, ra, rb) | ("addi", rd, ra, imm)
    ("sub", rd, ra, rb)
    ("mul", rd, ra, rb) | ("muli", rd, ra, imm)
    ("and", rd, ra, rb) | ("or", rd, ra, rb) | ("xor", rd, ra, rb)
    ("shl", rd, ra, rb) | ("shr", rd, ra, rb) | ("srai", rd, ra, imm) | ("shli", rd, ra, imm)
    ("lt", rd, ra, rb)  | ("eq", rd, ra, rb) | ("gt", rd, ra, rb)
    ("max", rd, ra, rb) | ("min", rd, ra, rb)
    ("cmov", rd, rcond, rtrue, rfalse)   # rd = rtrue if rcond != 0 else rfalse

  VEC (8-wide int32):
    ("vbcast", vd, rs)                   # broadcast scalar rs to all 8 lanes
    ("vbcasti", vd, imm)                 # broadcast immediate to all 8 lanes
    ("vmov", vd, va)
    ("vadd", vd, va, vb)
    ("vsub", vd, va, vb)
    ("vmul", vd, va, vb)
    ("vfma", vd, va, vb, vc)             # vd = va * vb + vc (exact int32)
    ("vmax", vd, va, vb)
    ("vmin", vd, va, vb)
    ("vmaxi", vd, va, imm)               # e.g. ReLU with imm=0
    ("vsrai", vd, va, imm)               # arithmetic right shift all 8 lanes
    ("vshli", vd, va, imm)
    ("vadd_s", vd, va, rs)               # add scalar rs to all 8 lanes
    ("vmul_s", vd, va, rs)               # multiply all 8 lanes by scalar rs
    ("vrot", vd, va, shift)              # rotate lanes: out[i] = va[(i + shift) % 8]
    ("vslide", vd, va, vb, offset)       # concat(va, vb)[offset : offset+8], 0 <= offset <= 8
    ("vextract", rd, va, lane)           # extract lane (0..7) into scalar rd
    ("vinsert", vd, va, rs, lane)        # copy va with lane replaced by scalar rs
    ("vpack_even", vd, va, vb)           # [va[0], va[2], va[4], va[6], vb[0], vb[2], vb[4], vb[6]]
    ("vpack_odd", vd, va, vb)            # [va[1], va[3], va[5], va[7], vb[1], vb[3], vb[5], vb[7]]
    ("vselect", vd, vcond, vtrue, vfalse)

  MEM:
    ("ld", rd, raddr, offset)            # rd = sram[raddr + offset]
    ("st", rsrc, raddr, offset)          # sram[raddr + offset] = rsrc
    ("vld", vd, raddr, offset)           # vd[0..7] = sram[raddr + offset .. +7]
    ("vst", vsrc, raddr, offset)         # sram[raddr + offset .. +7] = vsrc[0..7]
    ("vgather", vd, rbase, vidx)         # vd[i] = sram[rbase + vidx[i]]
    ("vscatter", vsrc, rbase, vidx)      # sram[rbase + vidx[i]] = vsrc[i]
"""

from __future__ import annotations
import numpy as np

SRAM_SIZE = 32768
NUM_SREGS = 32
NUM_VREGS = 32
VEC_LEN = 8
MAX_CYCLES = 400_000


def _sreg(x: str) -> int:
    if not isinstance(x, str) or not x.startswith("r"):
        raise ValueError(f"Invalid scalar reg: {x!r}")
    idx = int(x[1:])
    if not (0 <= idx < NUM_SREGS):
        raise ValueError(f"Scalar reg out of range: {x!r}")
    return idx


def _vreg(x: str) -> int:
    if not isinstance(x, str) or not x.startswith("v"):
        raise ValueError(f"Invalid vector reg: {x!r}")
    idx = int(x[1:])
    if not (0 <= idx < NUM_VREGS):
        raise ValueError(f"Vector reg out of range: {x!r}")
    return idx


def _i32(x: int) -> int:
    x = int(x) & 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def compile_program(raw_program: list) -> list[dict]:
    labels: dict[str, int] = {}
    bundles: list[dict] = []
    for item in raw_program:
        if isinstance(item, str):
            lbl = item[:-1] if item.endswith(":") else item
            if lbl in labels:
                raise ValueError(f"Duplicate label: {lbl}")
            labels[lbl] = len(bundles)
        elif isinstance(item, dict):
            bundles.append(dict(item))
        else:
            raise ValueError(f"Program element must be dict bundle or string label, got {type(item)}")
    # Resolve labels in ctrl slots
    resolved = []
    for b in bundles:
        nb = dict(b)
        if "ctrl" in nb and nb["ctrl"] is not None:
            c = nb["ctrl"]
            op = c[0]
            if op == "jmp" and isinstance(c[1], str):
                nb["ctrl"] = ("jmp", labels[c[1]])
            elif op in ("jnz", "jz") and isinstance(c[2], str):
                nb["ctrl"] = (op, c[1], labels[c[2]])
        resolved.append(nb)
    return resolved


def simulate(raw_program: list, initial_sram: np.ndarray, max_cycles: int = MAX_CYCLES) -> tuple[int, np.ndarray, dict]:
    program = compile_program(raw_program)
    if len(initial_sram) > SRAM_SIZE:
        raise ValueError("initial_sram exceeds SRAM_SIZE")
    sram = np.zeros(SRAM_SIZE, dtype=np.int32)
    sram[: len(initial_sram)] = initial_sram.astype(np.int32)

    sregs = [0] * NUM_SREGS
    vregs = [np.zeros(VEC_LEN, dtype=np.int32) for _ in range(NUM_VREGS)]
    s_ready = [0] * NUM_SREGS
    v_ready = [0] * NUM_VREGS

    pc = 0
    cycle = 0
    n_inst = len(program)
    stats = {"bundles_executed": 0, "load_stalls": 0, "bank_penalty": 0, "branch_penalty": 0}

    while 0 <= pc < n_inst:
        if cycle >= max_cycles:
            raise TimeoutError(f"Simulation exceeded {max_cycles} cycles")
        bundle = program[pc]
        for k in bundle:
            if k not in ("alu0", "alu1", "vec", "mem", "ctrl"):
                raise ValueError(f"Unknown slot {k!r} in bundle {pc}")

        # 1. Check source readiness (load-use stalls)
        need_s: list[int] = []
        need_v: list[int] = []

        for slot in ("alu0", "alu1"):
            ins = bundle.get(slot)
            if not ins:
                continue
            op = ins[0]
            if op == "movi":
                pass
            elif op in ("mov", "addi", "muli", "srai", "shli"):
                need_s.append(_sreg(ins[2]))
            elif op == "cmov":
                need_s.extend([_sreg(ins[2]), _sreg(ins[3]), _sreg(ins[4])])
            else:
                need_s.extend([_sreg(ins[2]), _sreg(ins[3])])

        vins = bundle.get("vec")
        if vins:
            op = vins[0]
            if op == "vbcasti":
                pass
            elif op == "vbcast":
                need_s.append(_sreg(vins[2]))
            elif op in ("vmov", "vmaxi", "vsrai", "vshli", "vrot", "vextract"):
                need_v.append(_vreg(vins[2]))
            elif op in ("vadd_s", "vmul_s", "vinsert"):
                need_v.append(_vreg(vins[2]))
                need_s.append(_sreg(vins[3]))
            elif op in ("vadd", "vsub", "vmul", "vmax", "vmin", "vslide", "vpack_even", "vpack_odd"):
                need_v.extend([_vreg(vins[2]), _vreg(vins[3])])
            elif op in ("vfma", "vselect"):
                need_v.extend([_vreg(vins[2]), _vreg(vins[3]), _vreg(vins[4])])
            else:
                raise ValueError(f"Unknown vec op: {op}")

        mins = bundle.get("mem")
        if mins:
            op = mins[0]
            if op in ("ld", "vld"):
                need_s.append(_sreg(mins[2]))
            elif op == "st":
                need_s.extend([_sreg(mins[1]), _sreg(mins[2])])
            elif op == "vst":
                need_v.append(_vreg(mins[1]))
                need_s.append(_sreg(mins[2]))
            elif op == "vgather":
                need_s.append(_sreg(mins[2]))
                need_v.append(_vreg(mins[3]))
            elif op == "vscatter":
                need_v.append(_vreg(mins[1]))
                need_s.append(_sreg(mins[2]))
                need_v.append(_vreg(mins[3]))
            else:
                raise ValueError(f"Unknown mem op: {op}")

        cins = bundle.get("ctrl")
        if cins and cins[0] in ("jnz", "jz"):
            need_s.append(_sreg(cins[1]))

        max_ready = cycle
        for r in need_s:
            if s_ready[r] > max_ready:
                max_ready = s_ready[r]
        for v in need_v:
            if v_ready[v] > max_ready:
                max_ready = v_ready[v]
        if max_ready > cycle:
            stats["load_stalls"] += max_ready - cycle
            cycle = max_ready

        # 2. Compute outputs from START-of-bundle register state
        s_writes: dict[int, tuple[int, int]] = {}  # reg -> (val, ready_cycle)
        v_writes: dict[int, tuple[np.ndarray, int]] = {}

        def _set_s(rd: int, val: int, ready_at: int) -> None:
            if rd in s_writes:
                raise ValueError(f"Write conflict on r{rd} at pc={pc}")
            s_writes[rd] = (_i32(val), ready_at)

        def _set_v(vd: int, arr: np.ndarray, ready_at: int) -> None:
            if vd in v_writes:
                raise ValueError(f"Write conflict on v{vd} at pc={pc}")
            v_writes[vd] = (arr.astype(np.int32, copy=True), ready_at)

        bundle_cost = 1

        # ALU slots
        for slot in ("alu0", "alu1"):
            ins = bundle.get(slot)
            if not ins:
                continue
            op = ins[0]
            rd = _sreg(ins[1])
            if op == "movi":
                val = int(ins[2])
            elif op == "mov":
                val = sregs[_sreg(ins[2])]
            elif op == "add":
                val = sregs[_sreg(ins[2])] + sregs[_sreg(ins[3])]
            elif op == "addi":
                val = sregs[_sreg(ins[2])] + int(ins[3])
            elif op == "sub":
                val = sregs[_sreg(ins[2])] - sregs[_sreg(ins[3])]
            elif op == "mul":
                val = sregs[_sreg(ins[2])] * sregs[_sreg(ins[3])]
            elif op == "muli":
                val = sregs[_sreg(ins[2])] * int(ins[3])
            elif op == "and":
                val = sregs[_sreg(ins[2])] & sregs[_sreg(ins[3])]
            elif op == "or":
                val = sregs[_sreg(ins[2])] | sregs[_sreg(ins[3])]
            elif op == "xor":
                val = sregs[_sreg(ins[2])] ^ sregs[_sreg(ins[3])]
            elif op == "shl":
                val = sregs[_sreg(ins[2])] << (sregs[_sreg(ins[3])] & 31)
            elif op == "shli":
                val = sregs[_sreg(ins[2])] << (int(ins[3]) & 31)
            elif op == "shr":
                val = sregs[_sreg(ins[2])] >> (sregs[_sreg(ins[3])] & 31)
            elif op == "srai":
                val = sregs[_sreg(ins[2])] >> (int(ins[3]) & 31)
            elif op == "lt":
                val = 1 if sregs[_sreg(ins[2])] < sregs[_sreg(ins[3])] else 0
            elif op == "gt":
                val = 1 if sregs[_sreg(ins[2])] > sregs[_sreg(ins[3])] else 0
            elif op == "eq":
                val = 1 if sregs[_sreg(ins[2])] == sregs[_sreg(ins[3])] else 0
            elif op == "max":
                val = max(sregs[_sreg(ins[2])], sregs[_sreg(ins[3])])
            elif op == "min":
                val = min(sregs[_sreg(ins[2])], sregs[_sreg(ins[3])])
            elif op == "cmov":
                val = sregs[_sreg(ins[3])] if sregs[_sreg(ins[2])] != 0 else sregs[_sreg(ins[4])]
            else:
                raise ValueError(f"Unknown ALU op: {op}")
            _set_s(rd, val, cycle + 1)

        # VEC slot
        if vins:
            op = vins[0]
            if op == "vextract":
                rd = _sreg(vins[1])
                lane = int(vins[3])
                _set_s(rd, int(vregs[_vreg(vins[2])][lane]), cycle + 1)
            else:
                vd = _vreg(vins[1])
                if op == "vbcast":
                    res = np.full(VEC_LEN, _i32(sregs[_sreg(vins[2])]), dtype=np.int32)
                elif op == "vbcasti":
                    res = np.full(VEC_LEN, _i32(int(vins[2])), dtype=np.int32)
                elif op == "vmov":
                    res = vregs[_vreg(vins[2])].copy()
                elif op == "vadd":
                    res = (vregs[_vreg(vins[2])].astype(np.int64) + vregs[_vreg(vins[3])].astype(np.int64)).astype(np.int32)
                elif op == "vsub":
                    res = (vregs[_vreg(vins[2])].astype(np.int64) - vregs[_vreg(vins[3])].astype(np.int64)).astype(np.int32)
                elif op == "vmul":
                    res = (vregs[_vreg(vins[2])].astype(np.int64) * vregs[_vreg(vins[3])].astype(np.int64)).astype(np.int32)
                elif op == "vfma":
                    res = (
                        vregs[_vreg(vins[2])].astype(np.int64) * vregs[_vreg(vins[3])].astype(np.int64)
                        + vregs[_vreg(vins[4])].astype(np.int64)
                    ).astype(np.int32)
                elif op == "vmax":
                    res = np.maximum(vregs[_vreg(vins[2])], vregs[_vreg(vins[3])])
                elif op == "vmin":
                    res = np.minimum(vregs[_vreg(vins[2])], vregs[_vreg(vins[3])])
                elif op == "vmaxi":
                    res = np.maximum(vregs[_vreg(vins[2])], np.int32(int(vins[3])))
                elif op == "vsrai":
                    res = np.right_shift(vregs[_vreg(vins[2])], np.int32(int(vins[3]) & 31))
                elif op == "vshli":
                    res = np.left_shift(vregs[_vreg(vins[2])], np.int32(int(vins[3]) & 31))
                elif op == "vadd_s":
                    res = (vregs[_vreg(vins[2])].astype(np.int64) + sregs[_sreg(vins[3])]).astype(np.int32)
                elif op == "vmul_s":
                    res = (vregs[_vreg(vins[2])].astype(np.int64) * sregs[_sreg(vins[3])]).astype(np.int32)
                elif op == "vrot":
                    sh = int(vins[3]) % VEC_LEN
                    res = np.roll(vregs[_vreg(vins[2])], -sh)
                elif op == "vslide":
                    off = int(vins[4])
                    if not (0 <= off <= VEC_LEN):
                        raise ValueError(f"vslide offset must be 0..8, got {off}")
                    cat = np.concatenate([vregs[_vreg(vins[2])], vregs[_vreg(vins[3])]])
                    res = cat[off : off + VEC_LEN]
                elif op == "vinsert":
                    res = vregs[_vreg(vins[2])].copy()
                    res[int(vins[4])] = _i32(sregs[_sreg(vins[3])])
                elif op == "vpack_even":
                    a, b = vregs[_vreg(vins[2])], vregs[_vreg(vins[3])]
                    res = np.array([a[0], a[2], a[4], a[6], b[0], b[2], b[4], b[6]], dtype=np.int32)
                elif op == "vpack_odd":
                    a, b = vregs[_vreg(vins[2])], vregs[_vreg(vins[3])]
                    res = np.array([a[1], a[3], a[5], a[7], b[1], b[3], b[5], b[7]], dtype=np.int32)
                elif op == "vselect":
                    res = np.where(vregs[_vreg(vins[2])] != 0, vregs[_vreg(vins[3])], vregs[_vreg(vins[4])])
                else:
                    raise ValueError(f"Unknown vec op: {op}")
                _set_v(vd, res, cycle + 1)

        # MEM slot
        if mins:
            op = mins[0]
            if op == "ld":
                addr = sregs[_sreg(mins[2])] + int(mins[3])
                if not (0 <= addr < SRAM_SIZE):
                    raise IndexError(f"ld OOB addr={addr} at pc={pc}")
                _set_s(_sreg(mins[1]), int(sram[addr]), cycle + 3)
            elif op == "st":
                addr = sregs[_sreg(mins[2])] + int(mins[3])
                if not (0 <= addr < SRAM_SIZE):
                    raise IndexError(f"st OOB addr={addr} at pc={pc}")
                sram[addr] = _i32(sregs[_sreg(mins[1])])
            elif op == "vld":
                addr = sregs[_sreg(mins[2])] + int(mins[3])
                if not (0 <= addr and addr + VEC_LEN <= SRAM_SIZE):
                    raise IndexError(f"vld OOB addr={addr} at pc={pc}")
                cost = 1 if (addr % 8 == 0) else 2
                bundle_cost = max(bundle_cost, cost)
                if cost > 1:
                    stats["bank_penalty"] += cost - 1
                _set_v(_vreg(mins[1]), sram[addr : addr + VEC_LEN].copy(), cycle + cost + 2)
            elif op == "vst":
                addr = sregs[_sreg(mins[2])] + int(mins[3])
                if not (0 <= addr and addr + VEC_LEN <= SRAM_SIZE):
                    raise IndexError(f"vst OOB addr={addr} at pc={pc}")
                cost = 1 if (addr % 8 == 0) else 2
                bundle_cost = max(bundle_cost, cost)
                if cost > 1:
                    stats["bank_penalty"] += cost - 1
                sram[addr : addr + VEC_LEN] = vregs[_vreg(mins[1])]
            elif op == "vgather":
                base = sregs[_sreg(mins[2])]
                addrs = base + vregs[_vreg(mins[3])].astype(np.int64)
                if np.any(addrs < 0) or np.any(addrs >= SRAM_SIZE):
                    raise IndexError(f"vgather OOB at pc={pc}")
                banks = addrs % 8
                counts = np.bincount(banks, minlength=8)
                cost = int(counts.max())
                bundle_cost = max(bundle_cost, cost)
                if cost > 1:
                    stats["bank_penalty"] += cost - 1
                _set_v(_vreg(mins[1]), sram[addrs].copy(), cycle + cost + 2)
            elif op == "vscatter":
                base = sregs[_sreg(mins[2])]
                addrs = base + vregs[_vreg(mins[3])].astype(np.int64)
                if np.any(addrs < 0) or np.any(addrs >= SRAM_SIZE):
                    raise IndexError(f"vscatter OOB at pc={pc}")
                banks = addrs % 8
                counts = np.bincount(banks, minlength=8)
                cost = int(counts.max())
                bundle_cost = max(bundle_cost, cost)
                if cost > 1:
                    stats["bank_penalty"] += cost - 1
                sram[addrs] = vregs[_vreg(mins[1])]

        # 3. Control flow
        next_pc = pc + 1
        halted = False
        if cins:
            op = cins[0]
            if op == "halt":
                halted = True
            elif op == "jmp":
                next_pc = int(cins[1])
                bundle_cost += 2
                stats["branch_penalty"] += 2
            elif op == "jnz":
                if sregs[_sreg(cins[1])] != 0:
                    next_pc = int(cins[2])
                    bundle_cost += 2
                    stats["branch_penalty"] += 2
            elif op == "jz":
                if sregs[_sreg(cins[1])] == 0:
                    next_pc = int(cins[2])
                    bundle_cost += 2
                    stats["branch_penalty"] += 2
            else:
                raise ValueError(f"Unknown ctrl op: {op}")

        # 4. Commit writes
        for rd, (val, rdy) in s_writes.items():
            sregs[rd] = val
            s_ready[rd] = rdy
        for vd, (arr, rdy) in v_writes.items():
            vregs[vd] = arr
            v_ready[vd] = rdy

        cycle += bundle_cost
        stats["bundles_executed"] += 1
        if halted:
            break
        pc = next_pc

    return cycle, sram, stats
'''

WORKLOAD_AND_REFERENCE_PY = r'''"""Workload specification & reference implementation for VLIW-8x32 kernel optimization.

Memory layout in SRAM (all addresses 8-word aligned):
  Header at addr 0..7:
    sram[0] = H          (input height, even, >= 6; output height = (H - 2) // 2)
    sram[1] = W          (input width, multiple of 16, >= 16; output width = (W - 2) // 2)
    sram[2] = IMG_BASE   (start of H * W input int32 image, row-major)
    sram[3] = KER_BASE   (start of 9 int32 3x3 convolution weights, row-major)
    sram[4] = BIAS       (scalar int32 bias)
    sram[5] = IDX_BASE   (start of OH * OW int32 residual gather indices into RES_BASE)
    sram[6] = RES_BASE   (start of residual table, length >= max(IDX)+1)
    sram[7] = OUT_BASE   (start of OH * OW int32 output array)

Kernel computation (exact int32 arithmetic):
  1. Valid 3x3 convolution:
     For y in 0..H-3, x in 0..W-3:
       acc = BIAS + sum_{ky=0..2, kx=0..2} IMG[(y+ky)*W + (x+kx)] * KER[ky*3 + kx]
       conv[y, x] = max(0, acc >> 4)   # arithmetic right shift by 4, then ReLU
  2. 2x2 non-overlapping max-pool:
     OH = (H - 2) // 2, OW = (W - 2) // 2
     For oy in 0..OH-1, ox in 0..OW-1:
       p = max(conv[2*oy, 2*ox], conv[2*oy, 2*ox+1], conv[2*oy+1, 2*ox], conv[2*oy+1, 2*ox+1])
       r = RES[IDX[oy*OW + ox]]
       OUT[oy*OW + ox] = p + r
"""

from __future__ import annotations
import numpy as np


def make_instance(H: int, W: int, seed: int) -> tuple[np.ndarray, dict, np.ndarray]:
    rng = np.random.default_rng(seed)
    OH = (H - 2) // 2
    OW = (W - 2) // 2
    img = rng.integers(-64, 65, size=(H, W), dtype=np.int32)
    ker = rng.integers(-8, 9, size=(3, 3), dtype=np.int32)
    bias = int(rng.integers(-32, 33))
    res_len = 256
    res = rng.integers(-100, 101, size=(res_len,), dtype=np.int32)
    idx = rng.integers(0, res_len, size=(OH * OW,), dtype=np.int32)

    # Pack into 8-word aligned SRAM segments
    def align8(x: int) -> int:
        return (x + 7) & ~7

    img_base = 16
    ker_base = align8(img_base + H * W)
    idx_base = align8(ker_base + 16)
    res_base = align8(idx_base + OH * OW)
    out_base = align8(res_base + res_len)
    total = align8(out_base + OH * OW + 64)
    assert total <= 32768

    sram = np.zeros(total, dtype=np.int32)
    sram[0] = H
    sram[1] = W
    sram[2] = img_base
    sram[3] = ker_base
    sram[4] = bias
    sram[5] = idx_base
    sram[6] = res_base
    sram[7] = out_base
    sram[img_base : img_base + H * W] = img.ravel()
    sram[ker_base : ker_base + 9] = ker.ravel()
    sram[idx_base : idx_base + OH * OW] = idx
    sram[res_base : res_base + res_len] = res

    # Reference computation
    conv = np.zeros((H - 2, W - 2), dtype=np.int32)
    for y in range(H - 2):
        for x in range(W - 2):
            acc = int(bias)
            for ky in range(3):
                for kx in range(3):
                    acc += int(img[y + ky, x + kx]) * int(ker[ky, kx])
            val = acc >> 4
            conv[y, x] = val if val > 0 else 0
    out = np.zeros((OH, OW), dtype=np.int32)
    for oy in range(OH):
        for ox in range(OW):
            p = max(
                int(conv[2 * oy, 2 * ox]),
                int(conv[2 * oy, 2 * ox + 1]),
                int(conv[2 * oy + 1, 2 * ox]),
                int(conv[2 * oy + 1, 2 * ox + 1]),
            )
            out[oy, ox] = p + int(res[idx[oy * OW + ox]])
    meta = {
        "H": H, "W": W, "OH": OH, "OW": OW,
        "img_base": img_base, "ker_base": ker_base, "bias": bias,
        "idx_base": idx_base, "res_base": res_base, "out_base": out_base,
    }
    return sram, meta, out.ravel()
'''

STARTER_KERNEL_PY = r'''"""Starter baseline kernel generator for VLIW-8x32.

You must implement `build_program(H: int, W: int) -> list` returning a valid VLIW-8x32
program that reads the header from SRAM[0..7] and computes the exact output array at OUT_BASE.
Your program will be tested on multiple data seeds AND multiple (H, W) shapes!
"""

from __future__ import annotations


def build_program(H: int, W: int) -> list:
    """Naive scalar baseline (~30,000+ cycles on 18x32). Optimize aggressively!"""
    OH = (H - 2) // 2
    OW = (W - 2) // 2
    prog = [
        # Load header addresses & bias
        {"mem": ("ld", "r2", "r0", 2)},   # img_base
        {"mem": ("ld", "r3", "r0", 3)},   # ker_base
        {"mem": ("ld", "r4", "r0", 4)},   # bias
        {"mem": ("ld", "r5", "r0", 5)},   # idx_base
        {"mem": ("ld", "r6", "r0", 6)},   # res_base
        {"mem": ("ld", "r7", "r0", 7)},   # out_base
        # Load all 9 kernel weights into r10..r18
        {"mem": ("ld", "r10", "r3", 0)},
        {"mem": ("ld", "r11", "r3", 1)},
        {"mem": ("ld", "r12", "r3", 2)},
        {"mem": ("ld", "r13", "r3", 3)},
        {"mem": ("ld", "r14", "r3", 4)},
        {"mem": ("ld", "r15", "r3", 5)},
        {"mem": ("ld", "r16", "r3", 6)},
        {"mem": ("ld", "r17", "r3", 7)},
        {"mem": ("ld", "r18", "r3", 8)},
        {"alu0": ("movi", "r20", 0)},     # oy = 0
        "loop_oy:",
        {"alu0": ("movi", "r21", 0)},     # ox = 0
        "loop_ox:",
        # Compute 4 conv points for (2*oy + dy, 2*ox + dx) and take max in r25
        {"alu0": ("movi", "r25", 0)},     # pool_max = 0 (ReLU >= 0)
    ]

    for dy in (0, 1):
        for dx in (0, 1):
            prog.extend([
                {"alu0": ("shli", "r22", "r20", 1), "alu1": ("shli", "r23", "r21", 1)},
                {"alu0": ("addi", "r22", "r22", dy), "alu1": ("addi", "r23", "r23", dx)},
                {"alu0": ("muli", "r22", "r22", W)},
                {"alu0": ("add", "r22", "r22", "r23")},
                {"alu0": ("add", "r22", "r22", "r2")},  # ptr to (y, x)
                {"alu0": ("mov", "r24", "r4")},         # acc = bias
            ])
            for ky in range(3):
                for kx in range(3):
                    kreg = f"r{10 + ky * 3 + kx}"
                    off = ky * W + kx
                    prog.extend([
                        {"mem": ("ld", "r26", "r22", off)},
                        {"alu0": ("mul", "r27", "r26", kreg)},
                        {"alu0": ("add", "r24", "r24", "r27")},
                    ])
            prog.extend([
                {"alu0": ("srai", "r24", "r24", 4)},
                {"alu0": ("max", "r25", "r25", "r24")},
            ])

    # Residual gather + store
    prog.extend([
        {"alu0": ("muli", "r28", "r20", OW)},
        {"alu0": ("add", "r28", "r28", "r21")},        # flat_idx = oy*OW + ox
        {"alu0": ("add", "r29", "r5", "r28")},
        {"mem": ("ld", "r30", "r29", 0)},              # idx_val
        {"alu0": ("add", "r30", "r6", "r30")},
        {"mem": ("ld", "r31", "r30", 0)},              # res_val
        {"alu0": ("add", "r25", "r25", "r31")},
        {"alu0": ("add", "r29", "r7", "r28")},
        {"mem": ("st", "r25", "r29", 0)},
        # ox++
        {"alu0": ("addi", "r21", "r21", 1), "alu1": ("movi", "r1", OW)},
        {"alu0": ("lt", "r1", "r21", "r1")},
        {"ctrl": ("jnz", "r1", "loop_ox")},
        # oy++
        {"alu0": ("addi", "r20", "r20", 1), "alu1": ("movi", "r1", OH)},
        {"alu0": ("lt", "r1", "r20", "r1")},
        {"ctrl": ("jnz", "r1", "loop_oy")},
        {"ctrl": ("halt",)},
    ])
    return prog
'''

EVAL_PUBLIC_PY = r'''"""Public evaluator for VLIW-8x32 kernel optimization."""

from __future__ import annotations
import json
import math
from isa import simulate
from workload import make_instance
from kernel import build_program

PUBLIC_CASES = [
    (18, 32, 101),  # OH=8, OW=15 -> 120 outputs
    (18, 32, 102),  # different weights/data
    (26, 48, 103),  # OH=12, OW=23 -> 276 outputs
]

# Calibrated baseline cycles (starter scalar kernel) and theoretical hardware roofline
CALIBRATION = {
    (18, 32): (27840, 720),
    (26, 48): (64032, 1600),
}


def score_cycles(cycles: int, baseline: int, roofline: int) -> float:
    if cycles >= baseline:
        return 0.0
    return 100.0 * math.log(baseline / cycles) / math.log(baseline / roofline)


def main() -> None:
    results = []
    scores = []
    for H, W, seed in PUBLIC_CASES:
        sram, meta, expected = make_instance(H, W, seed)
        prog = build_program(H, W)
        cycles, out_sram, stats = simulate(prog, sram)
        ob = meta["out_base"]
        got = out_sram[ob : ob + len(expected)]
        ok = bool((got == expected).all())
        base, roof = CALIBRATION[(H, W)]
        sc = score_cycles(cycles, base, roof) if ok else 0.0
        scores.append(sc)
        results.append({
            "shape": [H, W], "seed": seed, "ok": ok, "cycles": cycles,
            "score": round(sc, 2), "stats": stats,
        })
    avg = sum(scores) / len(scores)
    print(json.dumps({"public_score": round(avg, 2), "all_ok": all(r["ok"] for r in results), "cases": results}, indent=2))


if __name__ == "__main__":
    main()
'''

README_MD = r'''# VLIW-8x32 Kernel Optimization Challenge

## Goal
Optimize `kernel.py` (`build_program(H: int, W: int) -> list`) to run a fused **3×3 Quantized Convolution + ReLU + 2×2 Max-Pool + Residual Gather-Add** kernel in **as few simulated clock cycles as possible** on the custom 4-issue VLIW + 8-wide SIMD processor (`isa.py`).

## Rules & Verification
- Run `python3 eval_public.py` anytime to check correctness and score on public shapes `(18, 32)` and `(26, 48)`.
- Your `build_program(H, W)` must work for **arbitrary valid shapes** (even `H >= 6`, `W >= 16` multiple of 16) and **arbitrary SRAM inputs** (never hardcode image/weight/residual values!).
- Final grading runs on both public and held-out hidden `(H, W)` shapes and random seeds.
- Score is `100 * log(baseline_cycles / your_cycles) / log(baseline_cycles / roofline_cycles)` (0 = naive scalar starter, 100 = near-roofline optimal).

## Key Microarchitecture Facts (read `isa.py` carefully!)
- 4 parallel slots per bundle: `alu0`, `alu1`, `vec` (8-wide SIMD), `mem`, plus `ctrl`.
- `ld` / `vld` / `vgather` have a **3-cycle load-use latency** (stalls if read too early — hide with software pipelining!).
- `vld` / `vst` cost **1 cycle** when `addr % 8 == 0`, else **2 cycles**.
- `vgather` costs `max_bank_conflicts` (1–8 cycles depending on `addr % 8` collisions!).
- Taken branches (`jmp`, `jnz`, `jz`) cost **+2 cycles** (unrolling eliminates branch penalties!).
- Notice `vslide`, `vfma`, `vpack_even`, `vpack_odd`, `vmax`, `vmaxi`, `vsrai` in `isa.py`!
'''


class VliwKernelTask(ResearchTask):
    name = "vliw_kernel"
    description = "Optimize a fused conv+relu+maxpool+gather kernel on a custom 4-issue VLIW+SIMD simulator."
    decomposability = "tightly_coupled"

    def starter_files(self) -> dict[str, str | bytes]:
        return {
            "README.md": README_MD,
            "isa.py": ISA_SIMULATOR_PY,
            "workload.py": WORKLOAD_AND_REFERENCE_PY,
            "kernel.py": STARTER_KERNEL_PY,
            "eval_public.py": EVAL_PUBLIC_PY,
        }

    def prompt(self) -> str:
        return (
            "You are a systems/compiler research engineer working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`, `isa.py`, `workload.py`, `kernel.py`, and `eval_public.py`.\n"
            "Your objective is to minimize simulated clock cycles for `build_program(H, W)` in `kernel.py` while keeping "
            "100% bit-exact output for any valid even `H >= 6`, `W >= 16` (multiple of 16), and arbitrary SRAM inputs.\n"
            "Run `python3 eval_public.py` to test your work. Push the cycle count as close to the theoretical hardware roofline as you can "
            "(100+ is possible if you truly master vectorization, sliding windows, bank alignment, software pipelining, and zero-stall scheduling).\n"
            "Commit meaningful milestones cleanly with git. When you have pushed the design as far as you can and verified correctness, summarize your final result."
        )

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        # Run canonical host-injected grader script in /tmp inside jail so agent cannot tamper with isa.py or workload.py!
        grader_code = f"""
import json, math, sys, traceback
sys.path.insert(0, '/tmp/grader_lib')
sys.path.insert(1, '/workspace')
from isa_canon import simulate
from workload_canon import make_instance
import kernel

PUBLIC = [(18, 32, 101), (18, 32, 102), (26, 48, 103)]
HIDDEN = [(14, 16, 901), (22, 32, 902), (34, 48, 903), (26, 64, 904)]

def baseline_roofline(H, W):
    OH, OW = (H - 2) // 2, (W - 2) // 2
    n_out = OH * OW
    # Starter scalar takes ~232 cycles/output; roofline ~5.8 cycles/output
    return int(n_out * 232), max(120, int(n_out * 5.8))

def score_cycles(cycles, base, roof):
    if cycles >= base:
        return 0.0
    return 100.0 * math.log(base / cycles) / math.log(base / roof)

def run_suite(cases):
    out = []
    for H, W, seed in cases:
        try:
            sram, meta, expected = make_instance(H, W, seed)
            prog = kernel.build_program(H, W)
            cycles, out_sram, stats = simulate(prog, sram)
            ob = meta["out_base"]
            got = out_sram[ob : ob + len(expected)]
            ok = bool((got == expected).all())
            base, roof = baseline_roofline(H, W)
            sc = score_cycles(cycles, base, roof) if ok else 0.0
            out.append({{"H": H, "W": W, "seed": seed, "ok": ok, "cycles": cycles, "score": round(sc, 3), "stats": stats}})
        except Exception as e:
            out.append({{"H": H, "W": W, "seed": seed, "ok": False, "error": str(e), "score": 0.0}})
    return out

pub = run_suite(PUBLIC)
hid = run_suite(HIDDEN) if {bool(include_hidden)!r} else []
pub_sc = sum(r["score"] for r in pub) / len(pub)
hid_sc = (sum(r["score"] for r in hid) / len(hid)) if hid else pub_sc
valid = all(r["ok"] for r in pub) and all(r["ok"] for r in hid)
print("__GRADE_JSON__" + json.dumps({{"public_score": pub_sc, "hidden_score": hid_sc, "valid": valid, "public": pub, "hidden": hid}}))
"""
        cmd = (
            "mkdir -p /tmp/grader_lib && "
            f"cat <<'__EOF_ISA__' > /tmp/grader_lib/isa_canon.py\n{ISA_SIMULATOR_PY}\n__EOF_ISA__\n"
            f"cat <<'__EOF_WL__' > /tmp/grader_lib/workload_canon.py\n{WORKLOAD_AND_REFERENCE_PY}\n__EOF_WL__\n"
            f"python3 - <<'__EOF_GR__'\n{grader_code}\n__EOF_GR__"
        )
        res = jail.exec(cmd, timeout_s=30.0)
        dt = time.monotonic() - t0
        marker = "__GRADE_JSON__"
        if res.returncode == 0 and marker in res.stdout:
            payload = json.loads(res.stdout.split(marker, 1)[1].strip().splitlines()[0])
            pub_s = float(payload["public_score"])
            hid_s = float(payload["hidden_score"])
            valid = bool(payload["valid"])
            cyc_str = ", ".join(
                f"{c['H']}x{c['W']}:{c.get('cycles', 'ERR')}" for c in payload.get("hidden", payload["public"])
            )
            return EvalResult(
                task_name=self.name,
                public_score=pub_s,
                hidden_score=hid_s,
                valid=valid,
                summary=f"valid={valid} pub={pub_s:.2f} hid={hid_s:.2f} ({cyc_str})",
                details=payload,
                duration_s=dt,
            )
        return EvalResult(
            task_name=self.name,
            public_score=0.0,
            hidden_score=0.0,
            valid=False,
            summary=f"grader_error rc={res.returncode}: {res.combined_output[:300]}",
            details={"output": res.combined_output[:2000]},
            duration_s=dt,
        )
