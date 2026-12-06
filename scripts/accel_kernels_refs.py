"""Generate the host-only "quick" and "strong" Kestrel-8 reference solutions for the accel_kernels task.

quick  = what a fast agent writes: straightforward 8-lane vectorisation, DMA everything in, compute, DMA out; no
         unrolling / software pipelining / bank-aware layout / DMA overlap.
strong = careful hand-scheduled versions (unrolled, software-pipelined, bank-conflict-free layouts, DMA overlapped
         with compute where it pays). These set the credit targets (target cycles = 0.8 x strong cycles).

Usage: uv run python scripts/accel_kernels_refs.py   # (re)writes src/ttc_autoresearch/evals/data/accel_kernels/refs/
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from accel_kernels_sched import sched  # noqa: E402

REFS = Path(__file__).resolve().parents[1] / "src/ttc_autoresearch/evals/data/accel_kernels/refs"
QUICK: dict[str, str] = {}
STRONG: dict[str, str] = {}


# ================================================================================================================ dot
QUICK["dot"] = """# dot (quick vectorised): s1=x, s2=y, s3=out, s4=n
    li s10, 0 | li s11, 8192
    dload s10, s1, s4, 0
    dload s11, s2, s4, 0
    shr s6, s4, 3
    dwait 0
loop:
    vld v1, [s10] | vld v2, [s11] | add s10, s10, 8 | add s11, s11, 8
    sub s6, s6, 1
    vmac v0, v1, v2 | bnz s6, loop
    vrsum s5, v0
    li s12, 16384
    st s5, [s12]
    dstore s3, s12, 1, 1
    halt
"""


STRONG_DOT = """# dot (strong): s1=x, s2=y, s3=out, s4=n
.equ X, 0
.equ Y, 8200
.equ D, 4
    li s28, X | li s29, Y
    add s20, s4, 255 | li s21, 0          # s20 = number of 256-element chunks, s21 = chunk being computed
    shr s20, s20, 8 | li s22, 0           # s22 = next chunk to issue
    mov s23, s1 | mov s24, s2             # DRAM issue pointers
    mov s25, s4 | li s30, 0               # s25 = words left to issue, s30 = scratchpad offset of next issue
pro:                                      # issue chunks 0..D-1
    min s26, s25, 256 | and s27, s22, 7
    add s9, s28, s30 | add s8, s29, s30
    dload s9, s23, s26, s27 | add s22, s22, 1 | sub s25, s25, s26
    dload s8, s24, s26, s27 | add s23, s23, 256 | add s24, s24, 256
    slt s7, s22, D | slt s6, s0, s25
    and s7, s7, s6 | add s30, s30, 256
    bnz s7, pro
    li s14, 0                             # s14 = scratchpad offset of chunk being computed
    mov s15, s4                           # s15 = elements left to compute
chunk:
    and s27, s21, 7 | min s16, s15, 256
    dwait s27 | add s11, s28, s14 | add s12, s29, s14
    bz s25, noissue
    min s26, s25, 256 | and s27, s22, 7
    add s9, s28, s30 | add s8, s29, s30
    dload s9, s23, s26, s27 | add s22, s22, 1 | sub s25, s25, s26
    dload s8, s24, s26, s27 | add s23, s23, 256 | add s24, s24, 256
    add s30, s30, 256
noissue:
    vld v4, [s11] | vld v8, [s12] | shr s13, s16, 5 | sub s15, s15, s16
    vld v5, [s11+8] | vld v9, [s12+8] | sub s13, s13, 1 | add s14, s14, 256
    vld v6, [s11+16] | vld v10, [s12+16]
    vld v7, [s11+24] | vld v11, [s12+24]
grp:
BODY
    vmac v0, v4, v8 | vmac v1, v5, v9 | add s21, s21, 1
    vmac v2, v6, v10 | vmac v3, v7, v11 | bnz s15, chunk
    vadd v0, v0, v1 | vadd v2, v2, v3
    vadd v0, v0, v2
    vrsum s5, v0
    li s12, 16384
    st s5, [s12]
    dstore s3, s12, 1, 1
    halt
"""


def dot_strong() -> str:
    body = sched([
        "vmac v0, v4, v8", "vmac v1, v5, v9", "vmac v2, v6, v10", "vmac v3, v7, v11",
        "vld v4, [s11+32] @x", "vld v8, [s12+32] @y", "vld v5, [s11+40] @x", "vld v9, [s12+40] @y",
        "vld v6, [s11+48] @x", "vld v10, [s12+48] @y", "vld v7, [s11+56] @x", "vld v11, [s12+56] @y",
        "add s11, s11, 32", "add s12, s12, 32", "sub s13, s13, 1", "bnz s13, grp",
    ])
    return STRONG_DOT.replace("BODY\n", body)


STRONG["dot"] = dot_strong()


# =============================================================================================================== gemv
QUICK["gemv"] = """# gemv (quick vectorised): s1=A, s2=x, s3=y, s4=m, s5=n
    mul s12, s4, s5 | li s10, 0
    li s11, 16384 | li s13, 16640
    dload s10, s1, s12, 0
    dload s11, s2, s5, 0
    mov s20, s10 | mov s21, s4
    mov s22, s13 | shr s9, s5, 3
    dwait 0
row:
    vsub v0, v0, v0 | mov s23, s11 | mov s24, s9
col:
    vld v1, [s20] | vld v2, [s23] | add s20, s20, 8 | add s23, s23, 8
    sub s24, s24, 1
    vmac v0, v1, v2 | bnz s24, col
    vrsum s6, v0 | sub s21, s21, 1
    st s6, [s22] | add s22, s22, 1 | bnz s21, row
    dstore s3, s13, s4, 1
    halt
"""

GEMV_STRONG = """# gemv (strong): s1=A, s2=x, s3=y, s4=m, s5=n
# rows of 4-row groups live at GB + h*G + r*S, with S/8 odd (4 rows of a group in 4 distinct banks), every group
# 64-word aligned, x at 32 (mod 64) so it never shares a bank with the group's rows; DMA runs L groups ahead.
.equ X, 32
.equ GB, 320
.equ YB, 30000
.equ L, 3
    shr s6, s5, 3 | li s28, X                 # s6 = vectors per row
    and s8, s6, 1 | dload s28, s2, s5, 0
    seq s8, s8, 0 | shr s25, s4, 2            # s25 = number of groups
    shl s8, s8, 3 | shr s26, s6, 1            # s26 = vector pairs per row
    add s7, s5, s8 | and s27, s6, 1           # s7 = S, s27 = odd vector count?
    shl s9, s7, 2 | sub s26, s26, 1
    add s9, s9, 63 | li s29, YB
    and s9, s9, -64 | li s20, 0               # s9 = G, s20 = next group to issue
    li s21, GB | mov s22, s1                  # s21 = spm address of next issued group, s22 = DRAM row pointer
    li s24, 0 | li s23, GB                    # s24 = group being computed, s23 = its spm address
issue0:
ISSUE
    slt s17, s20, L | slt s18, s20, s25
    and s17, s17, s18
    bnz s17, issue0
group:
    and s16, s24, 7
    dwait s16 | slt s18, s20, s25
    bz s18, noissue
ISSUE
noissue:
    mov s10, s23 | add s11, s23, s7
    add s12, s11, s7 | li s14, X
    add s13, s12, s7 | vsub v0, v0, v0 | vsub v1, v1, v1
    vsub v2, v2, v2 | vsub v3, v3, v3
    bz s27, even
    vld v4, [s14] | vld v5, [s10] | add s14, s14, 8 | add s10, s10, 8
    vld v6, [s11] | vld v7, [s12] | add s11, s11, 8
    vld v8, [s13] | add s12, s12, 8 | add s13, s13, 8
    nop
    nop
    nop
    vmac v0, v4, v5 | vmac v1, v4, v6
    vmac v2, v4, v7 | vmac v3, v4, v8
even:
PRO
pair:
BODY
EPI
    add s24, s24, 1 | add s23, s23, s9
    sub s19, s24, s25
    bnz s19, group
    dstore s3, s29, s4, 7
    halt
"""


def gemv_strong() -> str:
    issue = sched([
        "and s16, s20, 7", "dload s21, s22, s5, s16", "add s15, s21, s7", "add s22, s22, s5",
        "dload s15, s22, s5, s16", "add s15, s15, s7", "add s22, s22, s5",
        "dload s15, s22, s5, s16", "add s15, s15, s7", "add s22, s22, s5",
        "dload s15, s22, s5, s16", "add s22, s22, s5", "add s20, s20, 1", "add s21, s21, s9",
    ])
    rows = ["s10", "s11", "s12", "s13"]

    def loads(off):  # x in v4/v9, rows in v5..v8 / v10..v13
        ops = [f"vld v4, [s14+{off}] @x", f"vld v9, [s14+{off + 8}] @x"]
        for r in range(4):
            ops += [f"vld v{5 + r}, [{rows[r]}+{off}] @r", f"vld v{10 + r}, [{rows[r]}+{off + 8}] @r"]
        return ops

    macs = [f"vmac v{r}, v4, v{5 + r}" for r in range(4)] + [f"vmac v{r}, v9, v{10 + r}" for r in range(4)]
    adv = ["add s14, s14, 16"] + [f"add {r}, {r}, 16" for r in rows]
    pro = sched(loads(0) + adv)
    body = sched(macs + loads(0) + adv + ["sub s26, s26, 1", "bnz s26, pair"])
    epi = sched(macs + ["vrsum s15, v0", "vrsum s16, v1", "vrsum s17, v2", "vrsum s18, v3",
                        "shl s19, s24, 2", "add s19, s19, s29",
                        "st s15, [s19] @y", "st s16, [s19+1] @y", "st s17, [s19+2] @y", "st s18, [s19+3] @y",
                        "shr s26, s6, 1", "sub s26, s26, 1"])
    return (GEMV_STRONG.replace("ISSUE\n", issue).replace("PRO\n", pro).replace("BODY\n", body)
            .replace("EPI\n", epi))


STRONG["gemv"] = gemv_strong()


# =============================================================================================================== gemm
QUICK["gemm"] = """# gemm (quick vectorised): s1=A (MxK), s2=B (KxN), s3=C (MxN), s4=M, s5=N, s6=K
    li s10, 0 | li s11, 1024
    li s12, 2048 | mul s13, s4, s6
    mul s14, s6, s5
    dload s10, s1, s13, 0
    dload s11, s2, s14, 0
    mul s15, s4, s5
    mov s20, s10 | mov s21, s4         # s20 = &A[i][0], s21 = rows left
    mov s22, s12 | shr s28, s5, 3      # s22 = &C[i][j], s28 = vectors per row
    dwait 0
iloop:
    mov s23, s11 | mov s24, s28        # s23 = &B[0][j]
jloop:
    vsub v0, v0, v0 | mov s25, s20
    mov s26, s23 | mov s27, s6
kloop:
    ld s8, [s25] | vld v1, [s26] | add s25, s25, 1 | add s26, s26, s5
    sub s27, s27, 1
    vmac v0, v1, s8 | bnz s27, kloop
    vst v0, [s22] | add s22, s22, 8 | add s23, s23, 8
    sub s24, s24, 1
    bnz s24, jloop
    add s20, s20, s6 | sub s21, s21, 1
    bnz s21, iloop
    dstore s3, s12, s15, 1
    halt
"""


def gemm_strong() -> str:
    # 8x8 output blocks (8 accumulators), A scalars as vmac scalar operands, k-loop software-pipelined two k at a
    # time; one specialised copy per K (row offsets of A become immediates).
    out = ["# gemm (strong): s1=A (MxK), s2=B (KxN), s3=C (MxN), s4=M, s5=N, s6=K",
           ".equ AB, 0", ".equ BB, 1032", ".equ CB, 2120",
           "    li s10, AB | li s11, BB",
           "    mul s13, s4, s6 | mul s14, s6, s5",
           "    dload s10, s1, s13, 0 | li s12, CB",
           "    dload s11, s2, s14, 0 | add s15, s5, s5",
           "    dwait 0 | li s12, 0",
           "    seq s9, s6, 8", "    bnz s9, k8", "    seq s9, s6, 16", "    bnz s9, k16",
           "    seq s9, s6, 24", "    bnz s9, k24", "    j k32"]
    for K in (8, 16, 24, 32):
        def loads():
            ops = ["vld v8, [s8] @b", "vld v9, [s14] @b"]
            for r in range(8):
                ops += [f"ld s{16 + r}, [s7+{r * K}] @a", f"ld s{24 + r}, [s7+{r * K + 1}] @a"]
            return ops + ["add s7, s7, 2", "add s8, s8, s15", "add s14, s14, s15"]
        macs = [f"vmac v{r}, v8, s{16 + r}" for r in range(8)] + [f"vmac v{r}, v9, s{24 + r}" for r in range(8)]
        out.append(f"k{K}:")
        out.append(f"    li s13, AB | li s10, CB")        # s13 = &A[i][0], s10 = &C[i][0]
        out.append(f"i{K}:")
        out.append(f"    li s11, BB | mov s1, s10")       # s11 = &B[0][j], s1 = &C[i][j]
        out.append(f"j{K}:")
        out.append(sched(["vsub v0, v0, v0", "vsub v1, v1, v1", "vsub v2, v2, v2", "vsub v3, v3, v3",
                          "vsub v4, v4, v4", "vsub v5, v5, v5", "vsub v6, v6, v6", "vsub v7, v7, v7",
                          "mov s7, s13", "mov s8, s11", "add s14, s11, s5", f"li s9, {K // 2 - 1}", "--"]
                         + loads()).rstrip("\n"))
        out.append(f"b{K}:")
        out.append(sched(macs + loads() + ["sub s9, s9, 1", f"bnz s9, b{K}"]).rstrip("\n"))
        st = []
        for r in range(8):
            st += [f"vst v{r}, [s2] @c", "add s2, s2, s5"]
        out.append(sched(["mov s2, s1"] + macs + st + ["add s11, s11, 8", "add s1, s1, 8",
                                                       "sub s9, s11, s5", f"sub s9, s9, {1032}", f"bnz s9, j{K}"])
                   .rstrip("\n"))
        out.append(sched([f"add s13, s13, {8 * K}", "shl s9, s5, 3", "add s10, s10, s9", "add s12, s12, 8",
                          "sub s9, s12, s4", f"bnz s9, i{K}"]).rstrip("\n"))
        out.append("    j done")
    out += ["done:", "    mul s9, s4, s5 | li s10, CB", "    dstore s3, s10, s9, 1", "    halt"]
    return "\n".join(out) + "\n"


STRONG["gemm"] = gemm_strong()


# ============================================================================================================ conv3x3
PAD_PROLOGUE = """    add s6, {W}, 2                     # P = W + 2 (padded row stride)
    mov s12, {img} | mov s15, {H}
    add s16, s6, 1                     # &pad[1][1]
pad_loop:
    dload s16, s12, {W}, 0 | add s16, s16, s6 | add s12, s12, {W}
    sub s15, s15, 1
    bnz s15, pad_loop
"""

QUICK["conv3x3"] = """# conv3x3 (quick vectorised): s1=img, s2=w, s3=out, s4=H, s5=W
.equ WB, 8000
.equ OB, 8192
""" + PAD_PROLOGUE.format(img="s1", H="s4", W="s5") + """    li s7, WB
    dload s7, s2, 9, 0
    dwait 0
    ld s20, [s7+0] | ld s21, [s7+1]
    ld s22, [s7+2] | ld s23, [s7+3]
    ld s24, [s7+4] | ld s25, [s7+5]
    ld s26, [s7+6] | ld s27, [s7+7]
    ld s28, [s7+8]
    li s12, 0 | li s13, OB
    mov s15, s4 | shr s29, s5, 3
iloop:
    mov s14, s29
jloop:
    add s16, s12, s6 | vsub v0, v0, v0
    add s17, s16, s6
    vld v1, [s12] | vld v2, [s12+1]
    vld v3, [s12+2] | vld v4, [s16]
    vld v5, [s16+1] | vld v6, [s16+2]
    vld v7, [s17] | vld v8, [s17+1]
    vld v9, [s17+2]
    vmac v0, v1, s20
    vmac v0, v2, s21
    vmac v0, v3, s22
    vmac v0, v4, s23
    vmac v0, v5, s24
    vmac v0, v6, s25
    vmac v0, v7, s26
    vmac v0, v8, s27
    vmac v0, v9, s28
    vadd v0, v0, 64
    vsra v0, v0, 7
    vmax v0, v0, 0
    vmin v0, v0, 255
    vst v0, [s13] | add s13, s13, 8 | add s12, s12, 8
    sub s14, s14, 1
    bnz s14, jloop
    add s12, s12, 2 | sub s15, s15, 1
    bnz s15, iloop
    mul s9, s4, s5 | li s13, OB
    dstore s3, s13, s9, 1
    halt
"""


def stencil_strong(kind: str) -> str:
    """conv3x3 / median3x3: flattened over the padded image (window top-left q = i*P + j, junk columns j >= W are
    computed but never stored), 4 output vectors per iteration, output rows leave by DMA from a P-strided buffer."""
    if kind == "conv":
        hdr = "# conv3x3 (strong): s1=img, s2=w, s3=out, s4=H, s5=W"
        img, outr, H, W = "s1", "s3", "s4", "s5"
    else:
        hdr = "# median3x3 (strong): s1=img, s2=out, s3=H, s4=W"
        img, outr, H, W = "s1", "s2", "s3", "s4"
    out = [hdr, ".equ WB, 8000", ".equ OB, 12000", PAD_PROLOGUE.format(img=img, H=H, W=W).rstrip("\n")]
    if kind == "conv":
        out += ["    li s7, WB", "    dload s7, s2, 9, 0"]
    out += ["    dwait 0"]
    if kind == "conv":
        out += ["    ld s20, [s7+0] | ld s21, [s7+1]", "    ld s22, [s7+2] | ld s23, [s7+3]",
                "    ld s24, [s7+4] | ld s25, [s7+5]", "    ld s26, [s7+6] | ld s27, [s7+7]", "    ld s28, [s7+8]"]
    # groups = ceil(H*P / 32)
    out += [f"    mul s9, {H}, s6 | li s12, 0", "    add s9, s9, 31 | li s13, OB", "    shr s9, s9, 5",
            "    add s16, s12, s6", "    add s17, s16, s6", "grp:"]
    taps = [("s12", 0), ("s12", 1), ("s12", 2), ("s16", 0), ("s16", 1), ("s16", 2), ("s17", 0), ("s17", 1),
            ("s17", 2)]
    ops: list[str] = []
    if kind == "conv":
        n = 0
        for t, (base, o) in enumerate(taps):      # tap-major: the 8 accumulation chains interleave
            for u in range(4):
                a, b = f"v{2 * u}", f"v{2 * u + 1}"
                tmp = f"v{8 + n % 8}"
                n += 1
                ops.append(f"vld {tmp}, [{base}+{o + 8 * u}] @in")
                acc = a if t % 2 == 0 else b
                if t < 2:
                    ops.append(f"vmul {acc}, {tmp}, s{20 + t}")
                else:
                    ops.append(f"vmac {acc}, {tmp}, s{20 + t}")
        for u in range(4):
            a, b = f"v{2 * u}", f"v{2 * u + 1}"
            ops += [f"vadd {a}, {a}, {b}", f"vadd {a}, {a}, 64", f"vsra {a}, {a}, 7", f"vmax {a}, {a}, 0",
                    f"vmin {a}, {a}, 255", f"vst {a}, [s13+{8 * u}] @out"]
    else:
        net = [(1, 2), (4, 5), (7, 8), (0, 1), (3, 4), (6, 7), (1, 2), (4, 5), (7, 8), (0, 3), (5, 8), (4, 7),
               (3, 6), (1, 4), (2, 5), (4, 7), (4, 2), (6, 4), (4, 2)]
        # 2 output vectors at a time (9 registers each would not fit 4); pruned network: only ops feeding p[4]
        for u in range(4):
            regs = [f"v{(u % 2) * 8 + t}" if t < 8 else "v" for t in range(9)]
            regs = [f"v{(u % 2) * 8 + t}" for t in range(8)]
            ops += []
        ops = []
    out.append(sched(ops + ["add s12, s12, 32", "add s16, s16, 32", "add s17, s17, 32", "add s13, s13, 32",
                            "sub s9, s9, 1", "bnz s9, grp"]).rstrip("\n"))
    out += [f"    li s13, OB | mov s15, {H}", f"    mov s14, {outr}",
            "orow:", f"    dstore s14, s13, {W}, 1 | add s13, s13, s6 | add s14, s14, {W}",
            "    sub s15, s15, 1", "    bnz s15, orow", "    halt"]
    return "\n".join(out) + "\n"


STRONG["conv3x3"] = stencil_strong("conv")


# ========================================================================================================== median3x3
QUICK["median3x3"] = """# median3x3 (quick vectorised): s1=img, s2=out, s3=H, s4=W
.equ OB, 8192
""" + PAD_PROLOGUE.format(img="s1", H="s3", W="s4") + """    dwait 0
    li s12, 0 | li s13, OB
    mov s15, s3 | shr s29, s4, 3
iloop:
    mov s14, s29
jloop:
    add s16, s12, s6
    add s17, s16, s6
    vld v0, [s12] | vld v1, [s12+1]
    vld v2, [s12+2] | vld v3, [s16]
    vld v4, [s16+1] | vld v5, [s16+2]
    vld v6, [s17] | vld v7, [s17+1]
    vld v8, [s17+2]
""" + "".join(f"    vmin v9, v{a}, v{b} | vmax v{b}, v{a}, v{b}\n    vmov v{a}, v9\n" for a, b in
              [(1, 2), (4, 5), (7, 8), (0, 1), (3, 4), (6, 7), (1, 2), (4, 5), (7, 8), (0, 3), (5, 8), (4, 7),
               (3, 6), (1, 4), (2, 5), (4, 7), (4, 2), (6, 4), (4, 2)]) + """    vst v4, [s13] | add s13, s13, 8 | add s12, s12, 8
    sub s14, s14, 1
    bnz s14, jloop
    add s12, s12, 2 | sub s15, s15, 1
    bnz s15, iloop
    mul s9, s3, s4 | li s13, OB
    dstore s2, s13, s9, 1
    halt
"""


def median_strong() -> str:
    # pass 1: sort every vertical triple (lo/mid/hi planes); pass 2: med3(max(lo), med3(mid), min(hi)) over the
    # three horizontally adjacent triples. Both passes flattened over the padded image like conv3x3.
    out = ["# median3x3 (strong): s1=img, s2=out, s3=H, s4=W", ".equ LO, 4096", ".equ MI, 8192", ".equ HI, 12288",
           ".equ OB, 16384", PAD_PROLOGUE.format(img="s1", H="s3", W="s4").rstrip("\n"), "    dwait 0",
           "    mul s9, s3, s6 | li s12, 0", "    add s9, s9, 31 | li s13, 0", "    shr s9, s9, 5 | add s16, s6, 0",
           "    add s17, s6, s6 | mov s10, s9", "p1:"]
    ops = []
    for u in range(4):
        a, b, c, t1, t2, t3 = (f"v{(u % 2) * 8 + i}" for i in range(6))
        o = 8 * u
        ops += [f"vld {a}, [s12+{o}] @in", f"vld {b}, [s16+{o}] @in", f"vld {c}, [s17+{o}] @in",
                f"vmin {t1}, {a}, {b}", f"vmax {t2}, {a}, {b}", f"vmin {t3}, {t2}, {c}", f"vmax {t2}, {t2}, {c}",
                f"vmin {a}, {t1}, {t3}", f"vmax {b}, {t1}, {t3}",
                f"vst {a}, [s13+{4096 + o}] @lo",
                f"vst {b}, [s13+{8192 + o}] @mi", f"vst {t2}, [s13+{12288 + o}] @hi"]
    out.append(sched(ops + ["add s12, s12, 32", "add s16, s16, 32", "add s17, s17, 32", "add s13, s13, 32",
                            "sub s9, s9, 1", "bnz s9, p1"]).rstrip("\n"))
    out += ["    li s13, 0 | shl s10, s10, 1", "p2:"]
    ops = []
    for u in range(2):
        r = [f"v{u * 8 + i}" for i in range(8)]
        o = 8 * u
        l0, l1, l2, h0, h1, h2, m0, m1 = r
        ops += [f"vld {l0}, [s13+{4096 + o}] @lo", f"vld {l1}, [s13+{4097 + o}] @lo",
                f"vld {l2}, [s13+{4098 + o}] @lo", f"vld {h0}, [s13+{12288 + o}] @hi",
                f"vld {h1}, [s13+{12289 + o}] @hi", f"vld {h2}, [s13+{12290 + o}] @hi",
                f"vld {m0}, [s13+{8192 + o}] @mi", f"vld {m1}, [s13+{8193 + o}] @mi",
                f"vmax {l0}, {l0}, {l1}", f"vmin {h0}, {h0}, {h1}", f"vmax {l0}, {l0}, {l2}",
                f"vmin {h0}, {h0}, {h2}",
                f"vmin {l1}, {m0}, {m1}", f"vmax {h1}, {m0}, {m1}", f"vld {m0}, [s13+{8194 + o}] @mi",
                f"vmin {h1}, {h1}, {m0}", f"vmax {l1}, {l1}, {h1}",          # l1 = med3(mid)
                f"vmin {l2}, {l0}, {l1}", f"vmax {h2}, {l0}, {l1}", f"vmin {h2}, {h2}, {h0}",
                f"vmax {l2}, {l2}, {h2}", f"vst {l2}, [s13+{16384 + o}] @out"]
    out.append(sched(ops + ["add s13, s13, 16", "sub s10, s10, 1", "bnz s10, p2"]).rstrip("\n"))
    out += ["    li s13, OB | mov s15, s3", "    mov s14, s2",
            "orow:", "    dstore s14, s13, s4, 1 | add s13, s13, s6 | add s14, s14, s4",
            "    sub s15, s15, 1", "    bnz s15, orow", "    halt"]
    return "\n".join(out) + "\n"


STRONG["median3x3"] = median_strong()


# =============================================================================================================== scan
QUICK["scan"] = """# scan (quick vectorised): s1=x, s2=y, s3=n
    li s10, 0 | li s11, 8192
    dload s10, s1, s3, 0
    shr s6, s3, 3 | mov s12, s11
    vbc v15, 7
    dwait 0
loop:
    vld v0, [s10] | add s10, s10, 8 | sub s6, s6, 1
    valign v1, v14, v0, 7
    vadd v0, v0, v1
    valign v1, v14, v0, 6
    vadd v0, v0, v1
    valign v1, v14, v0, 4
    vadd v0, v0, v1
    vadd v0, v0, v2
    vperm v2, v0, v15
    vst v0, [s12] | add s12, s12, 8 | bnz s6, loop
    dstore s2, s11, s3, 1
    halt
"""


def scan_strong() -> str:
    # 1024-element chunks DMA'd in up front (one tag each, n <= 8192 so tags never repeat); 4 vectors per
    # iteration, in-register Hillis-Steele scans, a 1-op-per-vector carry chain; results DMA'd out per chunk.
    ops = []
    for u in range(4):
        x, t = f"v{u}", f"v{4 + u}"
        ops += [f"vld {x}, [s10+{8 * u}] @x", f"valign {t}, v14, {x}, 7", f"vadd {x}, {x}, {t}",
                f"valign {t}, v14, {x}, 6", f"vadd {x}, {x}, {t}", f"valign {t}, v14, {x}, 4",
                f"vadd {x}, {x}, {t}", f"vperm {t}, {x}, v15", f"vadd {x}, {x}, v13", f"vadd v13, v13, {t}",
                f"vst {x}, [s11+{8 * u}] @y"]
    body = sched(ops + ["add s10, s10, 32", "add s11, s11, 32", "sub s9, s9, 1", "bnz s9, grp"])
    return """# scan (strong): s1=x, s2=y, s3=n
.equ YB, 8200
    li s20, 0 | mov s21, s1                    # s20 = chunk tag / index, s21 = DRAM pointer
    mov s22, s3 | li s23, 0                    # s22 = words left to issue, s23 = scratchpad offset
issue:
    min s24, s22, 1024
    dload s23, s21, s24, s20 | add s20, s20, 1 | sub s22, s22, s24
    add s21, s21, 1024 | add s23, s23, 1024
    bnz s22, issue
    vbc v15, 7 | li s20, 0
    li s10, 0 | li s11, YB
    mov s22, s3 | mov s21, s2
chunk:
    min s24, s22, 1024
    dwait s20 | shr s9, s24, 5 | sub s22, s22, s24
    add s20, s20, 1
grp:
BODY
    sub s25, s11, s24
    dstore s21, s25, s24, 0 | add s21, s21, s24
    bnz s22, chunk
    halt
""".replace("BODY\n", body)


STRONG["scan"] = scan_strong()


# =============================================================================================================== hist
QUICK["hist"] = """# hist (quick): s1=x, s2=counts, s3=n   (scalar, but loads paired; one dependency chain)
    li s10, 0 | li s11, 8192
    dload s10, s1, s3, 0
    shr s6, s3, 1
    dwait 0
loop:
    ld s7, [s10] | ld s12, [s10+1] | add s10, s10, 2 | sub s6, s6, 1
    add s8, s7, s11 | add s13, s12, s11
    ld s9, [s8]
    add s9, s9, 1
    st s9, [s8]
    ld s14, [s13]
    add s14, s14, 1
    st s14, [s13] | bnz s6, loop
    dstore s2, s11, 256, 1
    halt
"""


def hist_strong() -> str:
    # 8 private sub-histograms (one per lane): counts_l[v] at SUB + v*8 + l, updated with gather/scatter. Lanes of
    # one vector hit distinct words (lane l only touches sub-histogram l), so scatter never collides; the bank of
    # lane l's word is ((v*8+l)>>3)&7 = v&7 though, so conflicts depend on the data. Pipelined: the next vector's
    # gather is issued before the current scatter only when it cannot alias (different vectors may alias, so we
    # keep gather/scatter of consecutive vectors ordered and interleave 2 independent histogram sets instead).
    ops = []
    for u in range(4):
        x, a, c = f"v{u}", f"v{4 + u}", f"v{8 + u}"
        base = "s11" if u % 2 == 0 else "s12"
        cls = "h0" if u % 2 == 0 else "h1"
        ops += [f"vld {x}, [s10+{8 * u}] @x", f"vshl {a}, {x}, 3", f"vadd {a}, {a}, v15",
                f"vgather {c}, [{base}+{a}] @{cls}", f"vadd {c}, {c}, 1", f"vscatter {c}, [{base}+{a}] @{cls}"]
    body = sched(ops + ["add s10, s10, 32", "sub s9, s9, 1", "bnz s9, grp"])
    # reduce: counts[v] = sum over 2 sets x 8 lanes
    red = []
    for u in range(2):
        red += [f"vld v{u}, [s11+{8 * u}] @a", f"vld v{2 + u}, [s12+{8 * u}] @b", f"vadd v{u}, v{u}, v{2 + u}",
                f"vrsum s{20 + u}, v{u}", f"st s{20 + u}, [s13+{u}] @o"]
    rbody = sched(red + ["add s11, s11, 16", "add s12, s12, 16", "add s13, s13, 2", "sub s9, s9, 1",
                         "bnz s9, red"])
    return """# hist (strong): s1=x, s2=counts, s3=n
.equ H0, 8192
.equ H1, 10248
.equ OUT, 12304
    li s10, 0 | li s11, H0
    dload s10, s1, s3, 0 | li s12, H1
    viota v15 | shr s9, s3, 5
    dwait 0
grp:
BODY
    li s11, H0 | li s12, H1
    li s13, OUT | li s9, 128
red:
RED
    li s13, OUT
    dstore s2, s13, 256, 1
    halt
""".replace("BODY\n", body).replace("RED\n", rbody)


STRONG["hist"] = hist_strong()


# ========================================================================================================== transpose
QUICK["transpose"] = """# transpose (quick vectorised, gathers): s1=A (RxC), s2=B (CxR), s3=R, s4=C
    li s10, 0 | li s11, 8192
    mul s12, s3, s4
    dload s10, s1, s12, 0
    viota v1 | shr s21, s3, 3            # v1 = lane * C (gather offsets)
    vmul v1, v1, s4 | li s20, 0          # s20 = i (row block start)
    dwait 0
iblk:
    mul s22, s20, s4 | li s23, 0         # s22 = &A[i][0], s23 = j
    add s24, s11, s20                    # s24 = &B[0][i]
jloop:
    add s25, s22, s23 | add s23, s23, 1
    vgather v0, [s25+v1] | sub s26, s23, s4
    vst v0, [s24] | add s24, s24, s3 | bnz s26, jloop
    add s20, s20, 8 | sub s21, s21, 1
    bnz s21, iblk
    dstore s2, s11, s12, 1
    halt
"""


def transpose_strong() -> str:
    # rows DMA'd one by one into a padded stride S (S/8 odd -> the 8 rows of a gather are in 8 distinct banks);
    # 8-row blocks wait on their own tag (blocks >= 7 share tag 7); 4 gathers + 4 stores per iteration.
    ops = []
    for u in range(4):
        ops += [f"vgather v{u}, [s25+v{8 + u}] @a", f"vst v{u}, [s24] @b", "add s24, s24, s3"]
    body = sched(ops + ["add s25, s25, 4", "sub s26, s26, 1", "bnz s26, jloop"])
    return """# transpose (strong): s1=A (RxC), s2=B (CxR), s3=R, s4=C
.equ BB, 16384
    shr s6, s4, 3                        # S = C + 8 if C/8 even else C
    and s6, s6, 1
    seq s6, s6, 0
    shl s6, s6, 3
    add s6, s6, s4 | li s20, 0           # s6 = S ; s20 = row
    li s21, 0 | mov s22, s1              # s21 = spm row address, s22 = DRAM row pointer
rows:
    shr s23, s20, 3 | add s20, s20, 1
    min s23, s23, 7 | sub s24, s20, s3
    dload s21, s22, s4, s23 | add s21, s21, s6 | add s22, s22, s4
    bnz s24, rows
    viota v8 | li s20, 0                 # v8..v11 = lane*S + {0,1,2,3}
    vmul v8, v8, s6 | li s27, 0          # s27 = block index
    vadd v9, v8, 1 | vadd v10, v8, 2
    vadd v11, v8, 3 | shl s28, s6, 3     # s28 = 8*S
iblk:
    min s23, s27, 7 | mul s25, s27, s28  # s25 = &A[i][0] in scratchpad
    dwait s23 | li s24, BB
    add s24, s24, s20 | shr s26, s4, 2   # s24 = &B[0][i]
jloop:
BODY
    add s20, s20, 8 | add s27, s27, 1
    sub s23, s20, s3
    bnz s23, iblk
    mul s12, s3, s4 | li s11, BB
    dstore s2, s11, s12, 1
    halt
""".replace("BODY\n", body)


STRONG["transpose"] = transpose_strong()


# ================================================================================================================ fir
QUICK["fir"] = """# fir (quick vectorised): s1=x (n+T-1), s2=h (T), s3=y (n), s4=n, s5=T
    li s10, 0 | li s11, 8192
    li s12, 8256 | add s13, s4, s5
    sub s13, s13, 1
    dload s10, s1, s13, 0
    dload s11, s2, s5, 0
    mov s20, s10 | shr s21, s4, 3        # s20 = &x[i], s21 = output vectors left
    mov s22, s12
    dwait 0
iloop:
    vsub v0, v0, v0 | mov s23, s20
    mov s24, s11 | mov s25, s5
kloop:
    vld v1, [s23] | ld s7, [s24] | add s23, s23, 1 | add s24, s24, 1
    sub s25, s25, 1
    vmac v0, v1, s7 | bnz s25, kloop
    vst v0, [s22] | add s22, s22, 8 | add s20, s20, 8
    sub s21, s21, 1
    bnz s21, iloop
    dstore s3, s12, s4, 1
    halt
"""


def fir_strong() -> str:
    # 64 outputs (8 accumulators) per block, tap loop software-pipelined (taps k+1 loaded while k accumulates);
    # each finished block leaves by DMA immediately.
    loads = [f"vld v{8 + u}, [s23+{8 * u}] @x" for u in range(8)] + ["ld s7, [s24] @h", "add s23, s23, 1",
                                                                    "add s24, s24, 1"]
    macs = [f"vmac v{u}, v{8 + u}, s7" for u in range(8)]
    pro = sched([f"vsub v{u}, v{u}, v{u}" for u in range(8)] + ["mov s23, s20", "li s24, 8192", "sub s9, s5, 1"]
                + loads)
    body = sched(macs + loads + ["sub s9, s9, 1", "bnz s9, kloop"])
    epi = sched(macs + [f"vst v{u}, [s22+{8 * u}] @y" for u in range(8)])
    return """# fir (strong): s1=x (n+T-1), s2=h (T), s3=y (n), s4=n, s5=T
.equ HB, 8192
.equ YB, 8256
    li s10, 0 | li s11, HB
    add s13, s4, s5 | li s22, YB
    sub s13, s13, 1 | mov s21, s3
    dload s11, s2, s5, 0
    dload s10, s1, s13, 0
    li s20, 0 | shr s26, s4, 6           # s20 = &x[i] (scratchpad), s26 = blocks left
    dwait 0
blk:
PRO
    bz s9, last
kloop:
BODY
last:
EPI
    dstore s21, s22, 64, 1 | add s21, s21, 64 | add s22, s22, 64
    add s20, s20, 64 | sub s26, s26, 1
    bnz s26, blk
    halt
""".replace("PRO\n", pro).replace("BODY\n", body).replace("EPI\n", epi)


STRONG["fir"] = fir_strong()


# =============================================================================================================== spmv
def spmv_quick() -> str:
    return """# spmv (quick): s1=rowptr, s2=col, s3=val, s4=x, s5=y, s6=m, s7=n
# vector pass: prod[k] = val[k] * x[col[k]] (gathers); then scalar per-row sums of prod
.equ PB, 10240
    li s10, 0 | li s11, 512              # rowptr @0, col @512, val @4608, x @8704, y @9728
    li s12, 4608 | li s13, 8704
    li s14, 9728 | add s15, s6, 1
    dload s10, s1, s15, 0
    dload s13, s4, s7, 0
    add s17, s10, s6
    dwait 0
    ld s18, [s17]                        # nnz
    dload s11, s2, s18, 0
    dload s12, s3, s18, 0
    add s19, s18, 7 | li s20, PB
    shr s19, s19, 3
    dwait 0
    bz s19, rows
prod:
    vld v1, [s11] | vld v2, [s12] | add s11, s11, 8 | add s12, s12, 8
    vgather v3, [s13+v1] | sub s19, s19, 1
    vmul v3, v3, v2
    vst v3, [s20] | add s20, s20, 8 | bnz s19, prod
rows:
    mov s20, s10 | mov s21, s6
    mov s22, s14
iloop:
    ld s23, [s20] | ld s24, [s20+1]
    li s25, 0
    sub s26, s24, s23 | add s27, s23, PB
    bz s26, store
kloop:
    ld s8, [s27] | add s27, s27, 1 | sub s26, s26, 1
    add s25, s25, s8 | bnz s26, kloop
store:
    st s25, [s22] | add s22, s22, 1 | add s20, s20, 1
    sub s21, s21, 1
    bnz s21, iloop
    dstore s5, s14, s6, 1
    halt
"""


QUICK["spmv"] = spmv_quick()


def spmv_strong() -> str:
    # pass 1: P[k+1] = sum_{j<=k} val[j]*x[col[j]] (gathers + in-register prefix sums, P[0] = 0);
    # pass 2: y[i] = P[rowptr[i+1]] - P[rowptr[i]] with two gathers per 8 rows. Exact under wrap-around.
    ops = []
    for u in range(2):
        c, v, t = f"v{u}", f"v{2 + u}", f"v{4 + u}"
        ops += [f"vld {c}, [s11+{8 * u}] @c", f"vld {v}, [s12+{8 * u}] @v", f"vgather {t}, [s13+{c}] @x",
                f"vmul {v}, {v}, {t}",
                f"valign {t}, v14, {v}, 7", f"vadd {v}, {v}, {t}", f"valign {t}, v14, {v}, 6",
                f"vadd {v}, {v}, {t}", f"valign {t}, v14, {v}, 4", f"vadd {v}, {v}, {t}",
                f"vperm {t}, {v}, v15", f"vadd {v}, {v}, v13", f"vadd v13, v13, {t}", f"vst {v}, [s20+{8 * u}] @p"]
    p1 = sched(ops + ["add s11, s11, 16", "add s12, s12, 16", "add s20, s20, 16", "sub s19, s19, 1",
                      "bnz s19, prod"])
    ops = []
    for u in range(2):
        a, b, pa, pb = f"v{u}", f"v{2 + u}", f"v{4 + u}", f"v{6 + u}"
        ops += [f"vld {a}, [s10+{8 * u}] @r", f"vld {b}, [s10+{8 * u + 1}] @r", f"vgather {pa}, [s16+{a}] @p",
                f"vgather {pb}, [s16+{b}] @p", f"vsub {pb}, {pb}, {pa}", f"vst {pb}, [s22+{8 * u}] @y"]
    p2 = sched(ops + ["add s10, s10, 16", "add s22, s22, 16", "sub s21, s21, 1", "bnz s21, rows"])
    return """# spmv (strong): s1=rowptr, s2=col, s3=val, s4=x, s5=y, s6=m, s7=n
.equ PB, 10240
    li s10, 0 | li s11, 512              # rowptr @0, col @512, val @4608, x @8704, y @9728, P @10240 (P[0]=0)
    li s12, 4608 | li s13, 8704
    li s14, 9728 | add s15, s6, 1
    dload s10, s1, s15, 0 | add s17, s10, s6
    dload s13, s4, s7, 1
    dwait 0 | vbc v15, 7
    ld s18, [s17]                        # nnz
    dload s11, s2, s18, 0 | add s19, s18, 15
    dload s12, s3, s18, 0 | shr s19, s19, 4
    li s20, PB + 1 | li s16, PB
    dwait 0
    dwait 1
    bz s19, rowsetup
prod:
P1
rowsetup:
    add s21, s6, 15 | mov s22, s14
    shr s21, s21, 4 | li s10, 0
rows:
P2
    dstore s5, s14, s6, 1
    halt
""".replace("P1\n", p1).replace("P2\n", p2)


STRONG["spmv"] = spmv_strong()


def main() -> None:
    for which, table in (("quick", QUICK), ("strong", STRONG)):
        (REFS / which).mkdir(parents=True, exist_ok=True)
        for k, src in table.items():
            (REFS / which / f"{k}.s").write_text(src)
    print("wrote", sorted(QUICK), sorted(STRONG))


if __name__ == "__main__":
    main()
