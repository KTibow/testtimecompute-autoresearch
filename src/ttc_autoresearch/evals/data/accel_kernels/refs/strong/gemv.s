# gemv (strong): s1=A, s2=x, s3=y, s4=m, s5=n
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
    and s16, s20, 7 | add s15, s21, s7
    dload s21, s22, s5, s16 | add s22, s22, s5 | add s20, s20, 1
    dload s15, s22, s5, s16 | add s15, s15, s7 | add s22, s22, s5
    dload s15, s22, s5, s16 | add s15, s15, s7 | add s22, s22, s5
    dload s15, s22, s5, s16 | add s22, s22, s5 | add s21, s21, s9
    slt s17, s20, L | slt s18, s20, s25
    and s17, s17, s18
    bnz s17, issue0
group:
    and s16, s24, 7
    dwait s16 | slt s18, s20, s25
    bz s18, noissue
    and s16, s20, 7 | add s15, s21, s7
    dload s21, s22, s5, s16 | add s22, s22, s5 | add s20, s20, 1
    dload s15, s22, s5, s16 | add s15, s15, s7 | add s22, s22, s5
    dload s15, s22, s5, s16 | add s15, s15, s7 | add s22, s22, s5
    dload s15, s22, s5, s16 | add s22, s22, s5 | add s21, s21, s9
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
    vld v4, [s14+0] | vld v9, [s14+8] | add s14, s14, 16
    vld v5, [s10+0] | vld v10, [s10+8] | add s10, s10, 16
    vld v6, [s11+0] | vld v11, [s11+8] | add s11, s11, 16
    vld v7, [s12+0] | vld v12, [s12+8] | add s12, s12, 16
    vld v8, [s13+0] | vld v13, [s13+8] | add s13, s13, 16
pair:
    vmac v0, v4, v5 | vmac v1, v4, v6 | vld v5, [s10+0] | vld v6, [s11+0] | sub s26, s26, 1
    vmac v2, v4, v7 | vmac v3, v4, v8 | vld v4, [s14+0] | vld v7, [s12+0]
    vld v8, [s13+0]
    nop
    vmac v0, v9, v10 | vmac v1, v9, v11 | vld v10, [s10+8] | vld v11, [s11+8] | add s10, s10, 16 | add s11, s11, 16
    vmac v2, v9, v12 | vmac v3, v9, v13 | vld v9, [s14+8] | vld v12, [s12+8] | add s14, s14, 16 | add s12, s12, 16
    vld v13, [s13+8] | add s13, s13, 16 | bnz s26, pair
    vmac v0, v4, v5 | vmac v1, v4, v6 | shl s19, s24, 2 | shr s26, s6, 1
    vmac v2, v4, v7 | vmac v3, v4, v8 | add s19, s19, s29 | sub s26, s26, 1
    nop
    nop
    vmac v0, v9, v10 | vmac v1, v9, v11
    vmac v2, v9, v12 | vmac v3, v9, v13
    nop
    nop
    vrsum s15, v0 | vrsum s16, v1
    vrsum s17, v2 | vrsum s18, v3
    nop
    nop
    st s15, [s19] | st s16, [s19+1]
    st s17, [s19+2] | st s18, [s19+3]
    add s24, s24, 1 | add s23, s23, s9
    sub s19, s24, s25
    bnz s19, group
    dstore s3, s29, s4, 7
    halt
