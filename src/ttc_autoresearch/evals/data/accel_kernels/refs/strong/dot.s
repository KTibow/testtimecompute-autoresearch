# dot (strong): s1=x, s2=y, s3=out, s4=n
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
    vmac v0, v4, v8 | vmac v1, v5, v9 | vld v4, [s11+32] | vld v8, [s12+32] | sub s13, s13, 1
    vmac v2, v6, v10 | vmac v3, v7, v11 | vld v5, [s11+40] | vld v9, [s12+40]
    vld v6, [s11+48] | vld v10, [s12+48]
    vld v7, [s11+56] | vld v11, [s12+56] | add s11, s11, 32 | add s12, s12, 32 | bnz s13, grp
    vmac v0, v4, v8 | vmac v1, v5, v9 | add s21, s21, 1
    vmac v2, v6, v10 | vmac v3, v7, v11 | bnz s15, chunk
    vadd v0, v0, v1 | vadd v2, v2, v3
    vadd v0, v0, v2
    vrsum s5, v0
    li s12, 16384
    st s5, [s12]
    dstore s3, s12, 1, 1
    halt
