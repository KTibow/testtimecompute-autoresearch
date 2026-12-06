# conv3x3 (strong): s1=img, s2=w, s3=out, s4=H, s5=W
.equ WB, 8000
.equ OB, 12000
    add s6, s5, 2                     # P = W + 2 (padded row stride)
    mov s12, s1 | mov s15, s4
    add s16, s6, 1                     # &pad[1][1]
pad_loop:
    dload s16, s12, s5, 0 | add s16, s16, s6 | add s12, s12, s5
    sub s15, s15, 1
    bnz s15, pad_loop
    li s7, WB
    dload s7, s2, 9, 0
    dwait 0
    ld s20, [s7+0] | ld s21, [s7+1]
    ld s22, [s7+2] | ld s23, [s7+3]
    ld s24, [s7+4] | ld s25, [s7+5]
    ld s26, [s7+6] | ld s27, [s7+7]
    ld s28, [s7+8]
    mul s9, s4, s6 | li s12, 0
    add s9, s9, 31 | li s13, OB
    shr s9, s9, 5
    add s16, s12, s6
    add s17, s16, s6
grp:
    vld v8, [s12+0] | vld v9, [s12+8] | sub s9, s9, 1
    vld v10, [s12+16] | vld v11, [s12+24]
    vld v12, [s12+1] | vld v13, [s12+9]
    vld v14, [s12+17] | vld v15, [s12+25]
    nop
    vmul v0, v8, s20 | vmul v2, v9, s20 | vld v8, [s12+2] | vld v9, [s12+10]
    vmul v4, v10, s20 | vmul v6, v11, s20 | vld v10, [s12+18] | vld v11, [s12+26] | add s12, s12, 32
    vmul v1, v12, s21 | vmul v3, v13, s21 | vld v12, [s16+0] | vld v13, [s16+8]
    vmul v5, v14, s21 | vmul v7, v15, s21 | vld v14, [s16+16] | vld v15, [s16+24]
    nop
    vmac v0, v8, s22 | vmac v2, v9, s22 | vld v8, [s16+1] | vld v9, [s16+9]
    vmac v4, v10, s22 | vmac v6, v11, s22 | vld v10, [s16+17] | vld v11, [s16+25]
    vmac v1, v12, s23 | vmac v3, v13, s23 | vld v12, [s16+2] | vld v13, [s16+10]
    vmac v5, v14, s23 | vmac v7, v15, s23 | vld v14, [s16+18] | vld v15, [s16+26] | add s16, s16, 32
    nop
    vmac v0, v8, s24 | vmac v2, v9, s24 | vld v8, [s17+0] | vld v9, [s17+8]
    vmac v4, v10, s24 | vmac v6, v11, s24 | vld v10, [s17+16] | vld v11, [s17+24]
    vmac v1, v12, s25 | vmac v3, v13, s25 | vld v12, [s17+1] | vld v13, [s17+9]
    vmac v5, v14, s25 | vmac v7, v15, s25 | vld v14, [s17+17] | vld v15, [s17+25]
    nop
    vmac v0, v8, s26 | vmac v2, v9, s26 | vld v8, [s17+2] | vld v9, [s17+10]
    vmac v4, v10, s26 | vmac v6, v11, s26 | vld v10, [s17+18] | vld v11, [s17+26] | add s17, s17, 32
    vmac v1, v12, s27 | vmac v3, v13, s27
    vmac v5, v14, s27 | vmac v7, v15, s27
    nop
    vmac v0, v8, s28 | vmac v2, v9, s28
    vmac v4, v10, s28 | vmac v6, v11, s28
    nop
    nop
    vadd v0, v0, v1 | vadd v2, v2, v3
    vadd v4, v4, v5 | vadd v6, v6, v7
    vadd v0, v0, 64 | vadd v2, v2, 64
    vadd v4, v4, 64 | vadd v6, v6, 64
    vsra v0, v0, 7 | vsra v2, v2, 7
    vsra v4, v4, 7 | vsra v6, v6, 7
    vmax v0, v0, 0 | vmax v2, v2, 0
    vmax v4, v4, 0 | vmax v6, v6, 0
    vmin v0, v0, 255 | vmin v2, v2, 255
    vmin v4, v4, 255 | vmin v6, v6, 255
    vst v0, [s13+0] | vst v2, [s13+8]
    vst v4, [s13+16] | vst v6, [s13+24] | add s13, s13, 32 | bnz s9, grp
    li s13, OB | mov s15, s4
    mov s14, s3
orow:
    dstore s14, s13, s5, 1 | add s13, s13, s6 | add s14, s14, s5
    sub s15, s15, 1
    bnz s15, orow
    halt
