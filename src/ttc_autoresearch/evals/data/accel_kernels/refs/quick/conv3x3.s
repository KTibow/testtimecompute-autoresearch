# conv3x3 (quick vectorised): s1=img, s2=w, s3=out, s4=H, s5=W
.equ WB, 8000
.equ OB, 8192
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
