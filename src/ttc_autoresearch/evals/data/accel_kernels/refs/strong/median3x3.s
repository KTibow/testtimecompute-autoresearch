# median3x3 (strong): s1=img, s2=out, s3=H, s4=W
.equ LO, 4096
.equ MI, 8192
.equ HI, 12288
.equ OB, 16384
    add s6, s4, 2                     # P = W + 2 (padded row stride)
    mov s12, s1 | mov s15, s3
    add s16, s6, 1                     # &pad[1][1]
pad_loop:
    dload s16, s12, s4, 0 | add s16, s16, s6 | add s12, s12, s4
    sub s15, s15, 1
    bnz s15, pad_loop
    dwait 0
    mul s9, s3, s6 | li s12, 0
    add s9, s9, 31 | li s13, 0
    shr s9, s9, 5 | add s16, s6, 0
    add s17, s6, s6 | mov s10, s9
p1:
    vld v0, [s12+0] | vld v1, [s16+0] | sub s9, s9, 1
    vld v2, [s17+0] | vld v8, [s12+8]
    vld v9, [s16+8] | vld v10, [s17+8]
    nop
    nop
    vmin v3, v0, v1 | vmax v4, v0, v1
    nop
    vmin v5, v4, v2 | vmax v4, v4, v2 | vld v2, [s17+16]
    vmin v11, v8, v9 | vmax v12, v8, v9
    vmin v0, v3, v5 | vmax v1, v3, v5 | vst v4, [s13+12288]
    vmin v13, v12, v10 | vmax v12, v12, v10 | vld v10, [s17+24] | add s17, s17, 32
    vst v0, [s13+4096] | vst v1, [s13+8192]
    vmin v8, v11, v13 | vmax v9, v11, v13 | vst v12, [s13+12296] | vld v0, [s12+16]
    vld v1, [s16+16]
    vst v8, [s13+4104] | vst v9, [s13+8200]
    vld v8, [s12+24] | vld v9, [s16+24] | add s12, s12, 32 | add s16, s16, 32
    nop
    nop
    vmin v3, v0, v1 | vmax v4, v0, v1
    nop
    vmin v5, v4, v2 | vmax v4, v4, v2
    vmin v11, v8, v9 | vmax v12, v8, v9
    vmin v0, v3, v5 | vmax v1, v3, v5 | vst v4, [s13+12304]
    vmin v13, v12, v10 | vmax v12, v12, v10
    vst v0, [s13+4112] | vst v1, [s13+8208]
    vmin v8, v11, v13 | vmax v9, v11, v13 | vst v12, [s13+12312]
    nop
    vst v8, [s13+4120] | vst v9, [s13+8216] | add s13, s13, 32 | bnz s9, p1
    li s13, 0 | shl s10, s10, 1
p2:
    vld v0, [s13+4096] | vld v1, [s13+4097] | sub s10, s10, 1
    vld v2, [s13+4098] | vld v3, [s13+12288]
    vld v4, [s13+12289] | vld v5, [s13+12290]
    vld v6, [s13+8192] | vld v7, [s13+8193]
    vld v8, [s13+4104] | vld v9, [s13+4105]
    vmax v0, v0, v1 | vld v10, [s13+4106] | vld v11, [s13+12296]
    vld v12, [s13+12297] | vld v13, [s13+12298]
    vmin v3, v3, v4 | vmax v0, v0, v2 | vld v14, [s13+8200] | vld v15, [s13+8201]
    vmin v1, v6, v7 | vmax v4, v6, v7 | vld v6, [s13+8194]
    vmin v3, v3, v5 | vmax v8, v8, v9
    nop
    vmin v11, v11, v12 | vmax v8, v8, v10
    vmin v9, v14, v15 | vmax v12, v14, v15 | vld v14, [s13+8202]
    vmin v4, v4, v6 | vmin v11, v11, v13
    nop
    vmax v1, v1, v4
    nop
    vmin v2, v0, v1 | vmax v5, v0, v1
    vmin v12, v12, v14
    vmin v5, v5, v3
    vmax v9, v9, v12
    vmax v2, v2, v5
    vmin v10, v8, v9 | vmax v13, v8, v9
    vst v2, [s13+16384]
    vmin v13, v13, v11
    nop
    vmax v10, v10, v13
    nop
    vst v10, [s13+16392] | add s13, s13, 16 | bnz s10, p2
    li s13, OB | mov s15, s3
    mov s14, s2
orow:
    dstore s14, s13, s4, 1 | add s13, s13, s6 | add s14, s14, s4
    sub s15, s15, 1
    bnz s15, orow
    halt
