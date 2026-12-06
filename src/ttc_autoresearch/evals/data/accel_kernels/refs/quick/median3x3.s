# median3x3 (quick vectorised): s1=img, s2=out, s3=H, s4=W
.equ OB, 8192
    add s6, s4, 2                     # P = W + 2 (padded row stride)
    mov s12, s1 | mov s15, s3
    add s16, s6, 1                     # &pad[1][1]
pad_loop:
    dload s16, s12, s4, 0 | add s16, s16, s6 | add s12, s12, s4
    sub s15, s15, 1
    bnz s15, pad_loop
    dwait 0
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
    vmin v9, v1, v2 | vmax v2, v1, v2
    vmov v1, v9
    vmin v9, v4, v5 | vmax v5, v4, v5
    vmov v4, v9
    vmin v9, v7, v8 | vmax v8, v7, v8
    vmov v7, v9
    vmin v9, v0, v1 | vmax v1, v0, v1
    vmov v0, v9
    vmin v9, v3, v4 | vmax v4, v3, v4
    vmov v3, v9
    vmin v9, v6, v7 | vmax v7, v6, v7
    vmov v6, v9
    vmin v9, v1, v2 | vmax v2, v1, v2
    vmov v1, v9
    vmin v9, v4, v5 | vmax v5, v4, v5
    vmov v4, v9
    vmin v9, v7, v8 | vmax v8, v7, v8
    vmov v7, v9
    vmin v9, v0, v3 | vmax v3, v0, v3
    vmov v0, v9
    vmin v9, v5, v8 | vmax v8, v5, v8
    vmov v5, v9
    vmin v9, v4, v7 | vmax v7, v4, v7
    vmov v4, v9
    vmin v9, v3, v6 | vmax v6, v3, v6
    vmov v3, v9
    vmin v9, v1, v4 | vmax v4, v1, v4
    vmov v1, v9
    vmin v9, v2, v5 | vmax v5, v2, v5
    vmov v2, v9
    vmin v9, v4, v7 | vmax v7, v4, v7
    vmov v4, v9
    vmin v9, v4, v2 | vmax v2, v4, v2
    vmov v4, v9
    vmin v9, v6, v4 | vmax v4, v6, v4
    vmov v6, v9
    vmin v9, v4, v2 | vmax v2, v4, v2
    vmov v4, v9
    vst v4, [s13] | add s13, s13, 8 | add s12, s12, 8
    sub s14, s14, 1
    bnz s14, jloop
    add s12, s12, 2 | sub s15, s15, 1
    bnz s15, iloop
    mul s9, s3, s4 | li s13, OB
    dstore s2, s13, s9, 1
    halt
