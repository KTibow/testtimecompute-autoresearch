# fir (strong): s1=x (n+T-1), s2=h (T), s3=y (n), s4=n, s5=T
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
    vsub v0, v0, v0 | vsub v1, v1, v1 | mov s23, s20 | li s24, 8192
    vsub v2, v2, v2 | vsub v3, v3, v3 | sub s9, s5, 1 | vld v8, [s23+0] | vld v9, [s23+8]
    vsub v4, v4, v4 | vsub v5, v5, v5 | vld v10, [s23+16] | vld v11, [s23+24]
    vsub v6, v6, v6 | vsub v7, v7, v7 | vld v12, [s23+32] | vld v13, [s23+40]
    vld v14, [s23+48] | vld v15, [s23+56] | add s23, s23, 1
    ld s7, [s24] | add s24, s24, 1
    bz s9, last
kloop:
    vmac v0, v8, s7 | vmac v1, v9, s7 | vld v8, [s23+0] | vld v9, [s23+8] | sub s9, s9, 1
    vmac v2, v10, s7 | vmac v3, v11, s7 | vld v10, [s23+16] | vld v11, [s23+24]
    vmac v4, v12, s7 | vmac v5, v13, s7 | vld v12, [s23+32] | vld v13, [s23+40]
    vmac v6, v14, s7 | vmac v7, v15, s7 | vld v14, [s23+48] | vld v15, [s23+56] | add s23, s23, 1
    ld s7, [s24] | add s24, s24, 1 | bnz s9, kloop
last:
    vmac v0, v8, s7 | vmac v1, v9, s7
    vmac v2, v10, s7 | vmac v3, v11, s7
    vmac v4, v12, s7 | vmac v5, v13, s7
    vmac v6, v14, s7 | vmac v7, v15, s7
    vst v0, [s22+0] | vst v1, [s22+8]
    vst v2, [s22+16] | vst v3, [s22+24]
    vst v4, [s22+32] | vst v5, [s22+40]
    vst v6, [s22+48] | vst v7, [s22+56]
    dstore s21, s22, 64, 1 | add s21, s21, 64 | add s22, s22, 64
    add s20, s20, 64 | sub s26, s26, 1
    bnz s26, blk
    halt
