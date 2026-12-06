# gemm (strong): s1=A (MxK), s2=B (KxN), s3=C (MxN), s4=M, s5=N, s6=K
.equ AB, 0
.equ BB, 1032
.equ CB, 2120
    li s10, AB | li s11, BB
    mul s13, s4, s6 | mul s14, s6, s5
    dload s10, s1, s13, 0 | li s12, CB
    dload s11, s2, s14, 0 | add s15, s5, s5
    dwait 0 | li s12, 0
    seq s9, s6, 8
    bnz s9, k8
    seq s9, s6, 16
    bnz s9, k16
    seq s9, s6, 24
    bnz s9, k24
    j k32
k8:
    li s13, AB | li s10, CB
i8:
    li s11, BB | mov s1, s10
j8:
    vsub v0, v0, v0 | vsub v1, v1, v1 | mov s7, s13 | mov s8, s11
    vsub v2, v2, v2 | vsub v3, v3, v3 | add s14, s11, s5 | li s9, 3
    vsub v4, v4, v4 | vsub v5, v5, v5
    vsub v6, v6, v6 | vsub v7, v7, v7
    vld v8, [s8] | vld v9, [s14] | add s8, s8, s15 | add s14, s14, s15
    ld s16, [s7+0] | ld s24, [s7+1]
    ld s17, [s7+8] | ld s25, [s7+9]
    ld s18, [s7+16] | ld s26, [s7+17]
    ld s19, [s7+24] | ld s27, [s7+25]
    ld s20, [s7+32] | ld s28, [s7+33]
    ld s21, [s7+40] | ld s29, [s7+41]
    ld s22, [s7+48] | ld s30, [s7+49]
    ld s23, [s7+56] | ld s31, [s7+57] | add s7, s7, 2
b8:
    vmac v0, v8, s16 | vmac v1, v8, s17 | ld s16, [s7+0] | ld s17, [s7+8] | sub s9, s9, 1
    vmac v2, v8, s18 | vmac v3, v8, s19 | ld s18, [s7+16] | ld s19, [s7+24]
    vmac v4, v8, s20 | vmac v5, v8, s21 | ld s20, [s7+32] | ld s21, [s7+40]
    vmac v6, v8, s22 | vmac v7, v8, s23 | vld v8, [s8] | ld s22, [s7+48] | add s8, s8, s15
    vmac v0, v9, s24 | vmac v1, v9, s25 | ld s24, [s7+1] | ld s25, [s7+9]
    vmac v2, v9, s26 | vmac v3, v9, s27 | ld s26, [s7+17] | ld s27, [s7+25]
    vmac v4, v9, s28 | vmac v5, v9, s29 | ld s28, [s7+33] | ld s29, [s7+41]
    vmac v6, v9, s30 | vmac v7, v9, s31 | vld v9, [s14] | ld s30, [s7+49] | add s14, s14, s15
    ld s23, [s7+56] | ld s31, [s7+57] | add s7, s7, 2 | bnz s9, b8
    mov s2, s1 | vmac v0, v8, s16 | vmac v1, v8, s17 | add s11, s11, 8
    vmac v2, v8, s18 | vmac v3, v8, s19 | add s1, s1, 8 | sub s9, s11, s5
    vmac v4, v8, s20 | vmac v5, v8, s21 | sub s9, s9, 1032
    vmac v6, v8, s22 | vmac v7, v8, s23
    vmac v0, v9, s24 | vmac v1, v9, s25
    vmac v2, v9, s26 | vmac v3, v9, s27
    vmac v4, v9, s28 | vmac v5, v9, s29
    vmac v6, v9, s30 | vmac v7, v9, s31
    vst v0, [s2] | add s2, s2, s5
    vst v1, [s2] | add s2, s2, s5
    vst v2, [s2] | add s2, s2, s5
    vst v3, [s2] | add s2, s2, s5
    vst v4, [s2] | add s2, s2, s5
    vst v5, [s2] | add s2, s2, s5
    vst v6, [s2] | add s2, s2, s5
    vst v7, [s2] | add s2, s2, s5 | bnz s9, j8
    add s13, s13, 64 | shl s9, s5, 3
    add s10, s10, s9 | add s12, s12, 8
    sub s9, s12, s4
    bnz s9, i8
    j done
k16:
    li s13, AB | li s10, CB
i16:
    li s11, BB | mov s1, s10
j16:
    vsub v0, v0, v0 | vsub v1, v1, v1 | mov s7, s13 | mov s8, s11
    vsub v2, v2, v2 | vsub v3, v3, v3 | add s14, s11, s5 | li s9, 7
    vsub v4, v4, v4 | vsub v5, v5, v5
    vsub v6, v6, v6 | vsub v7, v7, v7
    vld v8, [s8] | vld v9, [s14] | add s8, s8, s15 | add s14, s14, s15
    ld s16, [s7+0] | ld s24, [s7+1]
    ld s17, [s7+16] | ld s25, [s7+17]
    ld s18, [s7+32] | ld s26, [s7+33]
    ld s19, [s7+48] | ld s27, [s7+49]
    ld s20, [s7+64] | ld s28, [s7+65]
    ld s21, [s7+80] | ld s29, [s7+81]
    ld s22, [s7+96] | ld s30, [s7+97]
    ld s23, [s7+112] | ld s31, [s7+113] | add s7, s7, 2
b16:
    vmac v0, v8, s16 | vmac v1, v8, s17 | ld s16, [s7+0] | ld s17, [s7+16] | sub s9, s9, 1
    vmac v2, v8, s18 | vmac v3, v8, s19 | ld s18, [s7+32] | ld s19, [s7+48]
    vmac v4, v8, s20 | vmac v5, v8, s21 | ld s20, [s7+64] | ld s21, [s7+80]
    vmac v6, v8, s22 | vmac v7, v8, s23 | vld v8, [s8] | ld s22, [s7+96] | add s8, s8, s15
    vmac v0, v9, s24 | vmac v1, v9, s25 | ld s24, [s7+1] | ld s25, [s7+17]
    vmac v2, v9, s26 | vmac v3, v9, s27 | ld s26, [s7+33] | ld s27, [s7+49]
    vmac v4, v9, s28 | vmac v5, v9, s29 | ld s28, [s7+65] | ld s29, [s7+81]
    vmac v6, v9, s30 | vmac v7, v9, s31 | vld v9, [s14] | ld s30, [s7+97] | add s14, s14, s15
    ld s23, [s7+112] | ld s31, [s7+113] | add s7, s7, 2 | bnz s9, b16
    mov s2, s1 | vmac v0, v8, s16 | vmac v1, v8, s17 | add s11, s11, 8
    vmac v2, v8, s18 | vmac v3, v8, s19 | add s1, s1, 8 | sub s9, s11, s5
    vmac v4, v8, s20 | vmac v5, v8, s21 | sub s9, s9, 1032
    vmac v6, v8, s22 | vmac v7, v8, s23
    vmac v0, v9, s24 | vmac v1, v9, s25
    vmac v2, v9, s26 | vmac v3, v9, s27
    vmac v4, v9, s28 | vmac v5, v9, s29
    vmac v6, v9, s30 | vmac v7, v9, s31
    vst v0, [s2] | add s2, s2, s5
    vst v1, [s2] | add s2, s2, s5
    vst v2, [s2] | add s2, s2, s5
    vst v3, [s2] | add s2, s2, s5
    vst v4, [s2] | add s2, s2, s5
    vst v5, [s2] | add s2, s2, s5
    vst v6, [s2] | add s2, s2, s5
    vst v7, [s2] | add s2, s2, s5 | bnz s9, j16
    add s13, s13, 128 | shl s9, s5, 3
    add s10, s10, s9 | add s12, s12, 8
    sub s9, s12, s4
    bnz s9, i16
    j done
k24:
    li s13, AB | li s10, CB
i24:
    li s11, BB | mov s1, s10
j24:
    vsub v0, v0, v0 | vsub v1, v1, v1 | mov s7, s13 | mov s8, s11
    vsub v2, v2, v2 | vsub v3, v3, v3 | add s14, s11, s5 | li s9, 11
    vsub v4, v4, v4 | vsub v5, v5, v5
    vsub v6, v6, v6 | vsub v7, v7, v7
    vld v8, [s8] | vld v9, [s14] | add s8, s8, s15 | add s14, s14, s15
    ld s16, [s7+0] | ld s24, [s7+1]
    ld s17, [s7+24] | ld s25, [s7+25]
    ld s18, [s7+48] | ld s26, [s7+49]
    ld s19, [s7+72] | ld s27, [s7+73]
    ld s20, [s7+96] | ld s28, [s7+97]
    ld s21, [s7+120] | ld s29, [s7+121]
    ld s22, [s7+144] | ld s30, [s7+145]
    ld s23, [s7+168] | ld s31, [s7+169] | add s7, s7, 2
b24:
    vmac v0, v8, s16 | vmac v1, v8, s17 | ld s16, [s7+0] | ld s17, [s7+24] | sub s9, s9, 1
    vmac v2, v8, s18 | vmac v3, v8, s19 | ld s18, [s7+48] | ld s19, [s7+72]
    vmac v4, v8, s20 | vmac v5, v8, s21 | ld s20, [s7+96] | ld s21, [s7+120]
    vmac v6, v8, s22 | vmac v7, v8, s23 | vld v8, [s8] | ld s22, [s7+144] | add s8, s8, s15
    vmac v0, v9, s24 | vmac v1, v9, s25 | ld s24, [s7+1] | ld s25, [s7+25]
    vmac v2, v9, s26 | vmac v3, v9, s27 | ld s26, [s7+49] | ld s27, [s7+73]
    vmac v4, v9, s28 | vmac v5, v9, s29 | ld s28, [s7+97] | ld s29, [s7+121]
    vmac v6, v9, s30 | vmac v7, v9, s31 | vld v9, [s14] | ld s30, [s7+145] | add s14, s14, s15
    ld s23, [s7+168] | ld s31, [s7+169] | add s7, s7, 2 | bnz s9, b24
    mov s2, s1 | vmac v0, v8, s16 | vmac v1, v8, s17 | add s11, s11, 8
    vmac v2, v8, s18 | vmac v3, v8, s19 | add s1, s1, 8 | sub s9, s11, s5
    vmac v4, v8, s20 | vmac v5, v8, s21 | sub s9, s9, 1032
    vmac v6, v8, s22 | vmac v7, v8, s23
    vmac v0, v9, s24 | vmac v1, v9, s25
    vmac v2, v9, s26 | vmac v3, v9, s27
    vmac v4, v9, s28 | vmac v5, v9, s29
    vmac v6, v9, s30 | vmac v7, v9, s31
    vst v0, [s2] | add s2, s2, s5
    vst v1, [s2] | add s2, s2, s5
    vst v2, [s2] | add s2, s2, s5
    vst v3, [s2] | add s2, s2, s5
    vst v4, [s2] | add s2, s2, s5
    vst v5, [s2] | add s2, s2, s5
    vst v6, [s2] | add s2, s2, s5
    vst v7, [s2] | add s2, s2, s5 | bnz s9, j24
    add s13, s13, 192 | shl s9, s5, 3
    add s10, s10, s9 | add s12, s12, 8
    sub s9, s12, s4
    bnz s9, i24
    j done
k32:
    li s13, AB | li s10, CB
i32:
    li s11, BB | mov s1, s10
j32:
    vsub v0, v0, v0 | vsub v1, v1, v1 | mov s7, s13 | mov s8, s11
    vsub v2, v2, v2 | vsub v3, v3, v3 | add s14, s11, s5 | li s9, 15
    vsub v4, v4, v4 | vsub v5, v5, v5
    vsub v6, v6, v6 | vsub v7, v7, v7
    vld v8, [s8] | vld v9, [s14] | add s8, s8, s15 | add s14, s14, s15
    ld s16, [s7+0] | ld s24, [s7+1]
    ld s17, [s7+32] | ld s25, [s7+33]
    ld s18, [s7+64] | ld s26, [s7+65]
    ld s19, [s7+96] | ld s27, [s7+97]
    ld s20, [s7+128] | ld s28, [s7+129]
    ld s21, [s7+160] | ld s29, [s7+161]
    ld s22, [s7+192] | ld s30, [s7+193]
    ld s23, [s7+224] | ld s31, [s7+225] | add s7, s7, 2
b32:
    vmac v0, v8, s16 | vmac v1, v8, s17 | ld s16, [s7+0] | ld s17, [s7+32] | sub s9, s9, 1
    vmac v2, v8, s18 | vmac v3, v8, s19 | ld s18, [s7+64] | ld s19, [s7+96]
    vmac v4, v8, s20 | vmac v5, v8, s21 | ld s20, [s7+128] | ld s21, [s7+160]
    vmac v6, v8, s22 | vmac v7, v8, s23 | vld v8, [s8] | ld s22, [s7+192] | add s8, s8, s15
    vmac v0, v9, s24 | vmac v1, v9, s25 | ld s24, [s7+1] | ld s25, [s7+33]
    vmac v2, v9, s26 | vmac v3, v9, s27 | ld s26, [s7+65] | ld s27, [s7+97]
    vmac v4, v9, s28 | vmac v5, v9, s29 | ld s28, [s7+129] | ld s29, [s7+161]
    vmac v6, v9, s30 | vmac v7, v9, s31 | vld v9, [s14] | ld s30, [s7+193] | add s14, s14, s15
    ld s23, [s7+224] | ld s31, [s7+225] | add s7, s7, 2 | bnz s9, b32
    mov s2, s1 | vmac v0, v8, s16 | vmac v1, v8, s17 | add s11, s11, 8
    vmac v2, v8, s18 | vmac v3, v8, s19 | add s1, s1, 8 | sub s9, s11, s5
    vmac v4, v8, s20 | vmac v5, v8, s21 | sub s9, s9, 1032
    vmac v6, v8, s22 | vmac v7, v8, s23
    vmac v0, v9, s24 | vmac v1, v9, s25
    vmac v2, v9, s26 | vmac v3, v9, s27
    vmac v4, v9, s28 | vmac v5, v9, s29
    vmac v6, v9, s30 | vmac v7, v9, s31
    vst v0, [s2] | add s2, s2, s5
    vst v1, [s2] | add s2, s2, s5
    vst v2, [s2] | add s2, s2, s5
    vst v3, [s2] | add s2, s2, s5
    vst v4, [s2] | add s2, s2, s5
    vst v5, [s2] | add s2, s2, s5
    vst v6, [s2] | add s2, s2, s5
    vst v7, [s2] | add s2, s2, s5 | bnz s9, j32
    add s13, s13, 256 | shl s9, s5, 3
    add s10, s10, s9 | add s12, s12, 8
    sub s9, s12, s4
    bnz s9, i32
    j done
done:
    mul s9, s4, s5 | li s10, CB
    dstore s3, s10, s9, 1
    halt
