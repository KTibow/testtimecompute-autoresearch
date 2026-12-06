# median3x3 (naive scalar): s1=img, s2=out, s3=H, s4=W
.equ OB, 8192
    add s6, s4, 2                      # P = W + 2 (padded row stride)
    mov s12, s1 | mov s15, s3
    add s16, s6, 1                     # &pad[1][1]
pad_loop:
    dload s16, s12, s4, 0 | add s16, s16, s6 | add s12, s12, s4
    sub s15, s15, 1
    bnz s15, pad_loop
    dwait 0
    li s12, 0 | li s13, OB
    mov s15, s3
iloop:
    mov s14, s4
jloop:
    add s16, s12, s6
    add s17, s16, s6
    ld s20, [s12+0]
    ld s21, [s12+1]
    ld s22, [s12+2]
    ld s23, [s16+0]
    ld s24, [s16+1]
    ld s25, [s16+2]
    ld s26, [s17+0]
    ld s27, [s17+1]
    ld s28, [s17+2]
    min s21, s21, s22 | max s22, s21, s22
    min s24, s24, s25 | max s25, s24, s25
    min s27, s27, s28 | max s28, s27, s28
    min s20, s20, s21 | max s21, s20, s21
    min s23, s23, s24 | max s24, s23, s24
    min s26, s26, s27 | max s27, s26, s27
    min s21, s21, s22 | max s22, s21, s22
    min s24, s24, s25 | max s25, s24, s25
    min s27, s27, s28 | max s28, s27, s28
    min s20, s20, s23 | max s23, s20, s23
    min s25, s25, s28 | max s28, s25, s28
    min s24, s24, s27 | max s27, s24, s27
    min s23, s23, s26 | max s26, s23, s26
    min s21, s21, s24 | max s24, s21, s24
    min s22, s22, s25 | max s25, s22, s25
    min s24, s24, s27 | max s27, s24, s27
    min s24, s24, s22 | max s22, s24, s22
    min s26, s26, s24 | max s24, s26, s24
    min s24, s24, s22 | max s22, s24, s22
    st s24, [s13] | add s13, s13, 1 | add s12, s12, 1
    sub s14, s14, 1
    bnz s14, jloop
    add s12, s12, 2 | sub s15, s15, 1
    bnz s15, iloop
    mul s9, s3, s4 | li s13, OB
    dstore s2, s13, s9, 1
    halt
