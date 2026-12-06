# fir (quick vectorised): s1=x (n+T-1), s2=h (T), s3=y (n), s4=n, s5=T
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
