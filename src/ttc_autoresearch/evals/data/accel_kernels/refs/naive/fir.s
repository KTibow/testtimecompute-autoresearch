# fir (naive scalar): s1=x (n+T-1), s2=h (T), s3=y (n), s4=n, s5=T
    li s10, 0 | li s11, 8192
    li s12, 8256 | add s13, s4, s5
    sub s13, s13, 1
    dload s10, s1, s13, 0
    dload s11, s2, s5, 0
    mov s20, s10 | mov s21, s4         # s20 = &x[i], s21 = outputs left
    mov s22, s12
    dwait 0
iloop:
    li s6, 0 | mov s23, s20
    mov s24, s11 | mov s25, s5
kloop:
    ld s7, [s23] | ld s8, [s24] | add s23, s23, 1 | add s24, s24, 1
    mul s9, s7, s8 | sub s25, s25, 1
    add s6, s6, s9 | bnz s25, kloop
    st s6, [s22] | add s22, s22, 1 | add s20, s20, 1
    sub s21, s21, 1
    bnz s21, iloop
    dstore s3, s12, s4, 1
    halt
