# transpose (naive scalar): s1=A (RxC), s2=B (CxR), s3=R, s4=C
    li s10, 0 | li s11, 8192
    mul s12, s3, s4
    dload s10, s1, s12, 0
    mov s20, s10 | li s21, 0           # s20 = &A[i][0], s21 = i
    dwait 0
iloop:
    add s22, s11, s21 | mov s23, s4    # s22 = &B[0][i], s23 = cols left
    mov s24, s20
jloop:
    ld s7, [s24] | add s24, s24, 1 | sub s23, s23, 1
    st s7, [s22] | add s22, s22, s3 | bnz s23, jloop
    add s20, s20, s4 | add s21, s21, 1
    sub s25, s21, s3
    bnz s25, iloop
    dstore s2, s11, s12, 1
    halt
