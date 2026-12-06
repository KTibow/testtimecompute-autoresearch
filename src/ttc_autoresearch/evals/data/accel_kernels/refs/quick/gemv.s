# gemv (quick vectorised): s1=A, s2=x, s3=y, s4=m, s5=n
    mul s12, s4, s5 | li s10, 0
    li s11, 16384 | li s13, 16640
    dload s10, s1, s12, 0
    dload s11, s2, s5, 0
    mov s20, s10 | mov s21, s4
    mov s22, s13 | shr s9, s5, 3
    dwait 0
row:
    vsub v0, v0, v0 | mov s23, s11 | mov s24, s9
col:
    vld v1, [s20] | vld v2, [s23] | add s20, s20, 8 | add s23, s23, 8
    sub s24, s24, 1
    vmac v0, v1, v2 | bnz s24, col
    vrsum s6, v0 | sub s21, s21, 1
    st s6, [s22] | add s22, s22, 1 | bnz s21, row
    dstore s3, s13, s4, 1
    halt
