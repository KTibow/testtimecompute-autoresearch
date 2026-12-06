# gemm (quick vectorised): s1=A (MxK), s2=B (KxN), s3=C (MxN), s4=M, s5=N, s6=K
    li s10, 0 | li s11, 1024
    li s12, 2048 | mul s13, s4, s6
    mul s14, s6, s5
    dload s10, s1, s13, 0
    dload s11, s2, s14, 0
    mul s15, s4, s5
    mov s20, s10 | mov s21, s4         # s20 = &A[i][0], s21 = rows left
    mov s22, s12 | shr s28, s5, 3      # s22 = &C[i][j], s28 = vectors per row
    dwait 0
iloop:
    mov s23, s11 | mov s24, s28        # s23 = &B[0][j]
jloop:
    vsub v0, v0, v0 | mov s25, s20
    mov s26, s23 | mov s27, s6
kloop:
    ld s8, [s25] | vld v1, [s26] | add s25, s25, 1 | add s26, s26, s5
    sub s27, s27, 1
    vmac v0, v1, s8 | bnz s27, kloop
    vst v0, [s22] | add s22, s22, 8 | add s23, s23, 8
    sub s24, s24, 1
    bnz s24, jloop
    add s20, s20, s6 | sub s21, s21, 1
    bnz s21, iloop
    dstore s3, s12, s15, 1
    halt
