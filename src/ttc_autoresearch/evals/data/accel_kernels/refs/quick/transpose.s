# transpose (quick vectorised, gathers): s1=A (RxC), s2=B (CxR), s3=R, s4=C
    li s10, 0 | li s11, 8192
    mul s12, s3, s4
    dload s10, s1, s12, 0
    viota v1 | shr s21, s3, 3            # v1 = lane * C (gather offsets)
    vmul v1, v1, s4 | li s20, 0          # s20 = i (row block start)
    dwait 0
iblk:
    mul s22, s20, s4 | li s23, 0         # s22 = &A[i][0], s23 = j
    add s24, s11, s20                    # s24 = &B[0][i]
jloop:
    add s25, s22, s23 | add s23, s23, 1
    vgather v0, [s25+v1] | sub s26, s23, s4
    vst v0, [s24] | add s24, s24, s3 | bnz s26, jloop
    add s20, s20, 8 | sub s21, s21, 1
    bnz s21, iblk
    dstore s2, s11, s12, 1
    halt
