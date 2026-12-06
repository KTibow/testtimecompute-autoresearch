# transpose (strong): s1=A (RxC), s2=B (CxR), s3=R, s4=C
.equ BB, 16384
    shr s6, s4, 3                        # S = C + 8 if C/8 even else C
    and s6, s6, 1
    seq s6, s6, 0
    shl s6, s6, 3
    add s6, s6, s4 | li s20, 0           # s6 = S ; s20 = row
    li s21, 0 | mov s22, s1              # s21 = spm row address, s22 = DRAM row pointer
rows:
    shr s23, s20, 3 | add s20, s20, 1
    min s23, s23, 7 | sub s24, s20, s3
    dload s21, s22, s4, s23 | add s21, s21, s6 | add s22, s22, s4
    bnz s24, rows
    viota v8 | li s20, 0                 # v8..v11 = lane*S + {0,1,2,3}
    vmul v8, v8, s6 | li s27, 0          # s27 = block index
    vadd v9, v8, 1 | vadd v10, v8, 2
    vadd v11, v8, 3 | shl s28, s6, 3     # s28 = 8*S
iblk:
    min s23, s27, 7 | mul s25, s27, s28  # s25 = &A[i][0] in scratchpad
    dwait s23 | li s24, BB
    add s24, s24, s20 | shr s26, s4, 2   # s24 = &B[0][i]
jloop:
    vgather v0, [s25+v8] | vgather v1, [s25+v9] | sub s26, s26, 1
    vgather v2, [s25+v10] | vgather v3, [s25+v11] | add s25, s25, 4
    nop
    nop
    nop
    nop
    vst v0, [s24] | add s24, s24, s3
    vst v1, [s24] | add s24, s24, s3
    vst v2, [s24] | add s24, s24, s3
    vst v3, [s24] | add s24, s24, s3 | bnz s26, jloop
    add s20, s20, 8 | add s27, s27, 1
    sub s23, s20, s3
    bnz s23, iblk
    mul s12, s3, s4 | li s11, BB
    dstore s2, s11, s12, 1
    halt
