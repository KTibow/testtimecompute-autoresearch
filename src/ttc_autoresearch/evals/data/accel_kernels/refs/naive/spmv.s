# spmv (naive scalar): s1=rowptr, s2=col, s3=val, s4=x, s5=y, s6=m, s7=n
    li s10, 0 | li s11, 512            # rowptr @0, col @512, val @4608, x @8704, y @9728
    li s12, 4608 | li s13, 8704
    li s14, 9728 | add s15, s6, 1
    dload s10, s1, s15, 0
    dload s13, s4, s7, 0
    dwait 0
    add s17, s10, s6
    ld s18, [s17]                      # nnz = rowptr[m]
    dload s11, s2, s18, 0
    dload s12, s3, s18, 0
    mov s20, s10 | mov s21, s6         # s20 = &rowptr[i], s21 = rows left
    mov s22, s14
    dwait 0
iloop:
    ld s23, [s20] | ld s24, [s20+1]
    li s25, 0
    sub s26, s24, s23 | add s27, s11, s23
    add s28, s12, s23
    bz s26, store
kloop:
    ld s7, [s27] | ld s8, [s28] | add s27, s27, 1 | add s28, s28, 1
    add s9, s7, s13 | sub s26, s26, 1
    ld s9, [s9]
    mul s9, s9, s8
    add s25, s25, s9 | bnz s26, kloop
store:
    st s25, [s22] | add s22, s22, 1 | add s20, s20, 1
    sub s21, s21, 1
    bnz s21, iloop
    dstore s5, s14, s6, 1
    halt
