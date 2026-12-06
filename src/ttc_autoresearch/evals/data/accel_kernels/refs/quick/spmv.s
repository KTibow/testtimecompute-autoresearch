# spmv (quick): s1=rowptr, s2=col, s3=val, s4=x, s5=y, s6=m, s7=n
# vector pass: prod[k] = val[k] * x[col[k]] (gathers); then scalar per-row sums of prod
.equ PB, 10240
    li s10, 0 | li s11, 512              # rowptr @0, col @512, val @4608, x @8704, y @9728
    li s12, 4608 | li s13, 8704
    li s14, 9728 | add s15, s6, 1
    dload s10, s1, s15, 0
    dload s13, s4, s7, 0
    add s17, s10, s6
    dwait 0
    ld s18, [s17]                        # nnz
    dload s11, s2, s18, 0
    dload s12, s3, s18, 0
    add s19, s18, 7 | li s20, PB
    shr s19, s19, 3
    dwait 0
    bz s19, rows
prod:
    vld v1, [s11] | vld v2, [s12] | add s11, s11, 8 | add s12, s12, 8
    vgather v3, [s13+v1] | sub s19, s19, 1
    vmul v3, v3, v2
    vst v3, [s20] | add s20, s20, 8 | bnz s19, prod
rows:
    mov s20, s10 | mov s21, s6
    mov s22, s14
iloop:
    ld s23, [s20] | ld s24, [s20+1]
    li s25, 0
    sub s26, s24, s23 | add s27, s23, PB
    bz s26, store
kloop:
    ld s8, [s27] | add s27, s27, 1 | sub s26, s26, 1
    add s25, s25, s8 | bnz s26, kloop
store:
    st s25, [s22] | add s22, s22, 1 | add s20, s20, 1
    sub s21, s21, 1
    bnz s21, iloop
    dstore s5, s14, s6, 1
    halt
