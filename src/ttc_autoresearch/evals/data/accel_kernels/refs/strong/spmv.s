# spmv (strong): s1=rowptr, s2=col, s3=val, s4=x, s5=y, s6=m, s7=n
.equ PB, 10240
    li s10, 0 | li s11, 512              # rowptr @0, col @512, val @4608, x @8704, y @9728, P @10240 (P[0]=0)
    li s12, 4608 | li s13, 8704
    li s14, 9728 | add s15, s6, 1
    dload s10, s1, s15, 0 | add s17, s10, s6
    dload s13, s4, s7, 1
    dwait 0 | vbc v15, 7
    ld s18, [s17]                        # nnz
    dload s11, s2, s18, 0 | add s19, s18, 15
    dload s12, s3, s18, 0 | shr s19, s19, 4
    li s20, PB + 1 | li s16, PB
    dwait 0
    dwait 1
    bz s19, rowsetup
prod:
    vld v0, [s11+0] | vld v2, [s12+0] | sub s19, s19, 1
    vld v1, [s11+8] | vld v3, [s12+8] | add s11, s11, 16 | add s12, s12, 16
    nop
    nop
    nop
    vgather v4, [s13+v0]
    vgather v5, [s13+v1]
    nop
    nop
    nop
    nop
    vmul v2, v2, v4
    vmul v3, v3, v5
    nop
    nop
    valign v4, v14, v2, 7
    valign v5, v14, v3, 7
    nop
    vadd v2, v2, v4
    vadd v3, v3, v5
    valign v4, v14, v2, 6
    valign v5, v14, v3, 6
    nop
    vadd v2, v2, v4
    vadd v3, v3, v5
    valign v4, v14, v2, 4
    valign v5, v14, v3, 4
    nop
    vadd v2, v2, v4
    vadd v3, v3, v5
    vperm v4, v2, v15 | vadd v2, v2, v13
    vperm v5, v3, v15
    vst v2, [s20+0]
    vadd v13, v13, v4
    nop
    vadd v3, v3, v13 | vadd v13, v13, v5
    nop
    vst v3, [s20+8] | add s20, s20, 16 | bnz s19, prod
rowsetup:
    add s21, s6, 15 | mov s22, s14
    shr s21, s21, 4 | li s10, 0
rows:
    vld v0, [s10+0] | vld v2, [s10+1] | sub s21, s21, 1
    vld v1, [s10+8] | vld v3, [s10+9] | add s10, s10, 16
    nop
    nop
    nop
    vgather v4, [s16+v0] | vgather v6, [s16+v2]
    vgather v5, [s16+v1] | vgather v7, [s16+v3]
    nop
    nop
    nop
    nop
    vsub v6, v6, v4
    vsub v7, v7, v5
    vst v6, [s22+0]
    vst v7, [s22+8] | add s22, s22, 16 | bnz s21, rows
    dstore s5, s14, s6, 1
    halt
