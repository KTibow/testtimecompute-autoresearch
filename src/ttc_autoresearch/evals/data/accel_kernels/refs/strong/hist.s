# hist (strong): s1=x, s2=counts, s3=n
.equ H0, 8192
.equ H1, 10248
.equ OUT, 12304
    li s10, 0 | li s11, H0
    dload s10, s1, s3, 0 | li s12, H1
    viota v15 | shr s9, s3, 5
    dwait 0
grp:
    vld v0, [s10+0] | vld v1, [s10+8] | sub s9, s9, 1
    vld v2, [s10+16] | vld v3, [s10+24] | add s10, s10, 32
    nop
    nop
    nop
    vshl v4, v0, 3 | vshl v5, v1, 3
    vshl v6, v2, 3 | vshl v7, v3, 3
    vadd v4, v4, v15 | vadd v5, v5, v15
    vadd v6, v6, v15 | vadd v7, v7, v15
    vgather v8, [s11+v4] | vgather v9, [s12+v5]
    nop
    nop
    nop
    nop
    nop
    vadd v8, v8, 1 | vadd v9, v9, 1
    nop
    vscatter v8, [s11+v4] | vscatter v9, [s12+v5]
    vgather v10, [s11+v6] | vgather v11, [s12+v7]
    nop
    nop
    nop
    nop
    nop
    vadd v10, v10, 1 | vadd v11, v11, 1
    nop
    vscatter v10, [s11+v6] | vscatter v11, [s12+v7] | bnz s9, grp
    li s11, H0 | li s12, H1
    li s13, OUT | li s9, 128
red:
    vld v0, [s11+0] | vld v2, [s12+0] | sub s9, s9, 1
    vld v1, [s11+8] | vld v3, [s12+8] | add s11, s11, 16 | add s12, s12, 16
    nop
    nop
    nop
    vadd v0, v0, v2
    vadd v1, v1, v3
    vrsum s20, v0
    vrsum s21, v1
    nop
    nop
    st s20, [s13+0]
    st s21, [s13+1] | add s13, s13, 2 | bnz s9, red
    li s13, OUT
    dstore s2, s13, 256, 1
    halt
