# scan (strong): s1=x, s2=y, s3=n
.equ YB, 8200
    li s20, 0 | mov s21, s1                    # s20 = chunk tag / index, s21 = DRAM pointer
    mov s22, s3 | li s23, 0                    # s22 = words left to issue, s23 = scratchpad offset
issue:
    min s24, s22, 1024
    dload s23, s21, s24, s20 | add s20, s20, 1 | sub s22, s22, s24
    add s21, s21, 1024 | add s23, s23, 1024
    bnz s22, issue
    vbc v15, 7 | li s20, 0
    li s10, 0 | li s11, YB
    mov s22, s3 | mov s21, s2
chunk:
    min s24, s22, 1024
    dwait s20 | shr s9, s24, 5 | sub s22, s22, s24
    add s20, s20, 1
grp:
    vld v0, [s10+0] | vld v1, [s10+8] | sub s9, s9, 1
    vld v2, [s10+16] | vld v3, [s10+24] | add s10, s10, 32
    nop
    nop
    nop
    valign v4, v14, v0, 7 | valign v5, v14, v1, 7
    valign v6, v14, v2, 7 | valign v7, v14, v3, 7
    nop
    vadd v0, v0, v4 | vadd v1, v1, v5
    vadd v2, v2, v6 | vadd v3, v3, v7
    valign v4, v14, v0, 6 | valign v5, v14, v1, 6
    valign v6, v14, v2, 6 | valign v7, v14, v3, 6
    nop
    vadd v0, v0, v4 | vadd v1, v1, v5
    vadd v2, v2, v6 | vadd v3, v3, v7
    valign v4, v14, v0, 4 | valign v5, v14, v1, 4
    valign v6, v14, v2, 4 | valign v7, v14, v3, 4
    nop
    vadd v0, v0, v4 | vadd v1, v1, v5
    vadd v2, v2, v6 | vadd v3, v3, v7
    vperm v4, v0, v15 | vadd v0, v0, v13
    vperm v5, v1, v15 | vperm v6, v2, v15
    vst v0, [s11+0] | vperm v7, v3, v15
    vadd v13, v13, v4
    nop
    vadd v1, v1, v13 | vadd v13, v13, v5
    nop
    vst v1, [s11+8] | vadd v2, v2, v13 | vadd v13, v13, v6
    nop
    vst v2, [s11+16] | vadd v3, v3, v13 | vadd v13, v13, v7
    nop
    vst v3, [s11+24] | add s11, s11, 32 | bnz s9, grp
    sub s25, s11, s24
    dstore s21, s25, s24, 0 | add s21, s21, s24
    bnz s22, chunk
    halt
