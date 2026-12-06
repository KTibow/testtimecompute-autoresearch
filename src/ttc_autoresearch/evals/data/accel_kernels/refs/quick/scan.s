# scan (quick vectorised): s1=x, s2=y, s3=n
    li s10, 0 | li s11, 8192
    dload s10, s1, s3, 0
    shr s6, s3, 3 | mov s12, s11
    vbc v15, 7
    dwait 0
loop:
    vld v0, [s10] | add s10, s10, 8 | sub s6, s6, 1
    valign v1, v14, v0, 7
    vadd v0, v0, v1
    valign v1, v14, v0, 6
    vadd v0, v0, v1
    valign v1, v14, v0, 4
    vadd v0, v0, v1
    vadd v0, v0, v2
    vperm v2, v0, v15
    vst v0, [s12] | add s12, s12, 8 | bnz s6, loop
    dstore s2, s11, s3, 1
    halt
