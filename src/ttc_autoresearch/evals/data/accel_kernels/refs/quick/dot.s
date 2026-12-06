# dot (quick vectorised): s1=x, s2=y, s3=out, s4=n
    li s10, 0 | li s11, 8192
    dload s10, s1, s4, 0
    dload s11, s2, s4, 0
    shr s6, s4, 3
    dwait 0
loop:
    vld v1, [s10] | vld v2, [s11] | add s10, s10, 8 | add s11, s11, 8
    sub s6, s6, 1
    vmac v0, v1, v2 | bnz s6, loop
    vrsum s5, v0
    li s12, 16384
    st s5, [s12]
    dstore s3, s12, 1, 1
    halt
