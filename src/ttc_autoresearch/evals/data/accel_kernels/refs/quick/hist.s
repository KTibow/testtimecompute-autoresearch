# hist (quick): s1=x, s2=counts, s3=n   (scalar, but loads paired; one dependency chain)
    li s10, 0 | li s11, 8192
    dload s10, s1, s3, 0
    shr s6, s3, 1
    dwait 0
loop:
    ld s7, [s10] | ld s12, [s10+1] | add s10, s10, 2 | sub s6, s6, 1
    add s8, s7, s11 | add s13, s12, s11
    ld s9, [s8]
    add s9, s9, 1
    st s9, [s8]
    ld s14, [s13]
    add s14, s14, 1
    st s14, [s13] | bnz s6, loop
    dstore s2, s11, 256, 1
    halt
