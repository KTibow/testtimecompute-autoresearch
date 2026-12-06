# scan (naive scalar): s1=x, s2=y, s3=n
    li s10, 0 | li s11, 8192
    dload s10, s1, s3, 0
    li s5, 0 | mov s6, s3
    mov s12, s11
    dwait 0
loop:
    ld s7, [s10] | add s10, s10, 1 | sub s6, s6, 1
    add s5, s5, s7
    st s5, [s12] | add s12, s12, 1 | bnz s6, loop
    dstore s2, s11, s3, 1
    halt
