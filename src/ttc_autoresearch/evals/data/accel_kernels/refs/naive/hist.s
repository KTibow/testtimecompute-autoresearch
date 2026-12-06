# hist (naive scalar): s1=x, s2=counts, s3=n
    li s10, 0 | li s11, 8192           # x at 0, counts at 8192 (scratchpad starts zeroed)
    dload s10, s1, s3, 0
    mov s6, s3
    dwait 0
loop:
    ld s7, [s10] | add s10, s10, 1 | sub s6, s6, 1
    add s8, s7, s11
    ld s9, [s8]
    add s9, s9, 1
    st s9, [s8] | bnz s6, loop
    dstore s2, s11, 256, 1
    halt
