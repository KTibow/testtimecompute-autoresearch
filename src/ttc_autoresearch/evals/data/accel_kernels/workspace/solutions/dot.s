# dot: worked example - a plain scalar implementation (this is the "naive" level that earns 0.1 credit)
.equ SX, 0
.equ SY, 8192
.equ SOUT, 16384
    li s10, SX | li s11, SY
    dload s10, s1, s4, 0          # x -> scratchpad
    dload s11, s2, s4, 0          # y -> scratchpad
    li s5, 0 | mov s6, s4         # s5 = acc, s6 = remaining
    dwait 0
loop:
    ld s7, [s10] | ld s8, [s11] | add s10, s10, 1 | add s11, s11, 1
    mul s9, s7, s8 | sub s6, s6, 1
    add s5, s5, s9 | bnz s6, loop
    li s12, SOUT
    st s5, [s12]
    dstore s3, s12, 1, 1
    halt
