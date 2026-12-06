# conv3x3 (naive scalar): s1=img, s2=w, s3=out, s4=H, s5=W
.equ WB, 8000
.equ OB, 8192
    add s6, s5, 2                      # P = W + 2 (padded row stride)
    mov s12, s1 | mov s15, s4
    add s16, s6, 1                     # &pad[1][1]
pad_loop:
    dload s16, s12, s5, 0 | add s16, s16, s6 | add s12, s12, s5
    sub s15, s15, 1
    bnz s15, pad_loop
    li s7, WB
    dload s7, s2, 9, 0
    dwait 0
    ld s20, [s7+0] | ld s21, [s7+1]
    ld s22, [s7+2] | ld s23, [s7+3]
    ld s24, [s7+4] | ld s25, [s7+5]
    ld s26, [s7+6] | ld s27, [s7+7]
    ld s28, [s7+8]
    li s12, 0 | li s13, OB             # s12 = window top-left, s13 = &out
    mov s15, s4
iloop:
    mov s14, s5
jloop:
    add s16, s12, s6 | li s10, 0
    add s17, s16, s6
    ld s8, [s12+0]
    mul s8, s8, s20
    add s10, s10, s8
    ld s8, [s12+1]
    mul s8, s8, s21
    add s10, s10, s8
    ld s8, [s12+2]
    mul s8, s8, s22
    add s10, s10, s8
    ld s8, [s16+0]
    mul s8, s8, s23
    add s10, s10, s8
    ld s8, [s16+1]
    mul s8, s8, s24
    add s10, s10, s8
    ld s8, [s16+2]
    mul s8, s8, s25
    add s10, s10, s8
    ld s8, [s17+0]
    mul s8, s8, s26
    add s10, s10, s8
    ld s8, [s17+1]
    mul s8, s8, s27
    add s10, s10, s8
    ld s8, [s17+2]
    mul s8, s8, s28
    add s10, s10, s8
    add s10, s10, 64
    sra s10, s10, 7
    max s10, s10, 0
    min s10, s10, 255
    st s10, [s13] | add s13, s13, 1 | add s12, s12, 1
    sub s14, s14, 1
    bnz s14, jloop
    add s12, s12, 2 | sub s15, s15, 1
    bnz s15, iloop
    mul s9, s4, s5 | li s13, OB
    dstore s3, s13, s9, 1
    halt
