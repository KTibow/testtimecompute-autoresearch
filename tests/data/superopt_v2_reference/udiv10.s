q = shr x, 1
t = shr x, 2
q = add q, t
t = shr q, 4
q = add q, t
t = shr q, 8
q = add q, t
t = shr q, 16
q = add q, t
q = shr q, 3
r = mul q, 10
r = sub x, r
r = add r, 6
r = shr r, 4
q = add q, r
ret q
