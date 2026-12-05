q = shr x, 2
t = shr x, 4
q = add q, t
t = shr q, 4
q = add q, t
t = shr q, 8
q = add q, t
t = shr q, 16
q = add q, t
r = mul q, 3
r = sub x, r
r = mul r, 11
r = shr r, 5
q = add q, r
ret q
