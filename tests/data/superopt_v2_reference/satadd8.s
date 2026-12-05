s = and x, 0x7F7F7F7F
t = and y, 0x7F7F7F7F
s = add s, t
u = xor x, y
u = and u, 0x80808080
s = xor s, u
a = and x, y
o = or x, y
n = not s
o = and o, n
c = or a, o
c = and c, 0x80808080
c = shr c, 7
c = mul c, 0xFF
r = or s, c
ret r
