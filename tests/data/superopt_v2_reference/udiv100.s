a0 = and x, 0xFFFF
a1 = shr x, 16
p00 = mul a0, 34079
p01 = mul a0, 20971
p10 = mul a1, 34079
p11 = mul a1, 20971
m = shr p00, 16
m = add m, p01
m2 = and m, 0xFFFF
m2 = add m2, p10
h = shr m, 16
h = add h, p11
t = shr m2, 16
h = add h, t
q = shr h, 5
ret q
