a = mul x, 0x55555555
b = shr x, 1
a = add a, b
b = shr x, 3
a = sub a, b
a = shr a, 30
ret a
