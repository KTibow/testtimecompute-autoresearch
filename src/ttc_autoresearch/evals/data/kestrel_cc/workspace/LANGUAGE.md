# KL: the Kestrel loop language

KL is a small array language for Kestrel-8 kernels. Its syntax is a strict subset of Python, so programs can be
parsed with Python's `ast` module, but its **semantics are its own** (32-bit wrap-around integers, 0/1 booleans).
`kestrel/lang.py` is the normative definition: `parse()` accepts exactly the language below and `interpret()` is
the reference semantics (it compiles a program to Python with explicit wrapping and bounds checks).

## Program

A program is exactly one function named `kernel` (a module docstring and comments are allowed):

```python
def kernel(A: In(16, 24, lo=-1000, hi=1000), w: In(24), out: Out(16), shift: Int(lo=0, hi=7)):
    t = zeros(16)
    for i in range(16):
        s = 0
        for j in range(24):
            s += A[i, j] * w[j]
        t[i] = s >> shift
    for i in range(16):
        if t[i] > 100 and (i & 1) == 0:
            out[i] = 100
        else:
            out[i] = max(t[i], -t[i] if i > 0 else 0)
```

### Parameters (1 to 16, each with an annotation)

| Annotation | Meaning |
|---|---|
| `In(d0)` / `In(d0, d1)` | input array, 1-D or 2-D (row-major), read-only. Optional `lo=`, `hi=` (integer literals) declare the range of every element: the program is only ever run with inputs inside the declared range (default: the whole int32 range). |
| `Out(d0)` / `Out(d0, d1)` | output array. **Starts as all zeros.** Its final contents are the program's result. It may also be read. |
| `Int(lo=..., hi=...)` | int32 scalar parameter (read-only), with an optional declared range (default int32). |

Dimensions are integer literals, 1..4096. All arrays together (parameters and local arrays) hold at most 16384
words.

### Statements

| Statement | Meaning |
|---|---|
| `t = zeros(d0)` / `t = zeros(d0, d1)` | local array (all zeros), only at the top level of `kernel`, before its first use |
| `x = e` | scalar variable assignment |
| `x op= e` | same as `x = x op e`, for `op` in `+ - * & \| ^ << >>` |
| `A[i] = e`, `A[i, j] = e` | element store (not to `In` arrays) |
| `A[i] op= e` | same as `A[i] = A[i] op e` |
| `for v in range(stop)` / `range(start, stop)` / `range(start, stop, step)` | counted loop, see below |
| `if c:` / `elif c:` / `else:` | `c` is true when non-zero |
| `pass` | nothing |

There are no `while`, `break`, `continue`, `return`, function calls (other than the built-ins below), or
statements of other kinds.

**Scalar variables** are any other names that are assigned. They are global to the kernel, hold int32 values and
**start at 0**. A variable must be assigned somewhere textually before its first read (this is a syntactic rule; the
value read is whatever was last assigned, or 0).

**Loops.** `step` is a positive integer literal (default 1). `start` and `stop` are *affine bounds*: integer literals
and enclosing loop variables combined with `+`, `-`, multiplication by a literal, `min(...)` and `max(...)`. They are
evaluated once, when the loop starts; the loop runs `v = start, start+step, ...` while `v < stop` (possibly zero
times). The loop variable is read-only and only visible inside its loop. Loops nest at most 4 deep. A nested loop may
not reuse the name of an enclosing loop variable (sibling loops may).

### Expressions

| Expression | Meaning |
|---|---|
| integer literal | 0 .. 2**32-1, wrapped to int32 (so `4294967295` is -1); use unary minus for negative values |
| `x` | scalar variable, loop variable or `Int` parameter |
| `A[i]`, `A[i, j]` | element read; **every index must be in bounds whenever it is evaluated** (programs are only run on inputs for which this holds) |
| `a + b`, `a - b`, `a * b` | wrap-around 32-bit arithmetic (low 32 bits of the product) |
| `a & b`, `a \| b`, `a ^ b`, `~a` | bitwise |
| `a << b`, `a >> b` | shift left / arithmetic shift right by `b & 31` |
| `-a` | wrap-around negation |
| `a < b`, `a <= b`, `a > b`, `a >= b`, `a == b`, `a != b` | signed comparison, 1 or 0 (no chained comparisons) |
| `a and b`, `a or b`, `not a` | 1 or 0; `and` / `or` short-circuit (the right side is only evaluated when needed) |
| `a if c else b` | only the selected side is evaluated |
| `min(a, b, ...)`, `max(a, b, ...)` | signed |
| `abs(a)` | wrap-around (`abs(-2**31) == -2**31`) |

There is no division or modulo. Expressions have no side effects, so a compiler may evaluate them in any order;
"only evaluated when needed" matters only for out-of-bounds array reads, which are allowed in a branch that the
program does not take (e.g. `x[i - 1] if i > 0 else 0`).

## How a compiled program runs

See `ISA.md` section 8 and `README.md`: parameter *k* arrives in scalar register `s<k>` (the DRAM address of an
array, or the value of an `Int`), the In arrays are in DRAM, the Out arrays in DRAM start as garbage, and the
compiled program must leave every Out element in DRAM equal to the KL semantics' final value, then `halt`.
