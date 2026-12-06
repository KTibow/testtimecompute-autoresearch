"""Seeded generator of KL workload programs for the kestrel_cc task (host-side; the hidden seed never leaves the host).

15 template families covering what an accelerator compiler sees in practice: elementwise maps (1-D, 2-D with
broadcasts), reductions (full, per-row, per-column), 1-D and 2-D stencils, small matrix products, matrix-vector
products, scans / recurrences, affine permutations (reverse, strided, transpose, pooling), data-dependent gathers and
scatters (lookup tables, histograms), data-dependent control flow, multi-stage pipelines through local arrays, and
triangular loop nests. Each family randomises its shapes (often not multiples of 8), value ranges, loop-body
expressions and coding style, so a compiler must handle the language generally rather than a list of programs.
"""

from __future__ import annotations

import random

FAMILIES = ("map1d", "map2d", "reduce", "rowreduce", "colreduce", "stencil1d", "stencil2d", "matmul", "matvec",
            "scan", "permute", "indirect", "branchy", "pipeline", "triangular")

RANGES = {"byte": (0, 255), "small": (-1000, 1000), "mid": (-(1 << 15), 1 << 15), "full": (-(1 << 31), (1 << 31) - 1)}


def _rng_decl(r: random.Random, allow_full: bool = True) -> str:
    kinds = ["byte", "small", "small", "mid"] + (["full"] if allow_full else [])
    lo, hi = RANGES[r.choice(kinds)]
    if (lo, hi) == RANGES["full"]:
        return ""
    return f", lo={lo}, hi={hi}"


def _odd_size(r: random.Random, lo: int, hi: int) -> int:
    """Sizes are multiples of 8 about a third of the time; otherwise anything in range."""
    n = r.randint(lo, hi)
    if r.random() < 0.35:
        n = max(8, n // 8 * 8)
    return n


def rexpr(r: random.Random, leaves: list[str], depth: int, consts: bool = True) -> str:
    if depth <= 0 or r.random() < 0.2:
        if consts and r.random() < 0.15:
            return str(r.randint(1, 99))
        return r.choice(leaves)
    k = r.random()
    a = rexpr(r, leaves, depth - 1, consts)
    if k < 0.45:
        b = rexpr(r, leaves, depth - 1, consts)
        op = r.choice(["+", "-", "*", "+", "-", "*", "^", "&", "|"])
        return f"({a} {op} {b})"
    if k < 0.58:
        return f"({a} {r.choice(['>>', '>>', '<<'])} {r.randint(1, 7)})"
    if k < 0.74:
        b = rexpr(r, leaves, depth - 1, consts)
        return f"{r.choice(['min', 'max'])}({a}, {b})"
    if k < 0.80:
        return f"abs({a})"
    if k < 0.86:
        return f"(-{a})"
    c1, c2 = r.choice(leaves), rexpr(r, leaves, 0, consts)
    b = rexpr(r, leaves, depth - 1, consts)
    return f"({a} if {c1} {r.choice(['>', '<', '>=', '<=', '==', '!='])} {c2} else {b})"


def _hdr(params: list[str]) -> str:
    return "def kernel(" + ", ".join(params) + "):\n"


# ---- families ----------------------------------------------------------------------------------------------------
def g_map1d(r: random.Random) -> str:
    n = _odd_size(r, 200, 2000)
    nin = r.choice([1, 2, 2, 3])
    ins = ["x", "z", "u"][:nin]
    params = [f"{a}: In({n}{_rng_decl(r)})" for a in ins] + [f"y: Out({n})", "a: Int(lo=-64, hi=64)"]
    leaves = [f"{a}[i]" for a in ins] + ["a"]
    body = f"    for i in range({n}):\n        y[i] = {rexpr(r, leaves, r.randint(2, 4))}\n"
    if r.random() < 0.4:
        params.insert(-1, f"w: Out({n})")
        body += f"        w[i] = {rexpr(r, leaves + ['y[i]'], 2)}\n"
    return _hdr(params) + body


def g_map2d(r: random.Random) -> str:
    h, w = r.randint(6, 40), _odd_size(r, 8, 72)
    params = [f"A: In({h}, {w}{_rng_decl(r)})", f"col: In({w}{_rng_decl(r, False)})",
              f"row: In({h}{_rng_decl(r, False)})", f"B: Out({h}, {w})"]
    leaves = ["A[i, j]", "col[j]", "row[i]", "A[i, j]"]
    if r.random() < 0.5:
        params.append(f"C: In({h}, {w}{_rng_decl(r)})")
        leaves.append("C[i, j]")
    e = rexpr(r, leaves, r.randint(2, 4))
    if r.random() < 0.5:   # write-once with an explicit local
        body = f"    for i in range({h}):\n        for j in range({w}):\n            t = {e}\n" \
               f"            B[i, j] = {rexpr(r, ['t', 'row[i]', 'col[j]'], 1)}\n"
    else:
        body = f"    for i in range({h}):\n        for j in range({w}):\n            B[i, j] = {e}\n"
    return _hdr(params) + body


_RED = [("+", "0", "acc += {e}"), ("max", "-2147483648", "acc = max(acc, {e})"),
        ("min", "2147483647", "acc = min(acc, {e})"), ("^", "0", "acc ^= {e}"), ("|", "0", "acc |= {e}")]


def g_reduce(r: random.Random) -> str:
    n = _odd_size(r, 300, 4000)
    ins = ["x", "z"][:r.choice([1, 2])]
    params = [f"{a}: In({n}{_rng_decl(r)})" for a in ins]
    nred = r.choice([1, 1, 2])
    params.append(f"out: Out({nred})")
    leaves = [f"{a}[i]" for a in ins]
    body = ""
    reds = r.sample(_RED[:3] if r.random() < 0.8 else _RED, nred)
    for k, (_op, init, _f) in enumerate(reds):
        body += f"    acc{k} = {init}\n"
    body += f"    for i in range({n}):\n"
    for k, (_op, _init, f) in enumerate(reds):
        body += "        " + f.replace("acc", f"acc{k}").format(e=rexpr(r, leaves, r.randint(1, 3))) + "\n"
    for k in range(nred):
        body += f"    out[{k}] = acc{k}\n"
    return _hdr(params) + body


def g_rowreduce(r: random.Random) -> str:
    h, w = r.randint(8, 64), _odd_size(r, 16, 128)
    params = [f"A: In({h}, {w}{_rng_decl(r)})", f"v: In({w}{_rng_decl(r, False)})", f"out: Out({h})"]
    op, init, f = r.choice(_RED[:3])
    e = rexpr(r, ["A[i, j]", "v[j]", "A[i, j]"], r.randint(1, 3))
    post = r.choice(["s", "s >> 3", "(s + i) * 3", "max(s, 0)", "s ^ i"])
    body = (f"    for i in range({h}):\n        s = {init}\n        for j in range({w}):\n"
            f"            {f.replace('acc', 's').format(e=e)}\n        out[i] = {post}\n")
    return _hdr(params) + body


def g_colreduce(r: random.Random) -> str:
    h, w = r.randint(8, 64), _odd_size(r, 16, 128)
    params = [f"A: In({h}, {w}{_rng_decl(r)})", f"g: In({h}{_rng_decl(r, False)})", f"out: Out({w})"]
    e = rexpr(r, ["A[i, j]", "g[i]", "A[i, j]"], r.randint(1, 3))
    if r.random() < 0.5:   # accumulate straight into the (zero-initialised) output
        body = f"    for i in range({h}):\n        for j in range({w}):\n            out[j] += {e}\n"
    else:
        op, init, f = r.choice(_RED[:3])
        body = (f"    for j in range({w}):\n        s = {init}\n        for i in range({h}):\n"
                f"            {f.replace('acc', 's').format(e=e)}\n        out[j] = s\n")
    return _hdr(params) + body


def g_stencil1d(r: random.Random) -> str:
    n = _odd_size(r, 256, 2500)
    taps = r.randint(2, 7)
    ws = [r.randint(-9, 9) or 1 for _ in range(taps)]
    style = r.choice(["valid", "pad", "param"])
    if style == "valid":
        params = [f"x: In({n + taps - 1}{_rng_decl(r, False)})", f"y: Out({n})"]
        terms = " + ".join(f"{w} * x[i + {k}]" for k, w in enumerate(ws))
        body = f"    for i in range({n}):\n        y[i] = ({terms}) >> {r.randint(0, 4)}\n"
    elif style == "param":
        params = [f"x: In({n + taps - 1}{_rng_decl(r, False)})", f"h: In({taps}, lo=-128, hi=127)", f"y: Out({n})"]
        body = (f"    for i in range({n}):\n        s = 0\n        for k in range({taps}):\n"
                f"            s += h[k] * x[i + k]\n        y[i] = s\n")
    else:   # same-size output with zero padding at both ends
        params = [f"x: In({n}{_rng_decl(r, False)})", f"y: Out({n})"]
        half = taps // 2
        terms = " + ".join(f"{w} * (x[i + {k - half}] if i + {k - half} >= 0 and i + {k - half} < {n} else 0)"
                           .replace("+ -", "- ") for k, w in enumerate(ws))
        body = f"    for i in range({n}):\n        y[i] = {terms}\n"
    return _hdr(params) + body


def g_stencil2d(r: random.Random) -> str:
    h, w = r.randint(8, 40), _odd_size(r, 8, 64)
    style = r.choice(["valid", "pad", "weights"])
    ws = [r.randint(-8, 8) for _ in range(9)]
    post = r.choice(["min(max((acc + 8) >> 4, 0), 255)", "acc", "acc >> 2", "abs(acc)"])
    if style == "valid":
        params = [f"img: In({h + 2}, {w + 2}, lo=0, hi=255)", f"out: Out({h}, {w})"]
        terms = " + ".join(f"{ws[3 * di + dj]} * img[i + {di}, j + {dj}]" for di in range(3) for dj in range(3)
                           if ws[3 * di + dj])
        body = (f"    for i in range({h}):\n        for j in range({w}):\n            acc = {terms or '0'}\n"
                f"            out[i, j] = {post}\n")
    elif style == "weights":
        params = [f"img: In({h + 2}, {w + 2}, lo=0, hi=255)", "k: In(3, 3, lo=-16, hi=16)", f"out: Out({h}, {w})"]
        body = (f"    for i in range({h}):\n        for j in range({w}):\n            acc = 0\n"
                f"            for di in range(3):\n                for dj in range(3):\n"
                f"                    acc += k[di, dj] * img[i + di, j + dj]\n            out[i, j] = {post}\n")
    else:
        params = [f"img: In({h}, {w}, lo=0, hi=255)", f"out: Out({h}, {w})"]
        body = f"    for i in range({h}):\n        for j in range({w}):\n            acc = 0\n"
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                wt = ws[3 * (di + 1) + dj + 1]
                if not wt:
                    continue
                ii = f"i + {di}" if di > 0 else (f"i - {-di}" if di < 0 else "i")
                jj = f"j + {dj}" if dj > 0 else (f"j - {-dj}" if dj < 0 else "j")
                conds = []
                if di < 0:
                    conds.append("i > 0")
                if di > 0:
                    conds.append(f"i < {h - 1}")
                if dj < 0:
                    conds.append("j > 0")
                if dj > 0:
                    conds.append(f"j < {w - 1}")
                stmt = f"acc += {wt} * img[{ii}, {jj}]"
                if conds:
                    body += f"            if {' and '.join(conds)}:\n                {stmt}\n"
                else:
                    body += f"            {stmt}\n"
        body += f"            out[i, j] = {post}\n"
    return _hdr(params) + body


def g_matmul(r: random.Random) -> str:
    m, n, k = r.randint(6, 24), _odd_size(r, 8, 32), r.randint(6, 24)
    rg = _rng_decl(r)
    style = r.choice(["acc", "inplace", "bt"])
    epi = r.choice(["acc", "acc + bias[j]", "max(acc + bias[j], 0)", "(acc >> 6) + bias[j]"])
    params = [f"A: In({m}, {k}{rg})"]
    params.append(f"B: In({n}, {k}{rg})" if style == "bt" else f"B: In({k}, {n}{rg})")
    params += [f"bias: In({n}, lo=-1000, hi=1000)", f"C: Out({m}, {n})"]
    if style == "inplace":
        body = (f"    for i in range({m}):\n        for j in range({n}):\n            C[i, j] = bias[j]\n"
                f"        for p in range({k}):\n            for j in range({n}):\n"
                f"                C[i, j] += A[i, p] * B[p, j]\n")
    else:
        bb = "B[j, p]" if style == "bt" else "B[p, j]"
        body = (f"    for i in range({m}):\n        for j in range({n}):\n            acc = 0\n"
                f"            for p in range({k}):\n                acc += A[i, p] * {bb}\n"
                f"            C[i, j] = {epi}\n")
    return _hdr(params) + body


def g_matvec(r: random.Random) -> str:
    m, n = r.randint(8, 64), _odd_size(r, 16, 160)
    rg = _rng_decl(r)
    if r.random() < 0.5:
        params = [f"A: In({m}, {n}{rg})", f"x: In({n}{rg})", f"b: In({m}, lo=-1000, hi=1000)", f"y: Out({m})"]
        body = (f"    for i in range({m}):\n        s = b[i]\n        for j in range({n}):\n"
                f"            s += A[i, j] * x[j]\n        y[i] = {r.choice(['s', 's >> 4', 'max(s, 0)'])}\n")
    else:   # vector-matrix: y = x^T A
        params = [f"A: In({m}, {n}{rg})", f"x: In({m}{rg})", f"y: Out({n})"]
        body = (f"    for i in range({m}):\n        for j in range({n}):\n"
                f"            y[j] += x[i] * A[i, j]\n")
    return _hdr(params) + body


def g_scan(r: random.Random) -> str:
    style = r.choice(["prefix", "runmax", "iir", "rows"])
    if style == "rows":
        h, w = r.randint(8, 48), _odd_size(r, 16, 96)
        params = [f"A: In({h}, {w}{_rng_decl(r)})", f"P: Out({h}, {w})"]
        body = (f"    for i in range({h}):\n        s = 0\n        for j in range({w}):\n"
                f"            s += A[i, j]\n            P[i, j] = s\n")
        return _hdr(params) + body
    n = _odd_size(r, 300, 3000)
    params = [f"x: In({n}{_rng_decl(r, style != 'iir')})", f"y: Out({n})"]
    if style == "prefix":
        body = f"    s = 0\n    for i in range({n}):\n        s += x[i]\n        y[i] = s\n"
    elif style == "runmax":
        body = (f"    m = -2147483648\n    for i in range({n}):\n        m = max(m, x[i])\n"
                f"        y[i] = m - x[i]\n")
    else:
        a, sh = r.randint(1, 15), r.randint(2, 5)
        body = (f"    s = 0\n    for i in range({n}):\n        s = (s * {a} + (x[i] << {sh})) >> {sh}\n"
                f"        y[i] = s\n")
    return _hdr(params) + body


def g_permute(r: random.Random) -> str:
    style = r.choice(["reverse", "stride", "transpose", "pool", "interleave"])
    rg = _rng_decl(r)
    if style == "reverse":
        n = _odd_size(r, 200, 3000)
        return _hdr([f"x: In({n}{rg})", f"y: Out({n})"]) + \
            f"    for i in range({n}):\n        y[i] = x[{n - 1} - i] - x[i]\n"
    if style == "stride":
        n = _odd_size(r, 100, 1500)
        s = r.choice([2, 3, 4])
        return _hdr([f"x: In({s * n}{rg})", f"y: Out({n})"]) + \
            f"    for i in range({n}):\n        y[i] = " + " + ".join(f"x[{s} * i + {k}]" for k in range(s)) + "\n"
    if style == "transpose":
        h, w = r.randint(8, 64), _odd_size(r, 8, 64)
        return _hdr([f"A: In({h}, {w}{rg})", f"T: Out({w}, {h})"]) + \
            f"    for i in range({h}):\n        for j in range({w}):\n            T[j, i] = A[i, j]\n"
    if style == "pool":
        h, w = r.randint(4, 32), _odd_size(r, 4, 48)
        return _hdr([f"A: In({2 * h}, {2 * w}{rg})", f"P: Out({h}, {w})"]) + (
            f"    for i in range({h}):\n        for j in range({w}):\n"
            f"            P[i, j] = max(max(A[2 * i, 2 * j], A[2 * i, 2 * j + 1]), "
            f"max(A[2 * i + 1, 2 * j], A[2 * i + 1, 2 * j + 1]))\n")
    n = _odd_size(r, 100, 1500)
    return _hdr([f"a: In({n}{rg})", f"b: In({n}{rg})", f"y: Out({2 * n})"]) + \
        f"    for i in range({n}):\n        y[2 * i] = a[i] + b[i]\n        y[2 * i + 1] = a[i] - b[i]\n"


def g_indirect(r: random.Random) -> str:
    style = r.choice(["lut", "gather", "hist", "hist2"])
    n = _odd_size(r, 200, 2500)
    if style == "lut":
        t = r.choice([16, 64, 256, 1000])
        return _hdr([f"idx: In({n}, lo=0, hi={t - 1})", f"T: In({t}{_rng_decl(r)})", f"y: Out({n})"]) + \
            f"    for i in range({n}):\n        y[i] = T[idx[i]]\n"
    if style == "gather":
        m = r.randint(50, 1500)
        return _hdr([f"x: In({m}{_rng_decl(r)})", f"idx: In({n}, lo=0, hi={m - 2})", f"w: In({n}, lo=-100, hi=100)",
                     f"y: Out({n})"]) + \
            f"    for i in range({n}):\n        y[i] = w[i] * x[idx[i]] + x[idx[i] + 1]\n"
    bins = r.choice([8, 16, 64, 256])
    if style == "hist":
        return _hdr([f"v: In({n}, lo=0, hi={bins - 1})", f"h: Out({bins})"]) + \
            f"    for i in range({n}):\n        h[v[i]] += 1\n"
    return _hdr([f"v: In({n}, lo=0, hi=255)", f"w: In({n}, lo=-50, hi=50)", f"h: Out({bins})"]) + \
        f"    for i in range({n}):\n        h[v[i] & {bins - 1}] += w[i]\n"


def g_branchy(r: random.Random) -> str:
    style = r.choice(["piecewise", "condacc", "clip2d", "nested"])
    n = _odd_size(r, 200, 2500)
    rg = _rng_decl(r, False)
    leaves = ["x[i]", "z[i]", "t"]
    if style == "piecewise":
        return _hdr([f"x: In({n}{rg})", f"z: In({n}{rg})", f"y: Out({n})", "t: Int(lo=-500, hi=500)"]) + (
            f"    for i in range({n}):\n        if x[i] > t:\n            y[i] = {rexpr(r, leaves, 2)}\n"
            f"        else:\n            y[i] = {rexpr(r, leaves, 2)}\n")
    if style == "condacc":
        return _hdr([f"x: In({n}{rg})", f"z: In({n}{rg})", "out: Out(2)", "t: Int(lo=-500, hi=500)"]) + (
            f"    cnt = 0\n    s = 0\n    for i in range({n}):\n        if x[i] >= t and z[i] != x[i]:\n"
            f"            cnt += 1\n            s += {rexpr(r, leaves, 1)}\n    out[0] = cnt\n    out[1] = s\n")
    if style == "clip2d":
        h, w = r.randint(8, 40), _odd_size(r, 8, 64)
        return _hdr([f"A: In({h}, {w}{rg})", f"B: Out({h}, {w})", "lo: Int(lo=-300, hi=0)", "hi: Int(lo=1, hi=300)"]) + (
            f"    for i in range({h}):\n        for j in range({w}):\n            v = A[i, j]\n"
            f"            if v < lo:\n                v = lo - ((lo - v) >> 2)\n            elif v > hi:\n"
            f"                v = hi + ((v - hi) >> 2)\n            B[i, j] = v\n")
    return _hdr([f"x: In({n}{rg})", f"z: In({n}{rg})", f"y: Out({n})"]) + (
        f"    for i in range({n}):\n        y[i] = z[i]\n        if x[i] > 0:\n            if z[i] > x[i]:\n"
        f"                y[i] = z[i] - x[i]\n        elif x[i] < -{r.randint(1, 100)}:\n"
        f"            y[i] = {rexpr(r, ['x[i]', 'z[i]'], 2)}\n")


def g_pipeline(r: random.Random) -> str:
    style = r.choice(["rownorm", "sepblur", "center"])
    if style == "rownorm":
        h, w = r.randint(8, 48), _odd_size(r, 8, 96)
        return _hdr([f"A: In({h}, {w}{_rng_decl(r, False)})", f"B: Out({h}, {w})"]) + (
            f"    m = zeros({h})\n    for i in range({h}):\n        mx = -2147483648\n"
            f"        for j in range({w}):\n            mx = max(mx, A[i, j])\n        m[i] = mx\n"
            f"    for i in range({h}):\n        for j in range({w}):\n            B[i, j] = (A[i, j] - m[i]) >> 1\n")
    if style == "sepblur":
        h, w = r.randint(8, 40), _odd_size(r, 8, 64)
        return _hdr([f"img: In({h + 2}, {w + 2}, lo=0, hi=255)", f"out: Out({h}, {w})"]) + (
            f"    t = zeros({h + 2}, {w})\n    for i in range({h + 2}):\n        for j in range({w}):\n"
            f"            t[i, j] = img[i, j] + 2 * img[i, j + 1] + img[i, j + 2]\n"
            f"    for i in range({h}):\n        for j in range({w}):\n"
            f"            out[i, j] = (t[i, j] + 2 * t[i + 1, j] + t[i + 2, j] + 8) >> 4\n")
    n = _odd_size(r, 256, 3000)
    sh = max(1, n.bit_length() - 1)
    return _hdr([f"x: In({n}, lo=-10000, hi=10000)", f"y: Out({n})", "stats: Out(2)"]) + (
        f"    s = 0\n    for i in range({n}):\n        s += x[i]\n    mean = s >> {sh}\n    q = 0\n"
        f"    for i in range({n}):\n        d = x[i] - mean\n        y[i] = d\n        q += d * d\n"
        f"    stats[0] = mean\n    stats[1] = q >> 8\n")


def g_triangular(r: random.Random) -> str:
    style = r.choice(["trmv", "window", "upper"])
    if style == "trmv":
        n = r.randint(16, 100)
        rg = _rng_decl(r)
        return _hdr([f"L: In({n}, {n}{rg})", f"x: In({n}{rg})", f"y: Out({n})"]) + (
            f"    for i in range({n}):\n        s = 0\n        for j in range(i + 1):\n"
            f"            s += L[i, j] * x[j]\n        y[i] = s\n")
    if style == "window":
        n, wn = _odd_size(r, 100, 1200), r.randint(3, 12)
        return _hdr([f"x: In({n}{_rng_decl(r)})", f"y: Out({n})"]) + (
            f"    for i in range({n}):\n        s = 0\n        for j in range(max(0, i - {wn - 1}), i + 1):\n"
            f"            s += x[j]\n        y[i] = s\n")
    n = r.randint(16, 90)
    return _hdr([f"A: In({n}, {n}{_rng_decl(r)})", f"U: Out({n}, {n})"]) + (
        f"    for i in range({n}):\n        for j in range(i, {n}):\n            U[i, j] = A[i, j] + A[j, i]\n")


GENERATORS = {name: globals()[f"g_{name}"] for name in FAMILIES}


def generate(seed: str, per_family: int, extra: int = 0, check=None) -> list[tuple[str, str]]:
    """[(name, source)] : `per_family` programs from every family plus `extra` from random families.
    `check(source)` may raise to reject a program (it is then redrawn)."""
    r = random.Random(seed)
    fams = [f for f in FAMILIES for _ in range(per_family)] + [r.choice(FAMILIES) for _ in range(extra)]
    out, count = [], {}
    for f in fams:
        for _attempt in range(50):
            src = GENERATORS[f](r)
            try:
                if check:
                    check(src)
                break
            except Exception:  # noqa: BLE001
                continue
        else:
            raise RuntimeError(f"family {f} keeps producing invalid programs")
        count[f] = count.get(f, 0) + 1
        out.append((f"{f}_{count[f]}", src))
    return out
