"""Program analyses for the reference compiler: affine forms, intervals, variable classification (private /
reduction / carried), liveness after a loop, vectorisation legality and the choice of which loops to vectorise."""

from __future__ import annotations

from kestrel.lang import Assign, Bin, Const, For, If, Load, Program, Sel, Store, Un, Var

RED_OPS = ("+", "^", "|", "&", "min", "max")
GUARD = 128          # words of guard space around every array in the scratchpad


# ---- expression utilities ----------------------------------------------------------------------------------------
def sub_exprs(e):
    yield e
    if isinstance(e, Load):
        for i in e.idx:
            yield from sub_exprs(i)
    elif isinstance(e, Bin):
        yield from sub_exprs(e.a)
        yield from sub_exprs(e.b)
    elif isinstance(e, Un):
        yield from sub_exprs(e.a)
    elif isinstance(e, Sel):
        yield from sub_exprs(e.cond)
        yield from sub_exprs(e.a)
        yield from sub_exprs(e.b)


def vars_of(e, kind: str) -> set:
    return {x.name for x in sub_exprs(e) if isinstance(x, Var) and x.kind == kind}


def loads_of(e) -> list:
    return [x for x in sub_exprs(e) if isinstance(x, Load)]


def cond_loads(e, cond: bool = False) -> list:
    """Loads that the language evaluates only conditionally (inside a Sel arm or the right side of and/or)."""
    out = []
    if isinstance(e, Load):
        if cond:
            out.append(e)
        for i in e.idx:
            out += cond_loads(i, cond)
    elif isinstance(e, Bin):
        out += cond_loads(e.a, cond)
        out += cond_loads(e.b, cond or e.op in ("and", "or"))
    elif isinstance(e, Un):
        out += cond_loads(e.a, cond)
    elif isinstance(e, Sel):
        out += cond_loads(e.cond, cond)
        out += cond_loads(e.a, True)
        out += cond_loads(e.b, True)
    return out


def stmt_exprs(s):
    if isinstance(s, Assign):
        return [s.expr]
    if isinstance(s, Store):
        return list(s.idx) + [s.expr]
    if isinstance(s, For):
        return [s.lo, s.hi]
    if isinstance(s, If):
        return [s.cond]
    return []


def walk(stmts):
    for s in stmts:
        yield s
        if isinstance(s, For):
            yield from walk(s.body)
        elif isinstance(s, If):
            yield from walk(s.then)
            yield from walk(s.orelse)


def reads_var(s, x: str) -> bool:
    return any(x in vars_of(e, "var") for e in stmt_exprs(s))


def assigned_vars(stmts) -> set:
    return {s.name for s in walk(stmts) if isinstance(s, Assign)}


def written_arrays(stmts) -> set:
    return {s.array for s in walk(stmts) if isinstance(s, Store)}


def has_loop(stmts) -> bool:
    return any(isinstance(s, For) for s in walk(stmts))


# ---- affine forms and intervals ----------------------------------------------------------------------------------
def aff(e):
    """{loop var: coef, "": const} or None."""
    if isinstance(e, Const):
        return {"": e.value}
    if isinstance(e, Var):
        return {e.name: 1} if e.kind == "loop" else None
    if isinstance(e, Un) and e.op == "-":
        a = aff(e.a)
        return None if a is None else {k: -v for k, v in a.items()}
    if isinstance(e, Bin):
        if e.op in ("+", "-"):
            a, b = aff(e.a), aff(e.b)
            if a is None or b is None:
                return None
            out = dict(a)
            for k, v in b.items():
                out[k] = out.get(k, 0) + (v if e.op == "+" else -v)
            return {k: v for k, v in out.items() if v or k == ""}
        if e.op == "*":
            a, b = aff(e.a), aff(e.b)
            if a is None or b is None:
                return None
            if set(a) <= {""}:
                a, b = b, a
            if set(b) <= {""}:
                c = b.get("", 0)
                return {k: v * c for k, v in a.items() if v * c or k == ""}
            return None
        if e.op == "<<" and isinstance(e.b, Const) and 0 <= e.b.value < 16:
            a = aff(e.a)
            return None if a is None else {k: v << e.b.value for k, v in a.items()}
    return None


def flat_aff(prog: Program, arr: str, idx):
    dims = prog.array_dims(arr)
    a0 = aff(idx[0])
    if a0 is None:
        return None
    if len(dims) == 1:
        return a0
    a1 = aff(idx[1])
    if a1 is None:
        return None
    out = {k: v * dims[1] for k, v in a0.items()}
    for k, v in a1.items():
        out[k] = out.get(k, 0) + v
    out.setdefault("", 0)
    return {k: v for k, v in out.items() if v or k == ""}


def const_of(e):
    a = aff(e)
    if a is not None and set(a) <= {""}:
        return a.get("", 0)
    iv = ival(e, {})
    if iv is not None and iv[0] == iv[1]:
        return iv[0]
    return None


def ival(e, R: dict):
    """Inclusive integer interval of an affine/min/max expression over loop-variable ranges R, or None."""
    if isinstance(e, Const):
        return (e.value, e.value)
    if isinstance(e, Var):
        return R.get(e.name) if e.kind == "loop" else None
    if isinstance(e, Un) and e.op == "-":
        a = ival(e.a, R)
        return None if a is None else (-a[1], -a[0])
    if isinstance(e, Bin):
        a, b = ival(e.a, R), ival(e.b, R)
        if a is None or b is None:
            return None
        if e.op == "+":
            return (a[0] + b[0], a[1] + b[1])
        if e.op == "-":
            return (a[0] - b[1], a[1] - b[0])
        if e.op == "*":
            ps = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
            return (min(ps), max(ps))
        if e.op == "min":
            return (min(a[0], b[0]), min(a[1], b[1]))
        if e.op == "max":
            return (max(a[0], b[0]), max(a[1], b[1]))
        if e.op == "<<" and b[0] == b[1] and 0 <= b[0] < 16:
            return (a[0] << b[0], a[1] << b[0])
    return None


def aff_ival(a: dict, R: dict):
    lo = hi = a.get("", 0)
    for k, c in a.items():
        if k == "":
            continue
        if k not in R:
            return None
        r0, r1 = R[k]
        lo += min(c * r0, c * r1)
        hi += max(c * r0, c * r1)
    return (lo, hi)


def loop_range(s: For, R: dict):
    lo, hi = ival(s.lo, R), ival(s.hi, R)
    if lo is None or hi is None:
        return None
    return (lo[0], max(lo[0], hi[1] - 1))


def diff_ub(hi, lo, R: dict):
    """Upper bound of hi - lo for affine/min/max bound expressions (distributing over min/max keeps the
    correlation between hi and lo that plain interval arithmetic loses)."""
    if isinstance(lo, Bin) and lo.op == "max":
        a, b = diff_ub(hi, lo.a, R), diff_ub(hi, lo.b, R)
        return None if a is None or b is None else min(a, b)
    if isinstance(hi, Bin) and hi.op == "min":
        a, b = diff_ub(hi.a, lo, R), diff_ub(hi.b, lo, R)
        return None if a is None or b is None else min(a, b)
    if isinstance(lo, Bin) and lo.op == "min":
        a, b = diff_ub(hi, lo.a, R), diff_ub(hi, lo.b, R)
        return None if a is None or b is None else max(a, b)
    if isinstance(hi, Bin) and hi.op == "max":
        a, b = diff_ub(hi.a, lo, R), diff_ub(hi.b, lo, R)
        return None if a is None or b is None else max(a, b)
    ah, al = aff(hi), aff(lo)
    if ah is not None and al is not None:
        d = dict(ah)
        for k, v in al.items():
            d[k] = d.get(k, 0) - v
        iv = aff_ival({k: v for k, v in d.items() if v or k == ""}, R)
        return None if iv is None else iv[1]
    a, b = ival(hi, R), ival(lo, R)
    return None if a is None or b is None else a[1] - b[0]


def trip_const(s: For):
    lo, hi = const_of(s.lo), const_of(s.hi)
    if lo is None or hi is None:
        return None
    return max(0, (hi - lo + s.step - 1) // s.step)


def array_size(prog: Program, arr: str) -> int:
    n = 1
    for d in prog.array_dims(arr):
        n *= d
    return n


def access_hull(prog: Program, arr: str, idx, R: dict):
    a = flat_aff(prog, arr, idx)
    if a is None:
        return None
    return aff_ival(a, R)


def ranges_in(stmts, R: dict, out: dict) -> None:
    """Record, for every loop variable bound inside stmts, its (conservative) range given R."""
    for s in stmts:
        if isinstance(s, For):
            r = loop_range(s, R)
            if r is None:
                continue
            prev = out.get(s.var)
            out[s.var] = r if prev is None else (min(prev[0], r[0]), max(prev[1], r[1]))
            ranges_in(s.body, {**R, s.var: r}, out)
        elif isinstance(s, If):
            ranges_in(s.then, R, out)
            ranges_in(s.orelse, R, out)


# ---- variable classification ---------------------------------------------------------------------------------------
def first_use(stmts, x: str) -> str:
    """'read' if some path may read x before assigning it, 'kill' if every path assigns x first, else 'none'."""
    for s in stmts:
        r = _fu(s, x)
        if r != "none":
            return r
    return "none"


def _fu(s, x: str) -> str:
    if isinstance(s, Assign):
        if x in vars_of(s.expr, "var"):
            return "read"
        return "kill" if s.name == x else "none"
    if isinstance(s, Store):
        return "read" if reads_var(s, x) else "none"
    if isinstance(s, If):
        if x in vars_of(s.cond, "var"):
            return "read"
        a, b = first_use(s.then, x), first_use(s.orelse, x)
        if "read" in (a, b):
            return "read"
        return "kill" if a == b == "kill" else "none"
    if isinstance(s, For):
        if reads_var(s, x):
            return "read"
        b = first_use(s.body, x)
        if b == "read":
            return "read"
        tc = trip_const(s)
        return "kill" if b == "kill" and tc is not None and tc > 0 else "none"
    return "none"


def reduction_op(stmts, x: str):
    """The reduction operator if every mention of x in stmts is `x = x op e` (same op, e not mentioning x)."""
    op = None
    for s in walk(stmts):
        if isinstance(s, Assign) and s.name == x:
            e = s.expr
            if not isinstance(e, Bin):
                return None
            o = e.op
            if o == "-" and isinstance(e.a, Var) and e.a.name == x and x not in vars_of(e.b, "var"):
                o = "+"
            elif o in RED_OPS and isinstance(e.a, Var) and e.a.kind == "var" and e.a.name == x \
                    and x not in vars_of(e.b, "var"):
                pass
            elif o in RED_OPS and isinstance(e.b, Var) and e.b.kind == "var" and e.b.name == x \
                    and x not in vars_of(e.a, "var"):
                pass
            else:
                return None
            if op is not None and op != o:
                return None
            op = o
        else:
            for ex in stmt_exprs(s):
                if x in vars_of(ex, "var"):
                    return None
    return op


def reduction_term(s: Assign, x: str):
    """For a reduction statement x = x op e, return e (negated for x - e)."""
    e = s.expr
    if e.op == "-":
        return Un("-", e.b)
    if isinstance(e.a, Var) and e.a.name == x:
        return e.b
    return e.a


class Paths:
    """Parent links so we can ask whether a variable is live after a given loop."""

    def __init__(self, body):
        self.parent: dict[int, tuple] = {}     # id(stmt) -> (container tuple, index, parent For/If or None)
        self._index(body, None)

    def _index(self, stmts, par):
        for i, s in enumerate(stmts):
            self.parent[id(s)] = (stmts, i, par)
            if isinstance(s, For):
                self._index(s.body, s)
            elif isinstance(s, If):
                self._index(s.then, s)
                self._index(s.orelse, s)

    def live_after(self, s, x: str) -> bool:
        node = s
        while True:
            cont, i, par = self.parent[id(node)]
            r = first_use(cont[i + 1:], x)
            if r != "none":
                return r == "read"
            if par is None:
                return False
            if isinstance(par, For):      # the next iteration of the enclosing loop runs cont[:i+1] first...
                if first_use(cont[:i + 1], x) == "read":
                    return True
            node = par                    # ...or the enclosing structure ends: continue after it


def classify_loop_vars(loop: For, paths: Paths):
    """Scalar variables assigned in the loop -> ('private' | ('reduction', op) | 'carried')."""
    out = {}
    for x in sorted(assigned_vars(loop.body)):
        op = reduction_op(loop.body, x)
        if op is not None:
            out[x] = ("reduction", op)
        elif first_use(loop.body, x) == "kill" and not paths.live_after(loop, x):
            out[x] = "private"
        else:
            out[x] = "carried"
    return out


# ---- vectorisation legality ----------------------------------------------------------------------------------------
def _injective(a: dict, R: dict, keys) -> bool:
    terms = sorted(((abs(a[k]), R[k][1] - R[k][0]) for k in keys if a.get(k)), key=lambda t: t[0])
    acc = 0
    for c, span in terms:
        if c <= acc:
            return False
        acc += c * span
    return True


class VecInfo:
    def __init__(self, privates, reductions, eff, n_gather, tail_ok=False):
        self.privates = privates
        self.reductions = reductions
        self.eff = eff
        self.n_gather = n_gather
        self.tail_ok = tail_ok      # a lane-masked last vector stays inside the guarded scratchpad


def analyze_vec(prog: Program, L: For, R: dict, paths: Paths, spm_ok) -> VecInfo | None:
    """Can loop L run 8 iterations at a time in vector lanes? spm_ok(arr, (lo, hi)) says whether a speculative
    access with that element hull is safe (stays inside the array's guarded scratchpad region)."""
    if L.step != 1:
        return None
    rL = loop_range(L, R)
    if rL is None:
        return None
    v = L.var
    R2 = {**R, v: rL}
    inner: dict = {}
    ranges_in(L.body, R2, inner)
    RA = {**R2, **inner}
    cls = classify_loop_vars(L, paths)
    if any(c == "carried" for c in cls.values()):
        return None
    varying_vars = set(cls)
    written = written_arrays(L.body)

    def varying(e) -> bool:
        for x in sub_exprs(e):
            if isinstance(x, Var) and (x.name == v or (x.kind == "var" and x.name in varying_vars)):
                return True
        return False

    accesses: dict[str, list] = {}
    n_unit = n_gather = 0
    ok = True

    def visit_expr(e, masked: bool):
        nonlocal n_unit, n_gather, ok
        for ld in loads_of(e):
            a = flat_aff(prog, ld.array, ld.idx)
            accesses.setdefault(ld.array, []).append(a)
            if a is None:
                n_gather += 1
            elif a.get(v, 0) in (0, 1):
                n_unit += 1
            else:
                n_gather += 1
        spec = loads_of(e) if masked else cond_loads(e)
        for ld in spec:
            if not varying(Load(ld.array, ld.idx)) and not masked:
                pass
            hull = access_hull(prog, ld.array, ld.idx, RA)
            if hull is None or not spm_ok(ld.array, hull):
                ok = False

    def visit(stmts, masked: bool, depth_loops: int):
        nonlocal ok, n_unit, n_gather
        for s in stmts:
            if not ok:
                return
            if isinstance(s, For):
                if masked or v in vars_of(s.lo, "loop") | vars_of(s.hi, "loop") or varying(s.lo) or varying(s.hi):
                    ok = False
                    return
                visit(s.body, masked, depth_loops + 1)
            elif isinstance(s, If):
                m = masked or varying(s.cond)
                visit_expr(s.cond, masked)
                visit(s.then, m, depth_loops)
                visit(s.orelse, m, depth_loops)
            elif isinstance(s, Assign):
                visit_expr(s.expr, masked)
            elif isinstance(s, Store):
                for i in s.idx:
                    visit_expr(i, masked)
                visit_expr(s.expr, masked)
                a = flat_aff(prog, s.array, s.idx)
                if a is None:
                    ok = False
                    return
                accesses.setdefault(s.array, []).append(a)
                if a.get(v, 0) == 1:
                    n_unit += 1
                else:
                    n_gather += 1
                if masked:
                    hull = aff_ival(a, RA)
                    if hull is None or hull[0] < 0 or hull[1] >= array_size(prog, s.array):
                        ok = False

    visit(L.body, False, 0)
    if not ok:
        return None
    for arr in written:
        forms = accesses.get(arr, [])
        if any(f is None for f in forms) or not forms:
            return None
        f0 = forms[0]
        if any(f != f0 for f in forms) or not f0.get(v):
            return None
        keys = [k for k in f0 if k and k in RA and (k == v or k in inner)]
        if not _injective(f0, RA, keys):
            return None
    privates = [x for x, c in cls.items() if c == "private"]
    reductions = {x: c[1] for x, c in cls.items() if c != "private"}
    tot = n_unit + n_gather
    eff = 1.0 if tot == 0 else (n_unit + 0.3 * n_gather) / tot
    # masked tail: lanes up to 7 iterations past the end still address the guarded scratchpad
    REXT = {**RA, v: (rL[0], rL[1] + 7)}
    tail_ok = True
    for arr, forms in accesses.items():
        for f in forms:
            if f is None:
                continue
            h = aff_ival(f, REXT)
            if h is None or not spm_ok(arr, h):
                tail_ok = False
    return VecInfo(privates, reductions, eff, n_gather, tail_ok)


def work(stmts) -> int:
    """Rough dynamic operation count."""
    w = 0
    for s in stmts:
        if isinstance(s, For):
            tc = trip_const(s)
            w += (tc if tc is not None else 16) * (work(s.body) + 2)
        elif isinstance(s, If):
            w += 1 + max(work(s.then), work(s.orelse))
        else:
            w += sum(sum(1 for _ in sub_exprs(e)) for e in stmt_exprs(s)) + 1
    return w


def choose_vector_loops(prog: Program, stmts, R: dict, paths: Paths, spm_ok, out: dict) -> float:
    """Pick a set of non-nested loops to vectorise (dynamic programming over the loop tree). Fills out[id(loop)] =
    VecInfo and returns the benefit."""
    total = 0.0
    for s in stmts:
        if isinstance(s, For):
            r = loop_range(s, R)
            if r is None:
                continue
            R2 = {**R, s.var: r}
            sub: dict = {}
            tc = trip_const(s)
            trip = tc if tc is not None else (r[1] - r[0] + 1) // 2
            if tc is None:
                ub = diff_ub(s.hi, s.lo, R)
                if ub is not None:
                    trip = min(trip, max(0, ub))
            # benefits are in units of dynamic work over one execution of statement s
            sub_benefit = trip * choose_vector_loops(prog, s.body, R2, paths, spm_ok, sub)
            info = analyze_vec(prog, s, R, paths, spm_ok)
            own = 0.0
            if info is not None and trip >= 8:
                eff = info.eff
                if info.reductions and not has_loop(s.body):
                    eff *= trip / (trip + 12)
                own = eff * work([s])
            if own > 0 and own >= sub_benefit:
                out[id(s)] = info
                total += own
            else:
                out.update(sub)
                total += sub_benefit
        elif isinstance(s, If):
            total += choose_vector_loops(prog, s.then, R, paths, spm_ok, out)
            total += choose_vector_loops(prog, s.orelse, R, paths, spm_ok, out)
    return total
