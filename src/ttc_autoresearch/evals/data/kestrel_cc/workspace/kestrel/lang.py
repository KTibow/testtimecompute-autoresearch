"""KL, the Kestrel loop language: parser, checker and reference interpreter (the normative semantics; see LANGUAGE.md).

A KL program is a restricted subset of Python syntax: one function `kernel` whose parameters are annotated with
In(...), Out(...) or Int(...). `parse(text)` checks the program and returns a `Program` (a small typed AST);
`interpret(prog, inputs)` runs it and returns the final contents of the Out arrays.

AST summary (all nodes are frozen dataclasses):
  expressions: Const(value)  Var(name, kind)  Load(array, idx)  Bin(op, a, b)  Un(op, a)  Sel(cond, a, b)
      Var.kind is "var" (scalar variable), "loop" (loop variable) or "param" (Int parameter).
      Bin.op: + - * & | ^ << >> < <= > >= == != and or min max      Un.op: - ~ not abs
  statements: Assign(name, expr)  Store(array, idx, expr)  For(var, lo, hi, step, body)  If(cond, then, orelse)
      `x op= e` is desugared to Assign(x, Bin(op, Var(x), e)); `A[i] op= e` to Store(A, i, Bin(op, Load(A, i), e)).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1
MAX_PARAMS = 16
MAX_DIM = 4096
MAX_ARRAY_WORDS = 16384      # all arrays (In, Out and local) together
MAX_DEPTH = 16               # expression nesting
MAX_LOOP_DEPTH = 4
MAX_STATEMENTS = 400


class KLError(Exception):
    pass


def wrap(x: int) -> int:
    return ((x + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


# ---------------------------------------------------------------------------------------------------------------
# AST
@dataclass(frozen=True)
class Const:
    value: int


@dataclass(frozen=True)
class Var:
    name: str
    kind: str          # "var" | "loop" | "param"


@dataclass(frozen=True)
class Load:
    array: str
    idx: tuple


@dataclass(frozen=True)
class Bin:
    op: str
    a: object
    b: object


@dataclass(frozen=True)
class Un:
    op: str
    a: object


@dataclass(frozen=True)
class Sel:
    cond: object
    a: object
    b: object


@dataclass(frozen=True)
class Assign:
    name: str
    expr: object


@dataclass(frozen=True)
class Store:
    array: str
    idx: tuple
    expr: object


@dataclass(frozen=True)
class For:
    var: str
    lo: object
    hi: object
    step: int
    body: tuple


@dataclass(frozen=True)
class If:
    cond: object
    then: tuple
    orelse: tuple


@dataclass(frozen=True)
class Param:
    name: str
    kind: str              # "in" | "out" | "int"
    dims: tuple = ()       # arrays only
    lo: int = I32_MIN      # value range (In arrays and Int parameters)
    hi: int = I32_MAX

    @property
    def size(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n


@dataclass
class Program:
    params: list[Param]
    locals: dict[str, tuple]           # local array name -> dims
    body: tuple
    scalars: list[str] = field(default_factory=list)   # scalar variable names (all start at 0)
    source: str = ""

    def array_dims(self, name: str) -> tuple:
        if name in self.locals:
            return self.locals[name]
        for p in self.params:
            if p.name == name and p.kind != "int":
                return p.dims
        raise KeyError(name)

    def arrays(self) -> dict[str, tuple]:
        out = {p.name: p.dims for p in self.params if p.kind != "int"}
        out.update(self.locals)
        return out


CMP_OPS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}
BIN_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^",
           ast.LShift: "<<", ast.RShift: ">>"}
BUILTINS = ("In", "Out", "Int", "range", "zeros", "min", "max", "abs", "kernel")


# ---------------------------------------------------------------------------------------------------------------
# parser / checker
class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.params: list[Param] = []
        self.kinds: dict[str, str] = {}      # name -> "in" | "out" | "int" | "local" | "var" | "loop"
        self.locals: dict[str, tuple] = {}
        self.scalars: list[str] = []
        self.loop_stack: list[str] = []
        self.nstmts = 0

    def err(self, node, msg: str):
        line = getattr(node, "lineno", "?")
        raise KLError(f"line {line}: {msg}")

    # -- helpers
    def int_literal(self, node) -> int:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self.int_literal(node.operand)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        self.err(node, "expected an integer literal")

    def parse(self) -> Program:
        try:
            tree = ast.parse(self.text)
        except SyntaxError as e:
            raise KLError(f"syntax error: {e}") from None
        funcs = [n for n in tree.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                                               and isinstance(n.value.value, str))]
        if len(funcs) != 1 or not isinstance(funcs[0], ast.FunctionDef) or funcs[0].name != "kernel":
            raise KLError("a program is exactly one `def kernel(...):` (plus an optional docstring)")
        fn = funcs[0]
        a = fn.args
        if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults or fn.decorator_list or fn.returns:
            self.err(fn, "kernel parameters must be plain annotated names")
        if not 1 <= len(a.args) <= MAX_PARAMS:
            self.err(fn, f"kernel takes 1..{MAX_PARAMS} parameters")
        for arg in a.args:
            self.param(arg)
        body = self.block(fn.body, top=True)
        total = sum(p.size for p in self.params if p.kind != "int")
        for dims in self.locals.values():
            n = 1
            for d in dims:
                n *= d
            total += n
        if total > MAX_ARRAY_WORDS:
            raise KLError(f"arrays total {total} words (limit {MAX_ARRAY_WORDS})")
        return Program(self.params, dict(self.locals), body, list(self.scalars), self.text)

    def declare(self, node, name: str, kind: str):
        if name in BUILTINS or name.startswith("_"):
            self.err(node, f"reserved name {name!r}")
        if name in self.kinds and self.kinds[name] != kind:
            self.err(node, f"{name!r} is already a {self.kinds[name]}")
        self.kinds[name] = kind

    def param(self, arg: ast.arg):
        name, ann = arg.arg, arg.annotation
        if not (isinstance(ann, ast.Call) and isinstance(ann.func, ast.Name) and ann.func.id in ("In", "Out", "Int")):
            self.err(arg, f"parameter {name!r} needs an In(...), Out(...) or Int(...) annotation")
        kind = ann.func.id.lower()
        if name in self.kinds:
            self.err(arg, f"duplicate parameter {name!r}")
        self.declare(arg, name, kind)
        kw = {k.arg: self.int_literal(k.value) for k in ann.keywords}
        if set(kw) - {"lo", "hi"} or (kind == "out" and kw):
            self.err(arg, "only In(...) and Int(...) take lo=/hi= keywords")
        lo, hi = kw.get("lo", I32_MIN), kw.get("hi", I32_MAX)
        if not I32_MIN <= lo <= hi <= I32_MAX:
            self.err(arg, "need -2**31 <= lo <= hi <= 2**31-1")
        dims = tuple(self.int_literal(d) for d in ann.args)
        if kind == "int":
            if dims:
                self.err(arg, "Int() takes no dimensions")
        elif not 1 <= len(dims) <= 2 or not all(1 <= d <= MAX_DIM for d in dims):
            self.err(arg, f"arrays have 1 or 2 dimensions, each 1..{MAX_DIM}")
        self.params.append(Param(name, kind, dims, lo, hi))

    def block(self, stmts, top=False) -> tuple:
        out = []
        for s in stmts:
            r = self.stmt(s, top)
            if r is not None:
                out.append(r)
        return tuple(out)

    def stmt(self, s, top):
        self.nstmts += 1
        if self.nstmts > MAX_STATEMENTS:
            self.err(s, f"more than {MAX_STATEMENTS} statements")
        if isinstance(s, ast.Pass):
            return None
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
            return None   # docstring / string comment
        if isinstance(s, ast.Assign):
            if len(s.targets) != 1:
                self.err(s, "chained assignment is not supported")
            t = s.targets[0]
            v = s.value
            if (isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "zeros"):
                if not top or not isinstance(t, ast.Name):
                    self.err(s, "local arrays (`t = zeros(...)`) are declared at the top level of kernel")
                if t.id in self.kinds:
                    self.err(s, f"{t.id!r} is already declared")
                dims = tuple(self.int_literal(d) for d in v.args)
                if v.keywords or not 1 <= len(dims) <= 2 or not all(1 <= d <= MAX_DIM for d in dims):
                    self.err(s, f"zeros() takes 1 or 2 dimensions, each 1..{MAX_DIM}")
                self.declare(s, t.id, "local")
                self.locals[t.id] = dims
                return None
            return self.assign(s, t, self.expr(v))
        if isinstance(s, ast.AugAssign):
            if type(s.op) not in BIN_OPS:
                self.err(s, "unsupported augmented assignment")
            op = BIN_OPS[type(s.op)]
            t = s.target
            cur = self.expr(t) if isinstance(t, (ast.Name, ast.Subscript)) else self.err(s, "bad target")
            return self.assign(s, t, Bin(op, cur, self.expr(s.value)))
        if isinstance(s, ast.For):
            return self.for_(s)
        if isinstance(s, ast.If):
            cond = self.expr(s.test)
            return If(cond, self.block(s.body), self.block(s.orelse))
        self.err(s, f"unsupported statement {type(s).__name__}")

    def assign(self, s, t, value):
        if isinstance(t, ast.Name):
            k = self.kinds.get(t.id)
            if k is None:
                self.declare(s, t.id, "var")
                self.scalars.append(t.id)
            elif k != "var":
                self.err(s, f"cannot assign to {k} {t.id!r}")
            return Assign(t.id, value)
        if isinstance(t, ast.Subscript):
            arr, idx = self.subscript(t)
            if self.kinds[arr] == "in":
                self.err(s, f"cannot store to In array {arr!r}")
            return Store(arr, idx, value)
        self.err(s, "assignment target must be a name or an array element")

    def for_(self, s: ast.For):
        if s.orelse or not isinstance(s.target, ast.Name):
            self.err(s, "for loops are `for v in range(...):` without else")
        it = s.iter
        if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
                and not it.keywords and 1 <= len(it.args) <= 3):
            self.err(s, "for loops iterate over range(stop), range(start, stop) or range(start, stop, step)")
        v = s.target.id
        if v in self.loop_stack:
            self.err(s, f"loop variable {v!r} is already in use by an enclosing loop")
        if len(self.loop_stack) >= MAX_LOOP_DEPTH:
            self.err(s, f"loops nest at most {MAX_LOOP_DEPTH} deep")
        args = it.args
        lo = self.bound(args[0]) if len(args) >= 2 else Const(0)
        hi = self.bound(args[1] if len(args) >= 2 else args[0])
        step = self.int_literal(args[2]) if len(args) == 3 else 1
        if step < 1:
            self.err(s, "range step must be a positive integer literal")
        self.declare(s, v, "loop")
        self.loop_stack.append(v)
        body = self.block(s.body)
        self.loop_stack.pop()
        return For(v, lo, hi, step, body)

    def bound(self, node):
        """Loop bounds: integer literals, enclosing loop variables, + - , * by a literal, min(), max()."""
        e = self.expr(node)

        def ok(x) -> bool:
            if isinstance(x, Const):
                return True
            if isinstance(x, Var):
                return x.kind == "loop"
            if isinstance(x, Bin):
                if x.op in ("+", "-", "min", "max"):
                    return ok(x.a) and ok(x.b)
                if x.op == "*":
                    return ok(x.a) and ok(x.b) and (_is_const(x.a) or _is_const(x.b))
            if isinstance(x, Un) and x.op == "-":
                return ok(x.a)
            return False

        if not ok(e):
            self.err(node, "range bounds must be affine in enclosing loop variables (literals, loop variables, "
                           "+, -, * by a literal, min, max)")
        return e

    def subscript(self, t: ast.Subscript):
        if not isinstance(t.value, ast.Name) or self.kinds.get(t.value.id) not in ("in", "out", "local"):
            self.err(t, "subscripted name must be an array")
        arr = t.value.id
        sl = t.slice
        elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
        dims = self.locals[arr] if arr in self.locals else next(p.dims for p in self.params if p.name == arr)
        if len(elts) != len(dims):
            self.err(t, f"{arr!r} has {len(dims)} dimension(s)")
        return arr, tuple(self.expr(e) for e in elts)

    def expr(self, n, depth=0):
        if depth > MAX_DEPTH:
            self.err(n, f"expression nested deeper than {MAX_DEPTH}")
        d = depth + 1
        if isinstance(n, ast.Constant):
            if type(n.value) is not int or not 0 <= n.value <= 0xFFFFFFFF:
                self.err(n, "constants are integer literals 0 .. 2**32-1")
            return Const(wrap(n.value))
        if isinstance(n, ast.Name):
            k = self.kinds.get(n.id)
            if k == "loop":
                if n.id not in self.loop_stack:
                    self.err(n, f"loop variable {n.id!r} used outside its loop")
                return Var(n.id, "loop")
            if k == "int":
                return Var(n.id, "param")
            if k == "var":
                return Var(n.id, "var")
            if k is None:
                self.err(n, f"unknown name {n.id!r} (scalar variables must be assigned somewhere before use)")
            self.err(n, f"array {n.id!r} used as a scalar")
        if isinstance(n, ast.Subscript):
            arr, idx = self.subscript(n)
            return Load(arr, idx)
        if isinstance(n, ast.BinOp):
            if type(n.op) not in BIN_OPS:
                self.err(n, f"unsupported operator {type(n.op).__name__} (no division)")
            return Bin(BIN_OPS[type(n.op)], self.expr(n.left, d), self.expr(n.right, d))
        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.USub):
                return Un("-", self.expr(n.operand, d))
            if isinstance(n.op, ast.UAdd):
                return self.expr(n.operand, d)
            if isinstance(n.op, ast.Invert):
                return Un("~", self.expr(n.operand, d))
            if isinstance(n.op, ast.Not):
                return Un("not", self.expr(n.operand, d))
        if isinstance(n, ast.BoolOp):
            op = "and" if isinstance(n.op, ast.And) else "or"
            vals = [self.expr(v, d) for v in n.values]
            out = vals[0]
            for v in vals[1:]:
                out = Bin(op, out, v)
            return out
        if isinstance(n, ast.Compare):
            if len(n.ops) != 1:
                self.err(n, "chained comparisons are not supported")
            return Bin(CMP_OPS[type(n.ops[0])], self.expr(n.left, d), self.expr(n.comparators[0], d))
        if isinstance(n, ast.IfExp):
            return Sel(self.expr(n.test, d), self.expr(n.body, d), self.expr(n.orelse, d))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("min", "max", "abs") \
                and not n.keywords:
            args = [self.expr(a, d) for a in n.args]
            if n.func.id == "abs":
                if len(args) != 1:
                    self.err(n, "abs takes one argument")
                return Un("abs", args[0])
            if len(args) < 2:
                self.err(n, f"{n.func.id} takes at least two arguments")
            out = args[0]
            for x in args[1:]:
                out = Bin(n.func.id, out, x)
            return out
        self.err(n, f"unsupported expression {type(n).__name__}")


def _is_const(x) -> bool:
    if isinstance(x, Const):
        return True
    if isinstance(x, Un) and x.op == "-":
        return _is_const(x.a)
    if isinstance(x, Bin) and x.op in ("+", "-", "*"):
        return _is_const(x.a) and _is_const(x.b)
    return False


def parse(text: str) -> Program:
    """Parse and check a KL program. Raises KLError with a line number for anything outside the language."""
    return _Parser(text).parse()


# ---------------------------------------------------------------------------------------------------------------
# reference interpreter (KL -> Python source with explicit int32 wrapping and bounds checks)
def _py_expr(e, prog: Program) -> str:
    if isinstance(e, Const):
        return f"({e.value})"
    if isinstance(e, Var):
        return {"var": "v_", "loop": "l_", "param": "p_"}[e.kind] + e.name
    if isinstance(e, Load):
        return f"a_{e.array}[{_py_index(e.array, e.idx, prog)}]"
    if isinstance(e, Un):
        a = _py_expr(e.a, prog)
        return {"-": f"_w(-{a})", "~": f"(~{a})", "not": f"(1 if {a} == 0 else 0)", "abs": f"_w(abs({a}))"}[e.op]
    if isinstance(e, Sel):
        return f"({_py_expr(e.a, prog)} if {_py_expr(e.cond, prog)} != 0 else {_py_expr(e.b, prog)})"
    a, b = _py_expr(e.a, prog), _py_expr(e.b, prog)
    op = e.op
    if op in ("+", "-", "*"):
        return f"_w({a} {op} {b})"
    if op in ("&", "|", "^"):
        return f"({a} {op} {b})"
    if op == "<<":
        return f"_w({a} << ({b} & 31))"
    if op == ">>":
        return f"({a} >> ({b} & 31))"
    if op in ("<", "<=", ">", ">=", "==", "!="):
        return f"(1 if {a} {op} {b} else 0)"
    if op == "and":
        return f"(1 if {a} != 0 and {b} != 0 else 0)"
    if op == "or":
        return f"(1 if {a} != 0 or {b} != 0 else 0)"
    if op in ("min", "max"):
        return f"{op}({a}, {b})"
    raise AssertionError(op)


def _py_index(arr: str, idx: tuple, prog: Program) -> str:
    dims = prog.array_dims(arr)
    parts = [_py_expr(i, prog) for i in idx]
    if len(dims) == 1:
        return f"_ix1({parts[0]}, {dims[0]}, {arr!r})"
    return f"_ix2({parts[0]}, {parts[1]}, {dims[0]}, {dims[1]}, {arr!r})"


def _py_stmts(stmts, prog: Program, ind: str, out: list[str]) -> None:
    if not stmts:
        out.append(ind + "pass")
    for s in stmts:
        if isinstance(s, Assign):
            out.append(f"{ind}v_{s.name} = {_py_expr(s.expr, prog)}")
        elif isinstance(s, Store):
            out.append(f"{ind}a_{s.array}[{_py_index(s.array, s.idx, prog)}] = {_py_expr(s.expr, prog)}")
        elif isinstance(s, For):
            out.append(f"{ind}for l_{s.var} in range({_py_expr(s.lo, prog)}, {_py_expr(s.hi, prog)}, {s.step}):")
            _py_stmts(s.body, prog, ind + "    ", out)
        elif isinstance(s, If):
            out.append(f"{ind}if {_py_expr(s.cond, prog)} != 0:")
            _py_stmts(s.then, prog, ind + "    ", out)
            if s.orelse:
                out.append(f"{ind}else:")
                _py_stmts(s.orelse, prog, ind + "    ", out)


def to_python(prog: Program) -> str:
    """Python source of a function run(arrays: dict, scalars: dict) implementing the program."""
    lines = ["def run(_arrays, _scalars):"]
    for p in prog.params:
        if p.kind == "int":
            lines.append(f"    p_{p.name} = _scalars[{p.name!r}]")
        else:
            lines.append(f"    a_{p.name} = _arrays[{p.name!r}]")
    for name, dims in prog.locals.items():
        n = 1
        for d in dims:
            n *= d
        lines.append(f"    a_{name} = [0] * {n}")
    for v in prog.scalars:
        lines.append(f"    v_{v} = 0")
    _py_stmts(prog.body, prog, "    ", lines)
    return "\n".join(lines) + "\n"


def _w(x: int) -> int:
    return ((x + 0x80000000) & 0xFFFFFFFF) - 0x80000000


def _ix1(i, d0, arr):
    if not 0 <= i < d0:
        raise KLError(f"index {i} out of bounds for {arr}[{d0}]")
    return i


def _ix2(i, j, d0, d1, arr):
    if not (0 <= i < d0 and 0 <= j < d1):
        raise KLError(f"index ({i}, {j}) out of bounds for {arr}[{d0}, {d1}]")
    return i * d1 + j


def interpret(prog: Program, inputs: dict[str, object]) -> dict[str, list[int]]:
    """Run a program. inputs: {In array name: flat list of ints (row-major), Int param name: int}.
    Returns {Out array name: flat list of final values}. Out arrays (and local arrays) start as zeros."""
    arrays: dict[str, list[int]] = {}
    scalars: dict[str, int] = {}
    for p in prog.params:
        if p.kind == "int":
            v = int(inputs[p.name])
            if not p.lo <= v <= p.hi:
                raise KLError(f"parameter {p.name}={v} outside its declared range")
            scalars[p.name] = v
        elif p.kind == "in":
            vals = [int(x) for x in inputs[p.name]]
            if len(vals) != p.size or any(not p.lo <= x <= p.hi for x in vals):
                raise KLError(f"input {p.name}: wrong length or values outside the declared range")
            arrays[p.name] = vals
        else:
            arrays[p.name] = [0] * p.size
    env = {"_w": _w, "_ix1": _ix1, "_ix2": _ix2, "KLError": KLError}
    exec(compile(to_python(prog), "<kl>", "exec"), env)  # noqa: S102 (our own generated code)
    env["run"](arrays, scalars)
    return {p.name: arrays[p.name] for p in prog.params if p.kind == "out"}
