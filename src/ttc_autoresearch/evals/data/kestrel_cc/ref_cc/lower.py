"""KL -> LIR lowering for the reference compiler.

Optimisations (each can be switched off through Config, which is how the score ladder is measured):
  vectorize  run chosen loops 8 iterations per vector (outer-loop vectorisation, if-conversion, reductions, gathers)
  unroll     unroll innermost loops (with accumulator splitting), several vectors per vector-loop iteration,
             full unrolling of short constant loops
  sched      list-schedule every basic block into VLIW bundles (otherwise one op per bundle)
  dma        stream inputs in phases that overlap compute, write outputs back per segment
  licm       hoist loop-invariant scalar loads/expressions; address streams are strength-reduced pointers
"""

from __future__ import annotations

from kestrel.lang import I32_MAX, I32_MIN, Bin, Const, For, If, Load, Program, Sel, Store, Un, Var, wrap

from . import analysis as A
from .lir import ZERO, Block, Gat, Mem, Op, VReg

RED_ID = {"+": 0, "^": 0, "|": 0, "&": -1, "max": I32_MIN, "min": I32_MAX}
COMM = {"+", "*", "&", "|", "^", "min", "max", "==", "!="}
SOPS = {"+": "add", "-": "sub", "*": "mul", "&": "and", "|": "or", "^": "xor", "<<": "shl", ">>": "sra",
        "min": "min", "max": "max", "<": "slt", "==": "seq", "!=": "sne"}
VOPS = {"+": "vadd", "-": "vsub", "*": "vmul", "&": "vand", "|": "vor", "^": "vxor", "<<": "vshl", ">>": "vsra",
        "min": "vmin", "max": "vmax", "<": "vslt", "==": "vseq"}
FULL_UNROLL_TRIPS = 16
FULL_UNROLL_WORK = 160


class Unsupported(Exception):
    pass


class Config:
    def __init__(self, vectorize=True, unroll=True, sched=True, dma=True, licm=True, max_u=8, max_f=4):
        self.vectorize, self.unroll, self.sched, self.dma, self.licm = vectorize, unroll, sched, dma, licm
        self.max_u, self.max_f = max_u, max_f
        self.ucap: dict[int, int] = {}       # per vector loop (id of For) cap on vectors per iteration
        self.fcap: dict[int, int] = {}       # per loop cap on unroll factor
        self.novec: set[int] = set()

    def copy(self, **kw):
        c = Config(self.vectorize, self.unroll, self.sched, self.dma, self.licm, self.max_u, self.max_f)
        c.ucap, c.fcap, c.novec = dict(self.ucap), dict(self.fcap), set(self.novec)
        for k, v in kw.items():
            setattr(c, k, v)
        return c


def _fold(op: str, a: int, b: int) -> int:
    if op == "+":
        return wrap(a + b)
    if op == "-":
        return wrap(a - b)
    if op == "*":
        return wrap(a * b)
    if op == "&":
        return a & b
    if op == "|":
        return a | b
    if op == "^":
        return a ^ b
    if op == "<<":
        return wrap(a << (b & 31))
    if op == ">>":
        return a >> (b & 31)
    if op == "min":
        return min(a, b)
    if op == "max":
        return max(a, b)
    return int({"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "==": a == b, "!=": a != b,
                "and": a != 0 and b != 0, "or": a != 0 or b != 0}[op])


def _log2(n: int):
    return n.bit_length() - 1 if n > 0 and n & (n - 1) == 0 else None


class Inst:
    """One copy of a loop body being lowered: loop-variable bindings (register + compile-time offset), the vector
    variable (if lanes are active), scalar-variable storage, CSE caches and the if-conversion mask."""
    __slots__ = ("vars", "vec", "env", "cache", "ucache", "mask", "privates", "lane", "lprivs", "root")

    def __init__(self, vars, vec, env, ucache=None, mask=None, privates=frozenset()):
        self.vars, self.vec, self.env = vars, vec, env
        self.cache: dict = {}
        self.ucache: dict = ucache if ucache is not None else {}
        self.mask = mask
        self.privates = privates
        self.lane = None
        self.lprivs = frozenset()      # private variables of the vector loop (they ignore the tail lane mask)
        self.root = False              # the program-level instance (straight-line top-level code)

    def derive(self, vars=None, vec="keep", env=None, ucache=None, mask="keep", privates=None) -> "Inst":
        i = Inst(dict(self.vars) if vars is None else vars, self.vec if vec == "keep" else vec,
                 dict(self.env) if env is None else env, ucache, self.mask if mask == "keep" else mask,
                 self.privates if privates is None else privates)
        i.lane = self.lane if mask == "keep" else None
        i.lprivs = self.lprivs
        return i


class LoopCtx:
    def __init__(self, var, reg, adv, pre: Block, body_stmts, vec_info=None):
        self.var, self.reg, self.adv, self.pre = var, reg, adv, pre
        self.pre_pos = len(pre.ops)
        self.is_vec = False
        self.vconst: dict = {}
        self.pointers: dict = {}
        self.incs: list = []
        self.hoisted: dict = {}
        self.iota: dict = {}
        self.assigned = A.assigned_vars(body_stmts)
        self.written = A.written_arrays(body_stmts)
        self.nhoist = 0


def tmp(cls: str) -> VReg:
    return VReg(cls, tag="tmp")


class Lowerer:
    def __init__(self, prog: Program, cfg: Config):
        self.prog, self.cfg = prog, cfg
        self.blocks: list[Block] = [Block()]
        self.cur = self.blocks[0]
        self.loops: list[tuple[int, int]] = []
        self.loop_stack: list[LoopCtx] = []
        self.nlabel = 0
        self.param_reg = {p.name: VReg("s", fixed=f"s{k}") for k, p in enumerate(prog.params, 1)}
        self.paths = A.Paths(prog.body)
        self.bools: set = set()          # VRegs known to hold 0/1
        self.in_branch = 0
        self.ins: LoopCtx | None = None
        self.level: dict = {}
        self.local_ptrs: dict = {}
        self.invariant: set = set()      # scalar registers known to be invariant in the current vector loop
        self.partials: set = set()       # accumulators currently split by an enclosing unroll
        self.block_owner: dict = {}      # id(Block) -> id(For) of the vector loop that emitted it
        self.vec_u: dict = {}            # id(For) -> vectors per iteration used
        self.cur_vloop = None            # VReg of a loop variable -> number of enclosing loops where it is defined
        self.cached: set = set()
        self.global_ranges: dict = {}
        A.ranges_in(prog.body, {}, self.global_ranges)
        self.layout()
        self.vecplan: dict = {}
        if cfg.vectorize:
            A.choose_vector_loops(prog, prog.body, {}, self.paths, self.spm_ok, self.vecplan)
            for k in list(self.vecplan):
                if k in cfg.novec:
                    del self.vecplan[k]

    # ---- scratchpad layout ------------------------------------------------------------------------------------
    def layout(self) -> None:
        self.spm: dict[str, int] = {}
        self.size: dict[str, int] = {}
        cur = A.GUARD
        for k, (name, dims) in enumerate(self.prog.arrays().items()):
            n = 1
            for d in dims:
                n *= d
            base = (cur + 63) // 64 * 64 + 16 * (k % 4)
            self.spm[name], self.size[name] = base, n
            cur = base + (n + 7) // 8 * 8 + A.GUARD
        if cur > 32768:
            raise Unsupported("scratchpad overflow")

    def spm_ok(self, arr: str, hull) -> bool:
        lo, hi = hull
        return lo >= -A.GUARD + 8 and hi < self.size[arr] + A.GUARD - 8

    # ---- emission helpers ---------------------------------------------------------------------------------------
    def op(self, mn: str, *args, alias=None) -> Op:
        o = Op(mn, list(args), alias=alias)
        if self.ins is not None:
            self.insert_pre(self.ins, o)
        else:
            self.cur.ops.append(o)
        return o

    def insert_pre(self, lc: LoopCtx, o: Op) -> None:
        """Insert an op at the end of a loop's pre-header (keeping other insertion points in that block valid)."""
        p = lc.pre_pos
        lc.pre.ops.insert(p, o)
        for other in self.loop_stack:
            if other is not lc and other.pre is lc.pre and other.pre_pos >= p:
                other.pre_pos += 1
        lc.pre_pos += 1

    def new_label(self, stem="L") -> str:
        self.nlabel += 1
        return f"{stem}{self.nlabel}"

    def start_block(self, label: str | None = None) -> Block:
        b = Block(label)
        self.blocks.append(b)
        self.cur = b
        if self.cur_vloop is not None:
            self.block_owner[id(b)] = self.cur_vloop
        return b

    def sreg(self, v) -> VReg:
        """Value -> scalar register (materialising constants)."""
        if v[0] == "s":
            return v[1]
        if v[0] == "c":
            if v[1] == 0:
                return ZERO
            t = tmp("s")
            self.op("li", t, v[1])
            return t
        raise Unsupported("vector value where a scalar is needed")

    def vreg(self, v) -> VReg:
        if v[0] == "v":
            return v[1]
        invariant = v[0] == "c" or v[1].fixed is not None or v[1] in self.invariant
        if invariant and self.ins is None:
            lc = next((x for x in reversed(self.loop_stack) if x.is_vec), None)
            if lc is not None:                 # loop-invariant broadcast: once, in the pre-header
                key = v[1] if v[0] == "c" else ("r", v[1].id)
                if key not in lc.vconst:
                    r = VReg("v")
                    self.insert_pre(lc, Op("vbc", [r, v[1]]))
                    lc.vconst[key] = r
                return lc.vconst[key]
        t = tmp("v")
        self.op("vbc", t, v[1] if v[0] == "s" else v[1])
        return t

    def sx(self, v):
        """Scalar X/Y operand: register or immediate."""
        return v[1]

    # ---- expressions -------------------------------------------------------------------------------------------
    def uniform(self, e, inst: Inst) -> bool:
        if inst.vec is None:
            return True
        for x in A.sub_exprs(e):
            if isinstance(x, Var):
                if x.kind == "loop" and x.name == inst.vec:
                    return False
                if x.kind == "var" and inst.env.get(x.name, ("s",))[0] == "v":
                    return False
        return True

    def invalidate(self, inst: Inst, var: str | None = None, arr: str | None = None) -> None:
        for c in (inst.cache, inst.ucache):
            for k in list(c):
                for x in A.sub_exprs(k):
                    if (var is not None and isinstance(x, Var) and x.kind == "var" and x.name == var) or \
                            (arr is not None and isinstance(x, Load) and x.array == arr):
                        del c[k]
                        break

    def evict(self, inst: Inst, reg: VReg) -> None:
        for c in (inst.cache, inst.ucache):
            for k in [k for k, v in c.items() if v[1] is reg]:
                del c[k]
        self.cached.discard(reg)

    def ex(self, e, inst: Inst):
        if isinstance(e, Const):
            return ("c", e.value)
        if isinstance(e, Var):
            return self.var_value(e, inst)
        uni = self.uniform(e, inst)
        cache = inst.ucache if uni else inst.cache
        hit = cache.get(e)
        if hit is not None:
            return hit
        val = None
        if uni and self.cfg.licm and inst.mask is None and not self.in_branch and self.loop_stack:
            val = self.try_hoist(e, inst)
        if val is None:
            val = self._ex(e, inst)
        cache[e] = val
        if val[0] != "c":
            self.cached.add(val[1])
        return val

    def try_hoist(self, e, inst: Inst):
        """Evaluate a loop-invariant scalar expression containing a load once, in the pre-header of the outermost
        enclosing loop in which it is invariant."""
        lds = A.loads_of(e)
        if not lds or any(A.flat_aff(self.prog, ld.array, ld.idx) is None for ld in lds):
            return None
        regs = [inst.vars[x][0] for x in A.vars_of(e, "loop") if inst.vars[x][0] is not None]
        vs = A.vars_of(e, "var")
        arrs = {ld.array for ld in lds}
        stack = self.loop_stack
        target = None
        for k in range(len(stack) - 1, -1, -1):
            lc = stack[k]
            if vs & lc.assigned or arrs & lc.written:
                break
            if any(r is lc.reg or self.level.get(r, 99) > k for r in regs):
                break
            target = k
        if target is None:
            return None
        lc = stack[target]
        if lc.nhoist >= 12:
            return None
        key = (e, tuple(r.id for r in regs), tuple(sorted((k, v[1]) for k, v in inst.vars.items()
                                                          if k in A.vars_of(e, "loop"))))
        if key in lc.hoisted:
            return lc.hoisted[key]
        saved_ins, saved_stack = self.ins, self.loop_stack
        self.ins = lc
        self.loop_stack = stack[:target]
        try:
            pre_inst = inst.derive(vec=None, ucache={}, mask=None)
            pre_inst.cache = {}
            val = self._ex(e, pre_inst)
        finally:
            self.ins, self.loop_stack = saved_ins, saved_stack
        lc.hoisted[key] = val
        lc.nhoist += 1
        if val[0] == "s":
            self.invariant.add(val[1])
        return val

    def var_value(self, e: Var, inst: Inst):
        if e.kind == "param":
            return ("s", self.param_reg[e.name])
        if e.kind == "var":
            v = inst.env.get(e.name)
            return v if v is not None else ("c", 0)
        reg, off = inst.vars[e.name]
        if e.name == inst.vec:
            base = self.add_off(reg, off)
            t = tmp("v")
            self.op("vadd", t, self.iota_vec(1), base if isinstance(base, VReg) else base)
            return ("v", t)
        if reg is None:
            return ("c", off)
        if off == 0:
            return ("s", reg)
        t = tmp("s")
        self.op("add", t, reg, off)
        return ("s", t)

    def add_off(self, reg, off):
        if reg is None:
            return off
        if off == 0:
            return reg
        t = tmp("s")
        self.op("add", t, reg, off)
        return t

    def vec_ctx(self) -> LoopCtx:
        for lc in reversed(self.loop_stack):
            if lc.is_vec:
                return lc
        raise Unsupported("no vector loop")

    def iota_vec(self, stride: int) -> VReg:
        lc = self.vec_ctx()
        if stride not in lc.iota:
            r = VReg("v")
            self.insert_pre(lc, Op("viota", [r]))
            if stride != 1:
                sh = _log2(stride)
                self.insert_pre(lc, Op("vshl", [r, r, sh]) if sh is not None else Op("vmul", [r, r, stride]))
            lc.iota[stride] = r
        return lc.iota[stride]

    def _ex(self, e, inst: Inst):
        if isinstance(e, Load):
            return self.load(e.array, e.idx, inst)
        if isinstance(e, Un):
            a = self.ex(e.a, inst)
            return self.unop(e.op, a)
        if isinstance(e, Sel):
            if inst.vec is None and not self.spec_safe(e, inst):
                return self.branchy(e, inst)
            c = self.ex(e.cond, inst)
            a = self.ex(e.a, inst)
            b = self.ex(e.b, inst)
            return self.select(c, a, b)
        if isinstance(e, Bin):
            if e.op in ("and", "or") and inst.vec is None and not self.spec_safe(e, inst):
                return self.branchy(e, inst)
            a = self.ex(e.a, inst)
            b = self.ex(e.b, inst)
            return self.binop(e.op, a, b)
        raise Unsupported(f"expression {type(e).__name__}")

    def spec_safe(self, e, inst: Inst) -> bool:
        R = self.ranges_now(inst)
        for ld in A.cond_loads(e):
            hull = A.access_hull(self.prog, ld.array, ld.idx, R)
            if hull is None or not self.spm_ok(ld.array, hull):
                return False
        return True

    def ranges_now(self, inst: Inst) -> dict:
        return self.global_ranges

    def branchy(self, e, inst: Inst):
        """Scalar short-circuit evaluation with branches (only when speculation would be unsafe)."""
        d = VReg("s", carried=True)
        end = self.new_label()
        saved = dict(inst.cache), dict(inst.ucache)
        if isinstance(e, Sel):
            other = self.new_label()
            c = self.sreg(self.ex(e.cond, inst))
            self.cur.term = Op("bz", [c, other])
            self.start_block()
            self.in_branch += 1
            self.assign_into(d, self.ex(e.a, inst), "s")
            self.cur.term = Op("j", [end])
            self.start_block(other)
            inst.cache, inst.ucache = dict(saved[0]), dict(saved[1])
            self.assign_into(d, self.ex(e.b, inst), "s")
            self.in_branch -= 1
        else:
            a = self.ex(e.a, inst)
            self.op("sne", d, self.sreg(a), 0)
            self.cur.term = Op("bz" if e.op == "and" else "bnz", [d, end])
            self.start_block()
            self.in_branch += 1
            b = self.ex(e.b, inst)
            self.op("sne", d, self.sreg(b), 0)
            self.in_branch -= 1
        self.start_block(end)
        inst.cache, inst.ucache = {}, {}
        inst.ucache = {}
        self.bools.add(d)
        return ("s", d)

    def unop(self, op: str, a):
        if a[0] == "c":
            x = a[1]
            return ("c", {"-": wrap(-x), "~": ~x, "not": int(x == 0), "abs": wrap(abs(x))}[op])
        if a[0] == "s":
            d = tmp("s")
            if op == "-":
                self.op("sub", d, ZERO, a[1])
            elif op == "~":
                self.op("xor", d, a[1], -1)
            elif op == "not":
                self.op("seq", d, a[1], 0)
                self.bools.add(d)
            else:
                t = tmp("s")
                self.op("sub", t, ZERO, a[1])
                self.op("max", d, a[1], t)
            return ("s", d)
        d = tmp("v")
        if op == "-":
            self.op("vmul", d, a[1], -1)
        elif op == "~":
            self.op("vxor", d, a[1], -1)
        elif op == "not":
            self.op("vseq", d, a[1], 0)
            self.bools.add(d)
        else:
            m, t = tmp("v"), tmp("v")
            self.op("vsra", m, a[1], 31)
            self.op("vxor", t, a[1], m)
            self.op("vsub", d, t, m)
        return ("v", d)

    def to_bool(self, a):
        if a[0] == "c":
            return ("c", int(a[1] != 0))
        if a[1] in self.bools:
            return a
        d = tmp(a[0])
        if a[0] == "s":
            self.op("sne", d, a[1], 0)
        else:
            t = tmp("v")
            self.op("vseq", t, a[1], 0)
            self.op("vxor", d, t, 1)
        self.bools.add(d)
        return (a[0], d)

    def binop(self, op: str, a, b):
        if a[0] == "c" and b[0] == "c":
            return ("c", _fold(op, a[1], b[1]))
        if op in ("and", "or"):
            a, b = self.to_bool(a), self.to_bool(b)
            if a[0] == "c":
                a, b = b, a
            if b[0] == "c":
                if op == "and":
                    return a if b[1] else ("c", 0)
                return ("c", 1) if b[1] else a
            r = self.binop("&" if op == "and" else "|", a, b)
            self.bools.add(r[1])
            return r
        # algebraic simplifications with constants
        if b[0] == "c" or a[0] == "c":
            ca, x = (a, b) if a[0] == "c" else (b, a)
            c = ca[1]
            if op == "*" and op in COMM:
                if c == 0:
                    return ("c", 0)
                if c == 1:
                    return x
                sh = _log2(c)
                if sh is not None:
                    return self.binop("<<", x, ("c", sh))
                if x[0] == "s" and 0 < c < (1 << 30):     # two set bits: shift + add beats mul's latency 3
                    lo = c & -c
                    hi = c - lo
                    if hi & (hi - 1) == 0:
                        return self.binop("+", self.binop("*", x, ("c", hi)), self.binop("*", x, ("c", lo)))
                    lo2 = (c + lo) & -(c + lo)
                    if c + lo == lo2:                       # 2^a - 2^b
                        return self.binop("-", self.binop("*", x, ("c", c + lo)), self.binop("*", x, ("c", lo)))
            if op in ("+", "|", "^") and c == 0:
                return x
        if b[0] == "c" and op == "-" and a[0] != "c":
            if b[1] == 0:
                return a
        if b[0] == "c" and op in ("<<", ">>") and b[1] & 31 == 0:
            return a
        vec = a[0] == "v" or b[0] == "v"
        cmp_bool = op in ("<", "<=", ">", ">=", "==", "!=")
        if op == ">":
            op, a, b = "<", b, a
        elif op == ">=":
            r = self.binop("<", a, b)
            return self._not_bool(r)
        elif op == "<=":
            r = self.binop("<", b, a)
            return self._not_bool(r)
        if not vec:
            if a[0] == "c":
                if op in COMM:
                    a, b = b, a
                else:
                    a = ("s", self.sreg(a))
            d = tmp("s")
            if op == "!=":
                self.op("sne", d, a[1], self.sx(b))
            else:
                self.op(SOPS[op], d, a[1], self.sx(b))
            if cmp_bool:
                self.bools.add(d)
            return ("s", d)
        if a[0] != "v":
            if op in COMM:
                a, b = b, a
            else:
                a = ("v", self.vreg(a))
        d = tmp("v")
        if op == "!=":
            t = tmp("v")
            self.op("vseq", t, a[1], self.sx(b))
            self.op("vxor", d, t, 1)
        else:
            self.op(VOPS[op], d, a[1], self.sx(b))
        if cmp_bool:
            self.bools.add(d)
        return ("v", d)

    def _not_bool(self, r):
        if r[0] == "c":
            return ("c", 1 - r[1])
        d = tmp(r[0])
        self.op("xor" if r[0] == "s" else "vxor", d, r[1], 1)
        self.bools.add(d)
        return (r[0], d)

    def select(self, c, a, b):
        if c[0] == "c":
            return a if c[1] else b
        if a[0] == "c" and b[0] == "c" and a[1] == b[1]:
            return a
        if c[0] == "v" or a[0] == "v" or b[0] == "v":
            d = tmp("v")
            self.op("vsel", d, self.vreg(c), self.vreg(a), self.vreg(b))
            return ("v", d)
        d = tmp("s")
        self.op("sel", d, c[1], self.sreg(a), self.sreg(b))
        return ("s", d)

    # ---- memory -------------------------------------------------------------------------------------------------
    def access(self, arr: str, idx, inst: Inst):
        a = A.flat_aff(self.prog, arr, idx)
        if a is not None:
            const = a.get("", 0)
            stride = 0
            terms = []
            for k, c in a.items():
                if k == "":
                    continue
                reg, off = inst.vars[k]
                const += c * off
                if k == inst.vec:
                    stride = c
                if reg is not None:
                    terms.append((k, c, reg))
            if not terms:
                return ("aff", ZERO, self.spm[arr] + const, stride)
            return ("aff", self.pointer(arr, terms), const, stride)
        dims = self.prog.array_dims(arr)
        v = self.ex(idx[0], inst)
        if len(dims) == 2:
            v = self.binop("+", self.binop("*", v, ("c", dims[1])), self.ex(idx[1], inst))
        return ("dyn", None, v, None)

    def pointer(self, arr: str, terms) -> VReg:
        """Register holding spm_base(arr) + sum(c * reg) for the given loop-variable registers: a strength-reduced
        pointer kept in the pre-header / latch of the right loop, or (if impossible) computed right here."""
        depth = len(self.loop_stack)
        K = [k for k, lc in enumerate(self.loop_stack) if any(reg is lc.reg for _k, _c, reg in terms)]
        owner = None
        if K:
            k = max(K)
            if all(self.level.get(reg, depth) <= k for _k, _c, reg in terms):
                owner = self.loop_stack[k]
        else:
            m = max(self.level.get(reg, depth) for _k, _c, reg in terms)
            if m < depth:
                owner = self.loop_stack[m]
        if owner is None:      # some term is defined in the current loop body: compute the address here
            lkey = (self.cur, arr, tuple((k, c, reg.id) for k, c, reg in terms))
            if lkey in self.local_ptrs and self.ins is None:
                return self.local_ptrs[lkey]
            P = tmp("s")
            self.op("li", P, self.spm[arr])
            for _k, c, reg in terms:
                t = self.binop("*", ("s", reg), ("c", c))
                P2 = tmp("s")
                self.op("add", P2, P, t[1])
                P = P2
            if self.ins is None:
                self.local_ptrs[lkey] = P
            return P
        key = (arr, tuple((k, c, reg.id) for k, c, reg in terms))
        if key in owner.pointers:
            return owner.pointers[key]
        P = VReg("s", carried=True)
        self.insert_pre(owner, Op("li", [P, self.spm[arr]]))
        for _k, c, reg in terms:
            if c == 1:
                self.insert_pre(owner, Op("add", [P, P, reg]))
            else:
                t = tmp("s")
                sh = _log2(c)
                self.insert_pre(owner, Op("shl", [t, reg, sh]) if sh is not None else Op("mul", [t, reg, c]))
                self.insert_pre(owner, Op("add", [P, P, t]))
            if reg is owner.reg:
                owner.incs.append((P, c * owner.adv))
        owner.pointers[key] = P
        return P

    def load(self, arr: str, idx, inst: Inst):
        kind, base, x, stride = self.access(arr, idx, inst)
        if kind == "aff":
            if stride == 0 or inst.vec is None:
                d = tmp("s")
                self.op("ld", d, Mem(base, x), alias=arr)
                return ("s", d)
            d = tmp("v")
            if stride == 1:
                self.op("vld", d, Mem(base, x), alias=arr)
            else:
                g = self.add_off(base, x) if base is not ZERO else self.sreg(("c", x))
                self.op("vgather", d, Gat(g, self.iota_vec(stride)), alias=arr)
            return ("v", d)
        if x[0] == "c":
            d = tmp("s")
            self.op("ld", d, Mem(ZERO, self.spm[arr] + x[1]), alias=arr)
            return ("s", d)
        if x[0] == "s":
            d = tmp("s")
            self.op("ld", d, Mem(x[1], self.spm[arr]), alias=arr)
            return ("s", d)
        idx = x[1]
        if inst.mask is not None:
            idx = self.select(inst.mask, x, ("c", 0))[1]
        d = tmp("v")
        self.op("vgather", d, Gat(self.sreg(("c", self.spm[arr])), idx), alias=arr)
        return ("v", d)

    def store(self, arr: str, idx, val, inst: Inst) -> None:
        kind, base, x, stride = self.access(arr, idx, inst)
        m = inst.mask
        if kind == "aff" and (stride == 0 or inst.vec is None):
            if m is not None:
                old = tmp("s")
                self.op("ld", old, Mem(base, x), alias=arr)
                val = self.select(m, val, ("s", old))
            if val[0] == "v":
                raise Unsupported("vector value stored to a scalar address")
            self.op("st", self.sreg(val), Mem(base, x), alias=arr)
            return
        if kind == "aff":
            g = None
            if stride != 1:
                g = self.add_off(base, x) if base is not ZERO else self.sreg(("c", x))
            if m is not None:
                old = tmp("v")
                if stride == 1:
                    self.op("vld", old, Mem(base, x), alias=arr)
                else:
                    self.op("vgather", old, Gat(g, self.iota_vec(stride)), alias=arr)
                val = self.select(m, val, ("v", old))
            vr = self.vreg(val)
            if stride == 1:
                self.op("vst", vr, Mem(base, x), alias=arr)
            else:
                self.op("vscatter", vr, Gat(g, self.iota_vec(stride)), alias=arr)
            return
        if x[0] == "v":
            raise Unsupported("vector scatter with data-dependent index")
        if m is not None:
            old = tmp("s")
            addr = Mem(ZERO, self.spm[arr] + x[1]) if x[0] == "c" else Mem(x[1], self.spm[arr])
            self.op("ld", old, addr, alias=arr)
            val = self.select(m, val, ("s", old))
        if val[0] == "v":
            raise Unsupported("vector value stored to a scalar address")
        addr = Mem(ZERO, self.spm[arr] + x[1]) if x[0] == "c" else Mem(x[1], self.spm[arr])
        self.op("st", self.sreg(val), addr, alias=arr)

    # ---- statements -----------------------------------------------------------------------------------------------
    def assign_into(self, target: VReg, val, cls: str) -> None:
        """target = val (target is a variable's register)."""
        last = self.cur.ops[-1] if (self.cur.ops and self.ins is None) else None
        if val[0] != "c" and val[1].tag == "tmp" and last is not None and last.dst is val[1] and val[0] == cls \
                and val[1] not in self.cached:
            last.dst = target
            last.args[0] = target
            if val[1] in self.bools:
                self.bools.add(target)
            else:
                self.bools.discard(target)
            return
        if cls == "s":
            if val[0] == "c":
                self.op("li", target, val[1])
            elif val[0] == "s":
                self.op("mov", target, val[1])
            else:
                raise Unsupported("vector into scalar variable")
        else:
            if val[0] == "v":
                self.op("vmov", target, val[1])
            else:
                self.op("vbc", target, val[1])
        self.bools.discard(target)

    def stmts(self, ss, groups, top: bool = False) -> None:
        if not groups:
            return
        if len(groups) > 1:
            for g in groups:
                self.stmts(ss, [g], top)
            return
        g = groups[0]
        for s in ss:
            if isinstance(s, For):
                self.for_(s, g)
            elif isinstance(s, If):
                self.if_(s, g)
            else:
                for inst in g:
                    self.simple(s, inst, top)

    def simple(self, s, inst: Inst, top: bool) -> None:
        if isinstance(s, Store):
            val = self.ex(s.expr, inst)
            self.store(s.array, s.idx, val, inst)
            self.invalidate(inst, arr=s.array)
            return
        x = s.name
        cls = "v" if inst.vec is not None else "s"
        reads_self = x in A.vars_of(s.expr, "var")
        cur = inst.env.get(x)
        saved_mask = inst.mask
        if inst.mask is not None and inst.mask is inst.lane and x in inst.lprivs:
            inst.mask = None           # inactive tail lanes of a private never reach memory
        try:
            self._assign(s, inst, x, cls, reads_self, cur, top)
        finally:
            inst.mask = saved_mask

    def _assign(self, s, inst: Inst, x: str, cls: str, reads_self: bool, cur, top: bool) -> None:
        if reads_self and cur is not None and cur[0] == "v" and inst.mask is None and self.try_vmac(s, inst, cur[1]):
            self.invalidate(inst, var=x)
            return
        val = self.ex(s.expr, inst)
        fresh = (not reads_self and (inst.mask is None or inst.mask is inst.lane) and top and x in inst.privates) or \
                (not reads_self and inst.root and not self.loop_stack and not self.in_branch and inst.mask is None)
        if fresh:
            if val[0] == cls and val[1].tag == "tmp":
                self.evict(inst, val[1])
                val[1].tag = "priv"          # now a variable's register: never bind it to a second name
                inst.env[x] = val
                self.invalidate(inst, var=x)
                return
            r = VReg(cls, tag="priv")
            self.assign_into(r, val, cls)
            inst.env[x] = (cls, r)
            self.invalidate(inst, var=x)
            return
        if cur is None:
            cur = (cls, VReg(cls, carried=True))
            self.assign_into(cur[1], ("c", 0), cls)
            inst.env[x] = cur
        if inst.mask is not None:
            val = self.select(inst.mask, val, cur)
        elif val[0] != "c" and val[1].tag == "tmp":
            self.evict(inst, val[1])
        self.assign_into(cur[1], val, cur[0])
        self.invalidate(inst, var=x)

    def try_vmac(self, s, inst: Inst, acc: VReg) -> bool:
        e = s.expr
        if not (isinstance(e, Bin) and e.op == "+"):
            return False
        if isinstance(e.a, Var) and e.a.name == s.name and isinstance(e.b, Bin) and e.b.op == "*":
            m = e.b
        elif isinstance(e.b, Var) and e.b.name == s.name and isinstance(e.a, Bin) and e.a.op == "*":
            m = e.a
        else:
            return False
        if s.name in A.vars_of(m, "var"):
            return False
        p, q = self.ex(m.a, inst), self.ex(m.b, inst)
        if p[0] != "v":
            p, q = q, p
        if p[0] != "v":
            return False
        if q[0] == "c" and _log2(q[1]) is not None:
            return False     # a shift and an add are as good
        self.op("vmac", acc, p[1], q[1])
        return True

    def precreate(self, stmts, g, skip=()) -> None:
        for x in sorted(A.assigned_vars(stmts)):
            if x in skip:
                continue
            for inst in g:
                if x not in inst.env:
                    cls = "v" if inst.vec is not None else "s"
                    r = VReg(cls, carried=True)
                    self.assign_into(r, ("c", 0), cls)
                    inst.env[x] = (cls, r)

    def if_(self, s: If, g) -> None:
        inst0 = g[0]
        uni = all(self.uniform(s.cond, inst) for inst in g)
        convertible = not A.has_loop(s.then) and not A.has_loop(s.orelse)
        if not uni or (convertible and inst0.mask is not None):
            if not convertible:
                raise Unsupported("loop under a varying condition")
            for inst in g:
                self.masked_if(s, inst)
            return
        if convertible and self.small_safe(s, inst0):
            for inst in g:
                self.masked_if(s, inst)
            return
        # real branches
        self.precreate(s.then + s.orelse, g)
        c = self.sreg(self.ex(s.cond, inst0))
        other, end = self.new_label(), self.new_label()
        self.cur.term = Op("bz", [c, other])
        self.start_block()
        self.in_branch += 1
        for inst in g:
            inst.cache, inst.ucache = {}, {}
        self.stmts(s.then, [g])
        if s.orelse:
            self.cur.term = Op("j", [end])
            self.start_block(other)
            for inst in g:
                inst.cache, inst.ucache = {}, {}
            self.stmts(s.orelse, [g])
            self.start_block(end)
        else:
            self.start_block(other)
        self.in_branch -= 1
        shared = {}
        for inst in g:
            inst.cache = {}
            inst.ucache = shared

    def small_safe(self, s: If, inst: Inst) -> bool:
        """Is it worth and safe to if-convert a uniform condition (evaluate both arms, select results)?"""
        n = 0
        R = self.ranges_now(inst)
        for st in A.walk(s.then + s.orelse):
            n += 1
            for e in A.stmt_exprs(st):
                for ld in A.loads_of(e):
                    hull = A.access_hull(self.prog, ld.array, ld.idx, R)
                    if hull is None or not self.spm_ok(ld.array, hull):
                        return False
            if isinstance(st, Store):
                hull = A.access_hull(self.prog, st.array, st.idx, R)
                if hull is None or hull[0] < 0 or hull[1] >= self.size[st.array]:
                    return False
        return n <= 6

    def masked_if(self, s: If, inst: Inst) -> None:
        if len(s.then) == 1 and len(s.orelse) == 1 and isinstance(s.then[0], Store) \
                and isinstance(s.orelse[0], Store) and s.then[0].array == s.orelse[0].array \
                and s.then[0].idx == s.orelse[0].idx:
            st = s.then[0]
            self.simple(Store(st.array, st.idx, Sel(s.cond, st.expr, s.orelse[0].expr)), inst, False)
            return
        self.precreate(s.then + s.orelse, [inst])
        c = self.to_bool(self.ex(s.cond, inst))
        m = inst.mask
        if c[0] == "c":
            arm = s.then if c[1] else s.orelse
            self.stmts(arm, [[inst]])
            return
        mt = c if m is None else self.binop("&", m, c)
        nc = self._not_bool(c)
        mf = nc if m is None else self.binop("&", m, nc)
        self.bools.add(mt[1])
        self.bools.add(mf[1])
        saved_cache = inst.cache, inst.ucache
        inst.mask = mt
        inst.cache, inst.ucache = dict(saved_cache[0]), dict(saved_cache[1])
        self.stmts(s.then, [[inst]])
        if s.orelse:
            inst.mask = mf
            inst.cache, inst.ucache = dict(saved_cache[0]), dict(saved_cache[1])
            self.stmts(s.orelse, [[inst]])
        inst.mask = m
        inst.cache, inst.ucache = {}, {}

    # ---- loops ----------------------------------------------------------------------------------------------------
    def for_(self, s: For, g, bounds=None) -> None:
        inst0 = g[0]
        lo = bounds[0] if bounds else self.ex(s.lo, inst0)
        hi = bounds[1] if bounds else self.ex(s.hi, inst0)
        if id(s) in self.vecplan and inst0.vec is None and len(g) == 1:
            self.vec_loop(s, g[0], lo, hi)
            return
        self.scalar_loop(s, g, lo, hi)

    def trip(self, lo, hi, step: int):
        """Trip count value of range(lo, hi, step) (constant or scalar register; never negative)."""
        if lo[0] == "c" and hi[0] == "c":
            return ("c", max(0, (hi[1] - lo[1] + step - 1) // step))
        n = self.binop("-", hi, lo)
        if step > 1:
            sh = _log2(step)
            if sh is None:
                raise Unsupported("runtime trip count with a non power of two step")
            n = self.binop(">>", self.binop("+", n, ("c", step - 1)), ("c", sh))
        return self.binop("max", n, ("c", 0))

    def var_start(self, lo) -> VReg:
        xr = VReg("s", carried=True)
        self.assign_into(xr, lo, "s")
        self.level[xr] = len(self.loop_stack)
        return xr

    def scalar_loop(self, s: For, g, lo, hi) -> None:
        n = self.trip(lo, hi, s.step)
        if n[0] == "c" and n[1] == 0:
            return
        cls = A.classify_loop_vars(s, self.paths)
        privates = frozenset(x for x, c in cls.items() if c == "private")
        self.precreate(s.body, g, skip=privates)
        innermost = not A.has_loop(s.body)
        F = 1
        if self.cfg.unroll and innermost:
            F = min(self.cfg.max_f, self.cfg.fcap.get(id(s), 99))
            if len(g) == 1 and g[0].vec is None and A.work(s.body) <= 12 and self.cfg.max_f >= 4:
                F = min(8, self.cfg.fcap.get(id(s), 99))      # small scalar bodies: amortise the loop overhead
            if len(g) * F > 8:
                F = max(1, 8 // len(g))
        reds = {x: c[1] for x, c in cls.items() if c != "private" and c != "carried"}
        bodyw = A.work(s.body)
        if n[0] != "c" and innermost and self.cfg.unroll and s.step == 1 and self.predicate_loop(s, g, lo, n, privates):
            return
        full = (n[0] == "c" and self.cfg.unroll and n[1] <= FULL_UNROLL_TRIPS and n[1] * bodyw * len(g) <= FULL_UNROLL_WORK
                and self.cfg.fcap.get(id(s), 99) >= n[1])
        if full or (n[0] == "c" and n[1] == 1):
            base_reg, base_off = (None, lo[1]) if lo[0] == "c" else (self.var_start(lo), 0)
            copies = n[1]
            groups = [[inst.derive(vars={**inst.vars, s.var: (base_reg, base_off + t * s.step)},
                                   privates=privates) for inst in g] for t in range(copies)]
            self.with_split(groups, reds, lambda grs: self.stmts(s.body, grs, top=True))
            for inst in g:
                inst.cache, inst.ucache = {}, {}
            return
        xr = self.var_start(lo)
        if n[0] == "c":
            main, rem = n[1] // F, n[1] % F
            mainv, remv = ("c", main), ("c", rem)
        else:
            sh = _log2(F)
            mainv = self.binop(">>", n, ("c", sh)) if F > 1 else n
            remv = self.binop("&", n, ("c", F - 1)) if F > 1 else ("c", 0)
        if not (mainv[0] == "c" and mainv[1] == 0):
            def mk(xreg, F=F):
                return [[inst.derive(vars={**inst.vars, s.var: (xreg, f * s.step)}, privates=privates)
                         for inst in g] for f in range(F)]
            self.counted_loop(s, xr, mainv, F * s.step, mk, reds, g)
        if not (remv[0] == "c" and remv[1] == 0):
            if remv[0] == "c":
                groups = [[inst.derive(vars={**inst.vars, s.var: (xr, t * s.step)}, privates=privates)
                           for inst in g] for t in range(remv[1])]
                self.stmts(s.body, groups, top=True)
            else:
                def mk1(xreg):
                    return [[inst.derive(vars={**inst.vars, s.var: (xreg, 0)}, privates=privates) for inst in g]]
                self.counted_loop(s, xr, remv, s.step, mk1, {}, g)
        for inst in g:
            inst.cache, inst.ucache = {}, {}

    def predicate_loop(self, s: For, g, lo, n, privates) -> bool:
        """An innermost loop whose runtime trip count is provably small: K straight-line copies, copy t guarded by
        (t < trip count) through if-conversion. Every access of a copy must stay inside the guarded scratchpad."""
        R = self.global_ranges
        K = A.diff_ub(s.hi, s.lo, R)
        if K is None or not 1 <= K <= 8 or any(inst.mask is not None or inst.vec is not None for inst in g):
            return False
        r = R.get(s.var)
        if r is None:
            return False
        RX = {**R, s.var: (r[0], r[1] + K)}
        for st in A.walk(s.body):
            exprs = A.stmt_exprs(st)
            accs = [(ld.array, ld.idx) for e in exprs for ld in A.loads_of(e)]
            if isinstance(st, Store):
                accs.append((st.array, st.idx))
            for arr, idx in accs:
                h = A.access_hull(self.prog, arr, idx, RX)
                if h is None or not self.spm_ok(arr, h):
                    return False
        base = self.var_start(lo)
        nr = self.sreg(n)
        groups = []
        for t in range(K):
            m = tmp("s")
            self.op("slt", m, ZERO, nr) if t == 0 else self.op("slt", m, self.sreg(("c", t)), nr)
            self.bools.add(m)
            grp = []
            for inst in g:
                d = inst.derive(vars={**inst.vars, s.var: (base, t)}, privates=privates, mask=("s", m))
                grp.append(d)
            groups.append(grp)
        self.stmts(s.body, groups, top=False)
        for inst in g:
            inst.cache, inst.ucache = {}, {}
        return True

    def with_split(self, groups, reds: dict, body_fn) -> None:
        """Run body_fn(groups) with each reduction variable split into one partial accumulator per group (so the
        copies do not serialise on it), then combine the partials."""
        if len(groups) <= 1 or not reds or not self.cfg.unroll:
            body_fn(groups)
            return
        nvec = sum(1 for inst in groups[0] if inst.vec is not None)
        if nvec:
            P = min(len(groups), max(1, 4 // (nvec * len(reds))))
        else:
            P = min(len(groups), max(1, 4 // len(reds)))
        if P <= 1:
            body_fn(groups)
            return
        partial = []   # (base inst env value, [partial values], op)
        for x, op in reds.items():
            for col, inst in enumerate(groups[0]):
                base = inst.env.get(x)
                if base is None or base[1] in self.partials:
                    continue
                parts = []
                for _pi in range(1, P):
                    r = VReg(base[0], carried=True)
                    self.assign_into(r, ("c", RED_ID[op]), base[0])
                    parts.append((base[0], r))
                    self.partials.add(r)
                self.partials.add(base[1])
                for gi in range(1, len(groups)):
                    k = gi % P
                    if k:
                        groups[gi][col].env[x] = parts[k - 1]
                partial.append((base, parts, op))
        body_fn(groups)
        for base, _parts, _op in partial:
            self.partials.discard(base[1])
        for base, parts, op in partial:
            acc = parts[0]
            for p in parts[1:]:
                acc = self.binop(op, acc, p)
            self.assign_into(base[1], self.binop(op, base, acc), base[0])

    def counted_loop(self, s: For, xr: VReg, count, adv: int, make_groups, reds: dict, g, vec_info=None,
                     setup=None) -> None:
        """Emit `count` trips of a loop whose variable register xr advances by adv per trip."""
        single = count[0] == "c" and count[1] == 1
        cnt = None
        if not single:
            cnt = VReg("s", carried=True)
            self.assign_into(cnt, count, "s")
        pre = self.cur
        lc = LoopCtx(s.var, xr, adv, pre, s.body)
        if vec_info is not None:
            lc.is_vec = True
            lc.iota = vec_info.setdefault("iota", {})
        skip = None
        if count[0] != "c":
            skip = self.new_label("skip")
            self.cur.term = Op("bz", [cnt, skip])
            self.start_block()
        groups = make_groups(xr)
        shared = [{} for _ in groups]
        for gi, grp in enumerate(groups):
            for inst in grp:
                inst.cache, inst.ucache = {}, shared[gi]
        self.loop_stack.append(lc)
        top = self.new_label("top")

        def body(grs):
            first = len(self.blocks)
            if not single:
                self.start_block(top)
            if setup is not None:
                setup(grs)
            self.stmts(s.body, grs, top=True)
            for P, inc in lc.incs:
                self.op("add", P, P, inc)
            self.op("add", xr, xr, adv)
            self.local_ptrs.clear()
            if not single:
                self.op("sub", cnt, cnt, 1)
                self.cur.term = Op("bnz", [cnt, top])
                self.loops.append((first, len(self.blocks) - 1))
                self.start_block()

        try:
            self.with_split(groups, reds, body)
        finally:
            self.loop_stack.pop()
        if skip is not None:
            self.start_block(skip)

    def vec_loop(self, s: For, inst: Inst, lo, hi) -> None:
        saved = self.cur_vloop, self.invariant
        self.cur_vloop, self.invariant = id(s), set()
        self.block_owner[id(self.cur)] = id(s)
        try:
            self._vec_loop(s, inst, lo, hi)
        finally:
            self.cur_vloop, self.invariant = saved

    def _vec_loop(self, s: For, inst: Inst, lo, hi) -> None:
        info = self.vecplan[id(s)]
        n = self.binop("max", self.binop("-", hi, lo), ("c", 0)) if not (lo[0] == "c" and hi[0] == "c") \
            else ("c", max(0, hi[1] - lo[1]))
        if n[0] == "c" and n[1] < 8:
            self.scalar_loop(s, [inst], lo, hi)
            return
        U = min(self.cfg.max_u, self.cfg.ucap.get(id(s), 99)) if self.cfg.unroll else 1
        if A.has_loop(s.body):
            U = min(U, 4)
        # vector registers: accumulators and private variables live per copy, plus a few temporaries
        per_copy = len(info.reductions) + max(1, len(info.privates)) + 2
        while U > 1 and U * per_copy > 14:
            U //= 2
        if n[0] == "c":
            while U > 1 and n[1] < 8 * U:
                U //= 2
        self.vec_u[id(s)] = U
        privates = frozenset(info.privates)
        reds = info.reductions
        self.precreate(s.body, [inst], skip=privates)
        xr = self.var_start(lo)
        vinfo: dict = {}
        accs = {}
        for x, op in reds.items():
            accs[x] = []
            for _u in range(U):
                r = VReg("v", carried=True)
                self.op("vbc", r, RED_ID[op])
                accs[x].append(r)

        def mk(U):
            def make(xreg):
                env_u = []
                for u in range(U):
                    env = dict(inst.env)
                    for x in reds:
                        env[x] = ("v", accs[x][u])
                    env_u.append(inst.derive(vars={**inst.vars, s.var: (xreg, 8 * u)}, vec=s.var, env=env,
                                             privates=privates))
                return [env_u]
            return make

        sh = _log2(8 * U)
        tail_ok = info.tail_ok and self.cfg.unroll
        if n[0] == "c":
            mainv = ("c", n[1] // (8 * U))
            r1 = ("c", (n[1] % (8 * U)) // 8)
            rs = ("c", n[1] % 8)
        else:
            mainv = self.binop(">>", n, ("c", sh))
            r1 = self.binop(">>", self.binop("&", n, ("c", 8 * U - 1)), ("c", 3)) if U > 1 else ("c", 0)
            rs = self.binop("&", n, ("c", 7))
        if not (mainv[0] == "c" and mainv[1] == 0):
            self.counted_loop(s, xr, mainv, 8 * U, mk(U), {}, [inst], vec_info=vinfo)
        if tail_ok and r1[0] == "c" and rs[0] == "c" and r1[1] + (rs[1] > 0) > 0:
            # the remaining full vectors plus one lane-masked vector, as independent copies
            nfull, masked = r1[1], rs[1] > 0
            self.tail(s, inst, xr, nfull, rs if masked else None, accs, reds, privates, vinfo)
        else:
            if not (r1[0] == "c" and r1[1] == 0):
                self.counted_loop(s, xr, r1, 8, mk(1), {}, [inst], vec_info=vinfo)
            if tail_ok and not (rs[0] == "c" and rs[1] == 0):
                self.tail(s, inst, xr, 0, rs, accs, reds, privates, vinfo)
        # combine the vector accumulators into the scalar variables
        for x, op in reds.items():
            acc = ("v", accs[x][0])
            for r in accs[x][1:]:
                acc = self.binop(op, acc, ("v", r))
            red = self.hreduce(op, acc[1])
            base = inst.env[x]
            self.assign_into(base[1], self.binop(op, base, red), "s")
        inst.cache, inst.ucache = {}, {}
        if not tail_ok:
            if rs[0] == "c":
                groups = [[inst.derive(vars={**inst.vars, s.var: (xr, t)}, privates=privates)] for t in range(rs[1])]
                self.stmts(s.body, groups, top=True)
            else:
                self.scalar_loop(s, [inst], ("s", xr), self.binop("+", ("s", xr), rs))
        inst.cache, inst.ucache = {}, {}

    def tail(self, s: For, inst: Inst, xr: VReg, nfull: int, rs, accs, reds, privates, vinfo) -> None:
        """nfull full vectors and (if rs is given) one vector whose lanes >= rs are masked off."""
        count = nfull + (rs is not None)

        def make(xreg):
            out = []
            for u in range(count):
                env = dict(inst.env)
                for x in reds:
                    env[x] = ("v", accs[x][u % len(accs[x])])
                out.append(inst.derive(vars={**inst.vars, s.var: (xreg, 8 * u)}, vec=s.var, env=env,
                                       privates=privates))
            return [out]

        def setup(groups):
            if rs is None:
                return
            last = groups[0][-1]
            m = tmp("v")
            self.op("vslt", m, self.iota_vec(1), rs[1])
            self.bools.add(m)
            last.mask = ("v", m)
            last.lane = last.mask
            last.lprivs = privates

        self.counted_loop(s, xr, ("c", 1), 8 * count, make, {}, [inst], vec_info=vinfo, setup=setup)

    def hreduce(self, op: str, v: VReg):
        d = tmp("s")
        if op == "+":
            self.op("vrsum", d, v)
        elif op == "max":
            self.op("vrmax", d, v)
        elif op == "min":
            self.op("vrmin", d, v)
        else:
            cur = v
            for k in (4, 2, 1):
                t = tmp("v")
                self.op("valign", t, cur, cur, k)
                cur = self.binop(op, ("v", cur), ("v", t))[1]
            self.op("vget", d, cur, 0)
        return ("s", d)
