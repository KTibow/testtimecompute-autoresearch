"""Whole-program driver of the reference compiler: DMA streaming plan, segmented top-level loops, output write-back,
then scheduling, register allocation and emission."""

from __future__ import annotations

from kestrel.lang import For, Program

from . import analysis as A
from .lir import ZERO, Op, RAFail, VReg, allocate, eliminate_dead, emit, schedule_block
from .lower import Inst, Lowerer

STORE_TAG = 7


def _subtract(loaded: list, lo: int, hi: int) -> list:
    """Parts of [lo, hi) not covered by the sorted disjoint intervals in `loaded`."""
    out, cur = [], lo
    for a, b in loaded:
        if b <= cur or a >= hi:
            continue
        if a > cur:
            out.append((cur, min(a, hi)))
        cur = max(cur, b)
        if cur >= hi:
            break
    if cur < hi:
        out.append((cur, hi))
    return out


def _add(loaded: list, lo: int, hi: int) -> list:
    out = sorted(loaded + [(lo, hi)])
    merged = []
    for a, b in out:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


class Compiler(Lowerer):
    def plan(self) -> None:
        prog, cfg = self.prog, self.cfg
        body = prog.body
        ins = [p.name for p in prog.params if p.kind == "in"]
        self.segs: dict[int, tuple] = {}      # t -> (nseg, G, lo, hi_end, step, first wait index)
        self.waits: list[dict] = []           # {t, reqs: [(arr, lo, n)], tag}
        self.issue: dict[int, list] = {}      # t -> wait indices whose requests are issued before statement t
        self.wait_at: dict[int, int | None] = {}
        if not cfg.dma:
            reqs = [(a, 0, self.size[a]) for a in ins if self.size[a]]
            self.waits.append({"t": 0, "reqs": reqs, "tag": 0})
            self.issue[0] = [0]
            self.wait_at = {t: None for t in range(len(body))}
            self.wait_at[0] = 0 if reqs else None
            self.outs = {p.name: ("end",) for p in prog.params if p.kind == "out"}
            return
        loaded = {a: [] for a in ins}
        nest_of_wait: list[int] = []
        for t, s in enumerate(body):
            seg_ranges = [None]
            if isinstance(s, For):
                tc = A.trip_const(s)
                lo = A.const_of(s.lo)
                need = self.need(s, {s.var: A.loop_range(s, {})}) if tc else {}
                words = sum(h[1] - h[0] + 1 for h in need.values())
                if tc and lo is not None and tc >= 2 and words >= 256:
                    gran = 8 * cfg.max_u if id(s) in self.vecplan else 1
                    nseg = min(7, max(1, tc // gran), max(1, words // 384))
                    if nseg > 1:
                        G = -(-tc // nseg)
                        G = -(-G // gran) * gran
                        nseg = -(-tc // G)
                    if nseg > 1:
                        hi_end = lo + tc * s.step
                        self.segs[t] = (nseg, G, lo, hi_end, s.step, len(self.waits))
                        seg_ranges = []
                        for k in range(nseg):
                            a = lo + k * G * s.step
                            b = min(lo + (k + 1) * G * s.step, hi_end)
                            seg_ranges.append((a, b - s.step))
            for r in seg_ranges:
                R = {s.var: r} if r is not None else {}
                need = self.need(s, R) if r is not None else self.need(s, {})
                reqs = []
                for arr in ins:
                    if arr not in need:
                        continue
                    lo_, hi_ = need[arr]
                    for a, b in _subtract(loaded[arr], lo_, hi_ + 1):
                        if reqs and reqs[-1][0] == arr and a - (reqs[-1][1] + reqs[-1][2]) < 64:
                            pa, pl, pn = reqs[-1]
                            reqs[-1] = (arr, pl, b - pl)
                        else:
                            reqs.append((arr, a, b - a))
                    loaded[arr] = _add(loaded[arr], lo_, hi_ + 1)
                g = len(self.waits)
                self.waits.append({"t": t, "reqs": reqs, "tag": g % 7})
                nest_of_wait.append(t)
            if t not in self.segs:
                self.wait_at[t] = len(self.waits) - 1 if self.waits[-1]["reqs"] else None
        for g, w in enumerate(self.waits):
            if not w["reqs"]:
                continue
            at = nest_of_wait[g - 7] + 1 if g >= 7 else 0
            at = min(at, w["t"])
            self.issue.setdefault(at, []).append(g)
        # outputs
        self.outs = {}
        for p in prog.params:
            if p.kind != "out":
                continue
            writers = [t for t, s in enumerate(body) if p.name in A.written_arrays([s])]
            if not writers:
                self.outs[p.name] = ("zero",)
                continue
            t = writers[-1]
            st = self.stream_form(body[t], p.name) if t in self.segs else None
            self.outs[p.name] = ("stream", t, *st) if st else ("whole", t)

    def need(self, s, R: dict) -> dict:
        """Element hull of every In array read by statement s, given ranges R of its own loop variable."""
        inner: dict = {}
        if isinstance(s, For):
            A.ranges_in(s.body, R, inner)
        else:
            A.ranges_in([s], R, inner)
        RA = {**R, **inner}
        out: dict = {}
        for st in A.walk([s]):
            for e in A.stmt_exprs(st):
                for ld in A.loads_of(e):
                    p = next((q for q in self.prog.params if q.name == ld.array), None)
                    if p is None or p.kind != "in":
                        continue
                    h = A.access_hull(self.prog, ld.array, ld.idx, RA)
                    n = self.size[ld.array]
                    h = (0, n - 1) if h is None else (max(0, h[0]), min(n - 1, h[1]))
                    if h[0] > h[1]:
                        continue
                    if ld.array in out:
                        o = out[ld.array]
                        h = (min(o[0], h[0]), max(o[1], h[1]))
                    out[ld.array] = h
        return out

    def stream_form(self, s: For, arr: str):
        """(c, gmin) if every store to arr in loop s has element index c*var + g with g's range independent of var
        and narrower than c: each segment of s then writes back exactly [c*lo + gmin, c*hi + gmin)."""
        v = s.var
        for st in A.walk(s.body):
            if isinstance(st, For) and v in (A.vars_of(st.lo, "loop") | A.vars_of(st.hi, "loop")):
                return None
        inner: dict = {}
        A.ranges_in(s.body, {v: A.loop_range(s, {})}, inner)
        c = None
        gmin, gmax = None, None
        for st in A.walk(s.body):
            if not (hasattr(st, "array") and st.array == arr):
                continue
            a = A.flat_aff(self.prog, arr, st.idx)
            if a is None or a.get(v, 0) <= 0:
                return None
            if c is not None and a[v] != c:
                return None
            c = a[v]
            rest = {k: x for k, x in a.items() if k != v}
            h = A.aff_ival(rest, inner)
            if h is None:
                return None
            gmin = h[0] if gmin is None else min(gmin, h[0])
            gmax = h[1] if gmax is None else max(gmax, h[1])
        if c is None or gmax - gmin + 1 > c * s.step:
            return None
        return (c, gmin)

    # ---- emission -----------------------------------------------------------------------------------------------
    def dma(self, mn: str, arr: str, lo, n, tag) -> None:
        """dload/dstore of arr[lo : lo+n] (lo, n: int or VReg)."""
        spm = VReg("s", tag="tmp")
        dram = VReg("s", tag="tmp")
        base = self.param_reg[arr]
        if isinstance(lo, int):
            self.op("li", spm, self.spm[arr] + lo)
            if lo:
                self.op("add", dram, base, lo)
            else:
                dram = base
        else:
            self.op("add", spm, lo, self.spm[arr])
            self.op("add", dram, base, lo)
        if mn == "dload":
            self.op("dload", spm, dram, n, tag)
        else:
            self.op("dstore", dram, spm, n, tag)

    def issue_requests(self, t: int) -> None:
        for g in self.issue.get(t, []):
            w = self.waits[g]
            for arr, lo, n in w["reqs"]:
                self.dma("dload", arr, lo, n, w["tag"])

    def program(self) -> None:
        self.plan()
        prog = self.prog
        root = Inst({}, None, {})
        root.root = True
        for name, o in self.outs.items():
            if o[0] == "zero":
                self.dma("dstore", name, 0, self.size[name], STORE_TAG)
        for t, s in enumerate(prog.body):
            self.issue_requests(t)
            for name, o in self.outs.items():
                if o[0] == "stream" and o[1] == t:
                    _, _, c, gmin = o
                    nseg, G, lo, hi_end, step, _g0 = self.segs[t]
                    a, b = 0, min(self.size[name], max(0, c * lo + gmin))
                    if b > a:
                        self.dma("dstore", name, a, b - a, STORE_TAG)
                    a = max(0, c * hi_end + gmin)
                    if self.size[name] > a:
                        self.dma("dstore", name, a, self.size[name] - a, STORE_TAG)
            if t in self.segs:
                self.segmented(t, s, root)
            else:
                g = self.wait_at.get(t)
                if g is not None:
                    self.op("dwait", self.waits[g]["tag"])
                self.stmts([s], [[root]])
            for name, o in self.outs.items():
                if o[0] == "whole" and o[1] == t:
                    self.dma("dstore", name, 0, self.size[name], STORE_TAG)
        for name, o in self.outs.items():
            if o[0] == "end":
                self.dma("dstore", name, 0, self.size[name], STORE_TAG)
        self.cur.term = Op("halt", [])

    def segmented(self, t: int, s: For, root: Inst) -> None:
        nseg, G, lo, hi_end, step, g0 = self.segs[t]
        cls = A.classify_loop_vars(s, self.paths)
        self.precreate(s.body, [root], skip={x for x, c in cls.items() if c == "private"})
        lo_r = VReg("s", carried=True)
        tag_r = VReg("s", carried=True)
        cnt = VReg("s", carried=True)
        self.op("li", lo_r, lo)
        self.op("li", tag_r, g0 % 7)
        self.op("li", cnt, nseg)
        first = len(self.blocks)
        top = self.new_label("seg")
        self.start_block(top)
        hi = self.binop("min", self.binop("+", ("s", lo_r), ("c", G * step)), ("c", hi_end))
        self.op("dwait", tag_r)
        root.cache, root.ucache = {}, {}
        self.for_(s, [root], bounds=(("s", lo_r), hi))
        for name, o in self.outs.items():
            if o[0] == "stream" and o[1] == t:
                _, _, c, gmin = o
                a = self.binop("max", self.binop("+", self.binop("*", ("s", lo_r), ("c", c)), ("c", gmin)), ("c", 0))
                b = self.binop("min", self.binop("+", self.binop("*", hi, ("c", c)), ("c", gmin)),
                               ("c", self.size[name]))
                n = self.binop("max", self.binop("-", b, a), ("c", 0))
                self.dma("dstore", name, self.sreg(a), self.sreg(n), STORE_TAG)
        self.assign_into(lo_r, hi, "s")
        t1 = VReg("s", tag="tmp")
        c7 = VReg("s", tag="tmp")
        self.op("add", t1, tag_r, 1)
        self.op("seq", c7, t1, 7)
        self.op("sel", tag_r, c7, ZERO, t1)
        self.op("sub", cnt, cnt, 1)
        self.cur.term = Op("bnz", [cnt, top])
        self.loops.append((first, len(self.blocks) - 1))
        self.start_block()
        root.cache, root.ucache = {}, {}


class LoopPressure(Exception):
    """Register allocation failed inside a vector loop: retry with fewer vectors per iteration there."""

    def __init__(self, loop_id: int, u: int):
        super().__init__(f"register pressure in vector loop (U={u})")
        self.loop_id, self.u = loop_id, u


def compile_with(prog: Program, cfg) -> str:
    c = Compiler(prog, cfg)
    c.program()
    eliminate_dead(c.blocks)
    for b in c.blocks:
        schedule_block(b, sequential=not cfg.sched)
    try:
        assign = allocate(c.blocks, c.loops)
    except RAFail as e:
        if e.vreg is not None:
            for b in c.blocks:
                if any(op.dst is e.vreg for bd in b.bundles for op in bd) and id(b) in c.block_owner:
                    lid = c.block_owner[id(b)]
                    if c.vec_u.get(lid, 1) > 1:
                        raise LoopPressure(lid, c.vec_u[lid]) from None
        raise
    return emit(c.blocks, assign)
