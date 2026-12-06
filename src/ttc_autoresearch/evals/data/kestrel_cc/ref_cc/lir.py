"""Low-level IR for the reference compiler: virtual-register ops in basic blocks, a latency-driven list scheduler that
packs each block into VLIW bundles, a linear-scan register allocator over the scheduled program, and emission.

Ops carry virtual registers (VReg). A block is a straight-line op list with an optional terminating branch. Loops
are recorded as block ranges so the allocator can keep loop-carried / loop-invariant values alive across them.
"""

from __future__ import annotations

from kestrel.asm import OPS, UNIT_LIMITS


class RAFail(Exception):
    def __init__(self, msg: str, vreg=None):
        super().__init__(msg)
        self.vreg = vreg


class VReg:
    __slots__ = ("id", "cls", "fixed", "carried", "tag")
    _n = 0

    def __init__(self, cls: str, fixed: str | None = None, carried: bool = False, tag=None):
        VReg._n += 1
        self.id = VReg._n
        self.cls = cls            # "s" | "v"
        self.fixed = fixed        # physical register name if pre-coloured
        self.carried = carried    # may be live around a loop back edge (multi-def variable)
        self.tag = tag            # opaque owner info (e.g. which loop it belongs to) for error recovery

    def __repr__(self) -> str:
        return self.fixed or f"%{self.cls}{self.id}"


ZERO = VReg("s", fixed="s0")


class Mem:
    __slots__ = ("base", "off")

    def __init__(self, base: VReg, off: int):
        self.base, self.off = base, off


class Gat:
    __slots__ = ("base", "idx")

    def __init__(self, base: VReg, idx: VReg):
        self.base, self.idx = base, idx


class Op:
    __slots__ = ("mn", "args", "unit", "lat", "dst", "reads", "alias", "width", "is_store", "is_mem")

    def __init__(self, mn: str, args: list, alias=None):
        unit, lat, kinds, dst_i, reads_dst = OPS[mn]
        self.mn, self.args, self.unit, self.lat = mn, list(args), unit, lat
        self.dst = args[dst_i] if dst_i is not None else None
        reads = []
        for i, a in enumerate(args):
            if isinstance(a, VReg):
                if i != dst_i or reads_dst:
                    reads.append(a)
            elif isinstance(a, Mem):
                reads.append(a.base)
            elif isinstance(a, Gat):
                reads += [a.base, a.idx]
        self.reads = [r for r in reads if r is not ZERO]
        self.is_mem = unit == "M"
        self.is_store = mn in ("st", "vst", "vscatter")
        self.alias = alias
        self.width = 1 if mn in ("ld", "st") else (8 if mn in ("vld", "vst") else None)

    def text(self, phys) -> str:
        def f(a):
            if isinstance(a, VReg):
                return phys(a)
            if isinstance(a, Mem):
                o = a.off
                return f"[{phys(a.base)}{'+' if o >= 0 else '-'}{abs(o)}]"
            if isinstance(a, Gat):
                return f"[{phys(a.base)}+{phys(a.idx)}]"
            return str(a)
        return f"{self.mn} {', '.join(f(a) for a in self.args)}" if self.args else self.mn


class Block:
    __slots__ = ("label", "ops", "term", "bundles")

    def __init__(self, label: str | None = None):
        self.label = label
        self.ops: list[Op] = []
        self.term: Op | None = None
        self.bundles: list[list[Op]] = []


# ---------------------------------------------------------------------------------------------------------------
# scheduling
def schedule_block(b: Block, sequential: bool = False) -> None:
    ops = b.ops
    n = len(ops)
    succ: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    npred = [0] * n

    def edge(i: int, j: int, d: int) -> None:
        succ[i].append((j, d))
        npred[j] += 1

    last_w: dict[VReg, int] = {}
    readers: dict[VReg, list[int]] = {}
    version: dict[VReg, int] = {}
    mems: list[tuple[int, Op, VReg | None, int]] = []   # (index, op, base, base version)
    last_dma = -1
    since_dma = 0
    for j, op in enumerate(ops):
        for r in op.reads:
            if r in last_w:
                i = last_w[r]
                edge(i, j, max(1, ops[i].lat))
        d = op.dst
        if d is not None and d is not ZERO:
            if d in last_w:
                i = last_w[d]
                edge(i, j, max(1, ops[i].lat))
            for i in readers.get(d, ()):
                if i != j:
                    edge(i, j, 0)
        if op.unit == "D":
            if last_dma >= 0:
                edge(last_dma, j, 1)
            for i, _o, _b, _v in mems[since_dma:]:
                edge(i, j, 0)
            last_dma = j
            since_dma = len(mems)      # keep older memory ops: store->load ordering must survive the barrier
        elif op.is_mem:
            if last_dma >= 0:
                edge(last_dma, j, 0)
            a = op.args[1]
            base = a.base if isinstance(a, Mem) else None
            ver = version.get(base, 0) if base is not None else 0
            for i, o2, b2, v2 in mems:
                if not (op.is_store or o2.is_store):
                    continue
                if op.alias is not None and o2.alias is not None and op.alias != o2.alias:
                    continue
                if (base is not None and b2 is base and v2 == ver and op.width and o2.width
                        and (a.off + op.width <= o2.args[1].off or o2.args[1].off + o2.width <= a.off)):
                    continue
                edge(i, j, 1 if o2.is_store and not op.is_store else 0)
            mems.append((j, op, base, ver))
        if sequential and j > 0:
            edge(j - 1, j, 1)
        for r in op.reads:
            readers.setdefault(r, []).append(j)
        if d is not None and d is not ZERO:
            last_w[d] = j
            readers[d] = []
            version[d] = version.get(d, 0) + 1
    def place(i, op, cycle, usage, written, bundle):
        nonlocal done
        usage[op.unit] += 1
        if op.dst is not None:
            written.add(op.dst)
        bundle.append(op)
        placed_at[i] = cycle
        ready.remove(i)
        done += 1
        for r in set(op.reads):
            if remaining.get(r, 0):
                remaining[r] -= sum(1 for x in op.reads if x is r)
                if remaining[r] <= 0:
                    live[r.cls] -= 1
        if op.dst is not None and op.dst in nreads:
            live[op.dst.cls] += 1
        for j, dd in succ[i]:
            earliest[j] = max(earliest[j], cycle + dd)
            npred[j] -= 1
            if npred[j] == 0:
                ready.append(j)

    # priorities: longest latency path to the end of the block
    prio = [0] * n
    for i in range(n - 1, -1, -1):
        p = max(1, ops[i].lat)
        for j, d in succ[i]:
            p = max(p, d + prio[j])
        prio[i] = p
    # register pressure bookkeeping: block-local temporaries (one def, read later in this block)
    defined_here: dict[VReg, int] = {}
    nreads: dict[VReg, int] = {}
    live_in = {"s": set(), "v": set()}
    for i, op in enumerate(ops):
        for r in op.reads:
            if r in defined_here:
                nreads[r] = nreads.get(r, 0) + 1
            elif not r.fixed:
                live_in[r.cls].add(r)
        if op.dst is not None and op.dst is not ZERO:
            if op.dst.tag in ("tmp", "priv") and op.dst not in defined_here and op.dst not in live_in[op.dst.cls]:
                defined_here[op.dst] = i
    cap = {"s": max(4, 30 - len(live_in["s"])), "v": max(3, 16 - len(live_in["v"]))}
    chain_start = [op.dst is not None and not any(r in defined_here and defined_here[r] < i and r.cls == op.dst.cls
                                                  for r in op.reads) for i, op in enumerate(ops)]
    remaining = dict(nreads)
    live = {"s": 0, "v": 0}

    def kills(op) -> int:
        """Block-local values of the op's own register class whose last read is this op."""
        k = 0
        cls = op.dst.cls if op.dst is not None else None
        for r in set(op.reads):
            if r.cls == cls and remaining.get(r, 0) and remaining[r] == sum(1 for x in op.reads if x is r):
                k += 1
        return k

    earliest = [0] * n
    ready = [i for i in range(n) if npred[i] == 0]
    placed_at = [-1] * n
    bundles: list[list[Op]] = []
    cycle = 0
    done = 0
    while done < n:
        usage = {u: 0 for u in UNIT_LIMITS}
        written: set = set()
        bundle: list[Op] = []
        progress = True
        blocked = []
        while progress:
            progress = False
            cands = sorted((i for i in ready if earliest[i] <= cycle), key=lambda i: (-prio[i], i))
            for i in cands:
                op = ops[i]
                if usage[op.unit] >= UNIT_LIMITS[op.unit]:
                    continue
                if op.dst is not None and op.dst in written:
                    continue
                d = op.dst
                if d is not None and d in nreads:
                    k = kills(op)
                    room = cap[d.cls] - live[d.cls] + k
                    if room <= 0 or (chain_start[i] and room <= min(4, cap[d.cls] // 3)):
                        blocked.append(i)
                        continue
                place(i, op, cycle, usage, written, bundle)
                for j, dd in succ[i]:
                    if dd == 0 and npred[j] == 0 and earliest[j] <= cycle:
                        progress = True
            if not progress and not bundle and blocked and not any(earliest[i] > cycle for i in ready):
                # avoid deadlock: exceed the cap with the op that best helps values die
                i = min(blocked, key=lambda i: (-kills(ops[i]), -sum(1 for j, _d in succ[i] if npred[j] == 1),
                                                chain_start[i], -prio[i], i))
                place(i, ops[i], cycle, usage, written, bundle)
        bundles.append(bundle)
        cycle += 1
    if b.term is not None:
        t = len(bundles) - 1 if bundles else 0
        for r in b.term.reads:
            for i in range(n - 1, -1, -1):
                if ops[i].dst is r:
                    t = max(t, placed_at[i] + max(1, ops[i].lat))
                    break
        while len(bundles) <= t:
            bundles.append([])
        bundles[t].append(b.term)
    # drop empty bundles (the interlocks provide the same timing) but keep the branch bundle
    b.bundles = [bd for bd in bundles if bd]


def eliminate_dead(blocks: list[Block]) -> None:
    """Remove side-effect-free ops whose temporary result is never read."""
    while True:
        used = set()
        for b in blocks:
            for op in b.ops:
                used.update(op.reads)
            if b.term is not None:
                used.update(b.term.reads)
        removed = False
        for b in blocks:
            keep = []
            for op in b.ops:
                d = op.dst
                if d is not None and d.tag in ("tmp", "priv") and d not in used and op.unit in ("S", "V", "M") \
                        and not op.is_store:
                    removed = True
                    continue
                keep.append(op)
            b.ops = keep
        if not removed:
            return


# ---------------------------------------------------------------------------------------------------------------
# register allocation
PHYS = {"s": [f"s{i}" for i in range(1, 32)], "v": [f"v{i}" for i in range(16)]}


def allocate(blocks: list[Block], loops: list[tuple[int, int]], reserved: dict[str, set] | None = None) -> dict:
    """Linear scan over the scheduled program. loops: (first block, last block) index ranges.
    Returns {VReg: physical name}. Raises RAFail if a class runs out of registers."""
    pos = 0
    bstart, bend = [], []
    first: dict[VReg, float] = {}
    last: dict[VReg, float] = {}
    users: dict[VReg, list[int]] = {}
    defs: dict[VReg, list[int]] = {}
    for b in blocks:
        bstart.append(pos)
        for bundle in b.bundles:
            for op in bundle:
                for r in op.reads:
                    if r.fixed and r.fixed == "s0":
                        continue
                    first[r] = min(first.get(r, 1e18), pos + 0.5)
                    last[r] = max(last.get(r, -1e18), pos + 0.5)
                    users.setdefault(r, []).append(pos)
                d = op.dst
                if d is not None and d is not ZERO:
                    first[d] = min(first.get(d, 1e18), pos + 0.6)
                    last[d] = max(last.get(d, -1e18), pos + 0.6 + max(0, op.lat - 1))
                    defs.setdefault(d, []).append(pos)
            pos += 1
        bend.append(pos - 1)
    # loop extension: a value used inside a loop that is defined before it, or read in the loop before the loop
    # (re)defines it, must survive the whole loop (it is live around the back edge)
    lranges = [(bstart[a], bend[c]) for a, c in loops if bend[c] >= bstart[a]]
    changed = True
    while changed:
        changed = False
        for s, e in lranges:
            for r, us in users.items():
                if first[r] <= s and last[r] >= e + 0.9:
                    continue
                rin = [u for u in us if s <= u <= e]
                if not rin:
                    continue
                dd = defs.get(r, [])
                din = [x for x in dd if s <= x <= e]
                if any(x < s for x in dd) or not din or min(rin) + 0.5 < min(din) + 0.6:
                    first[r] = min(first[r], s)
                    last[r] = max(last[r], e + 0.9)
                    changed = True
    assign: dict[VReg, str] = {}
    ivs = sorted(first, key=lambda r: (first[r], r.id))
    free = {c: [p for p in PHYS[c] if p not in (reserved or {}).get(c, set())] for c in PHYS}
    fixed_busy: dict[str, float] = {}
    for r in ivs:
        if r.fixed:
            assign[r] = r.fixed
            fixed_busy[r.fixed] = max(fixed_busy.get(r.fixed, -1), last[r])
            if r.fixed in free[r.cls]:
                free[r.cls].remove(r.fixed)
    active = [(end, name) for name, end in fixed_busy.items()]   # (end, phys)
    for r in ivs:
        if r.fixed:
            continue
        st = first[r]
        keep = []
        for end, p in active:
            if end < st:
                free["s" if p.startswith("s") else "v"].append(p)
            else:
                keep.append((end, p))
        active = keep
        pool = free[r.cls]
        if not pool:
            raise RAFail(f"out of {r.cls} registers", r)
        p = pool.pop(0)
        assign[r] = p
        active.append((last[r], p))
    return assign


def emit(blocks: list[Block], assign: dict) -> str:
    def phys(r: VReg) -> str:
        if r.fixed:
            return r.fixed
        return assign[r]

    out = []
    for b in blocks:
        if b.label:
            out.append(f"{b.label}:")
        for bundle in b.bundles:
            out.append("    " + " | ".join(op.text(phys) for op in bundle))
    return "\n".join(out) + "\n"
