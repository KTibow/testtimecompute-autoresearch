"""Random KL programs that exercise language corners the workload generator does not (nested loops with min/max
bounds and steps, triangular nests, elif chains, short-circuit guards around out-of-bounds reads, conditional
expressions, clamped data-dependent indices, local arrays, every operator, augmented stores, scalars read before
their loop assigns them). Used by tests/test_kestrel_cc.py to check the starter and reference compilers."""

from __future__ import annotations

import random

BIN = ["+", "-", "*", "&", "|", "^", "<<", ">>", "<", "<=", ">", ">=", "==", "!=", "and", "or"]


class Gen:
    def __init__(self, seed: int):
        self.r = random.Random(seed)
        self.arrays: dict[str, tuple] = {}
        self.writable: list[str] = []
        self.scalars: list[str] = []
        self.lines: list[str] = []
        self.nest = 0          # loads currently being generated (index expressions may load at most once more)

    def leaf(self, loops: list[str]) -> str:
        r = self.r
        k = r.random()
        if k < 0.25 and loops:
            return r.choice(loops)
        if k < 0.4 and self.scalars:
            return r.choice(self.scalars)
        if k < 0.5 or self.nest >= 2:
            return str(r.choice([0, 1, 2, 3, 7, 31, 32, 255, 1000, 65536, 2147483647, 4294967295]))
        return self.load(loops)

    def index(self, dim: int, loops: list[str]) -> str:
        r = self.r
        k = r.random()
        if k < 0.5 and loops:
            v = r.choice(loops)
            return f"min({v}, {dim - 1})"
        if k < 0.75:
            return f"min(max({self.expr(loops, 1)}, 0), {dim - 1})"
        if (dim & (dim - 1)) == 0:
            return f"({self.expr(loops, 1)}) & {dim - 1}"
        return str(r.randrange(dim))

    def load(self, loops: list[str]) -> str:
        a = self.r.choice(list(self.arrays))
        dims = self.arrays[a]
        self.nest += 1
        try:
            return f"{a}[{', '.join(self.index(d, loops) for d in dims)}]"
        finally:
            self.nest -= 1

    def expr(self, loops: list[str], depth: int) -> str:
        r = self.r
        if depth <= 0 or r.random() < 0.25:
            return self.leaf(loops)
        k = r.random()
        if k < 0.55:
            return f"({self.expr(loops, depth - 1)} {r.choice(BIN)} {self.expr(loops, depth - 1)})"
        if k < 0.65:
            return f"{r.choice(['-', '~', 'not '])}({self.expr(loops, depth - 1)})"
        if k < 0.75:
            return f"{r.choice(['min', 'max'])}({self.expr(loops, depth - 1)}, {self.expr(loops, depth - 1)})"
        if k < 0.8:
            return f"abs({self.expr(loops, depth - 1)})"
        if k < 0.9 and loops:   # short-circuit guard around a possibly out-of-bounds read
            a = r.choice([n for n, d in self.arrays.items() if len(d) == 1] or list(self.arrays))
            dims = self.arrays[a]
            v = r.choice(loops)
            off = r.randint(-3, 3)
            idx = [f"{v} + {off}" if i == 0 else "0" for i in range(len(dims))]
            guard = f"{v} + {off} >= 0 and {v} + {off} < {dims[0]}"
            if r.random() < 0.5:
                return f"({a}[{', '.join(idx)}] if {guard} else {self.expr(loops, 0)})"
            return f"({guard} and {a}[{', '.join(idx)}] > 0)"
        return f"({self.expr(loops, depth - 1)} if {self.expr(loops, depth - 1)} else {self.expr(loops, depth - 1)})"

    def stmts(self, loops: list[str], bounds: dict, ind: str, depth: int, n: int) -> None:
        r = self.r
        for _ in range(n):
            k = r.random()
            if k < 0.3 and depth < 3:
                v = f"i{len(loops)}"
                lo = r.choice(["0", "1", "2"] + ([f"{loops[-1]}"] if loops else []) +
                              ([f"max(0, {loops[-1]} - 2)"] if loops else []))
                hi = r.choice(["5", "9", "13", "17"] + ([f"{loops[-1]} + 3", f"min({loops[-1]} + 4, 11)"]
                                                        if loops else []))
                step = r.choice([1, 1, 1, 2, 3])
                rng = f"range({lo}, {hi}" + (f", {step})" if step > 1 else ")")
                self.lines.append(f"{ind}for {v} in {rng}:")
                self.stmts(loops + [v], bounds, ind + "    ", depth + 1, r.randint(1, 3))
            elif k < 0.45 and depth < 4:
                self.lines.append(f"{ind}if {self.expr(loops, 2)}:")
                self.stmts(loops, bounds, ind + "    ", depth + 1, r.randint(1, 2))
                if r.random() < 0.4:
                    self.lines.append(f"{ind}elif {self.expr(loops, 1)}:")
                    self.stmts(loops, bounds, ind + "    ", depth + 1, 1)
                if r.random() < 0.5:
                    self.lines.append(f"{ind}else:")
                    self.stmts(loops, bounds, ind + "    ", depth + 1, 1)
            elif k < 0.7:
                a = r.choice(self.writable)
                dims = self.arrays[a]
                op = r.choice(["=", "=", "+=", "^=", "-=", "*="])
                self.lines.append(f"{ind}{a}[{', '.join(self.index(d, loops) for d in dims)}] {op} "
                                  f"{self.expr(loops, 2)}")
            else:
                if self.scalars and r.random() < 0.6:
                    x = r.choice(self.scalars)
                    op = r.choice(["=", "+=", "|=", "<<=", ">>="])
                else:
                    x = f"t{len(self.scalars)}"
                    op = "="
                rhs = self.expr(loops, 2)
                self.lines.append(f"{ind}{x} {op} {rhs}")
                if x not in self.scalars:
                    self.scalars.append(x)

    def program(self) -> str:
        r = self.r
        params = []
        for k in range(r.randint(1, 3)):
            dims = (r.choice([5, 8, 13, 16, 40]),) if r.random() < 0.6 else (r.choice([3, 4, 6]), r.choice([5, 8, 9]))
            name = f"a{k}"
            self.arrays[name] = dims
            rng = r.choice(["", ", lo=-9, hi=9", ", lo=0, hi=255"])
            params.append(f"{name}: In({', '.join(map(str, dims))}{rng})")
        for k in range(r.randint(1, 2)):
            dims = (r.choice([7, 8, 16, 33]),) if r.random() < 0.6 else (r.choice([4, 5]), r.choice([8, 11]))
            name = f"o{k}"
            self.arrays[name] = dims
            self.writable.append(name)
            params.append(f"{name}: Out({', '.join(map(str, dims))})")
        if r.random() < 0.6:
            params.append("p: Int(lo=-50, hi=50)")
            self.scalars.append("p")
        body_start = len(self.lines)
        if r.random() < 0.5:
            self.arrays["loc"] = (12,)
            self.writable.append("loc")
            self.lines.append("    loc = zeros(12)")
        self.stmts([], {}, "    ", 0, r.randint(3, 6))
        if len(self.lines) == body_start:
            self.lines.append("    pass")
        # make sure every Out array is touched at least once (not required, but more interesting)
        for o in [w for w in self.writable if w.startswith("o")]:
            dims = self.arrays[o]
            self.lines.append(f"    {o}[{', '.join('0' for _ in dims)}] += {self.expr([], 1)}")
        return "def kernel(" + ", ".join(params) + "):\n" + "\n".join(self.lines) + "\n"


def random_program(seed: int) -> str:
    # the Int parameter is a read-only scalar: never assign to it
    while True:
        g = Gen(seed)
        src = g.program()
        if "\n    p " not in src and " p +=" not in src and " p |=" not in src and " p <<=" not in src \
                and " p >>=" not in src and " p =" not in src:
            return src
        seed += 1_000_003
