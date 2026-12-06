"""Straightforward KL -> Kestrel-8 code generator (the starter compiler).

Strategy (correct for every valid program, but slow):
  * every array (In, Out and local) gets its own region of the scratchpad (SPM); the In arrays are copied from DRAM
    with one DMA request each and the program waits for all of them before doing anything else;
  * the program body is translated statement by statement into scalar code, one operation per bundle;
  * scalar variables and loop variables live in registers while registers last, otherwise in SPM slots;
  * at the end every Out array is copied back to DRAM (the SPM starts zeroed, so elements the program never writes
    come out as 0, as the language requires).
"""

from __future__ import annotations

from kestrel.lang import Assign, Bin, Const, For, If, Load, Program, Sel, Store, Un, Var

N_TEMPS = 10


class CompileError(Exception):
    pass


class CodeGen:
    def __init__(self, prog: Program):
        self.prog = prog
        self.lines: list[str] = []
        self.nlabel = 0
        # --- scratchpad layout: every array gets an 8-aligned region
        self.spm: dict[str, int] = {}
        addr = 0
        for name, dims in prog.arrays().items():
            size = 1
            for d in dims:
                size *= d
            self.spm[name] = addr
            addr += (size + 7) // 8 * 8
        # --- registers: s0 = 0, s1..sP = parameters, then temporaries, then variables
        nparams = len(prog.params)
        self.param_reg = {p.name: k for k, p in enumerate(prog.params, 1)}
        first_temp = nparams + 1
        self.temps = [f"s{r}" for r in range(first_temp, first_temp + N_TEMPS)]
        self.free_temps = list(reversed(self.temps))
        self.var_regs = [f"s{r}" for r in range(first_temp + N_TEMPS, 32)]
        # variable homes: scalar variables, loop variables and each loop's (hidden) upper bound
        self.home: dict[str, str] = {}          # name -> register name, or "@<spm address>"
        names = [f"v:{v}" for v in prog.scalars]
        self._collect_loops(prog.body, names)
        for n in names:
            if n in self.home:
                continue
            if self.var_regs:
                self.home[n] = self.var_regs.pop(0)
            else:
                self.home[n] = f"@{addr}"
                addr += 1
        self.spill_base = (addr + 7) // 8 * 8
        self.spill_depth = 0
        if self.spill_base + 64 > 32768:
            raise CompileError("program does not fit in the scratchpad")

    def _collect_loops(self, stmts, names: list[str]) -> None:
        for s in stmts:
            if isinstance(s, For):
                for n in (f"l:{s.var}", f"h:{id(s)}"):
                    if n not in names:
                        names.append(n)
                self._collect_loops(s.body, names)
            elif isinstance(s, If):
                self._collect_loops(s.then, names)
                self._collect_loops(s.orelse, names)

    # ---- emission helpers
    def emit(self, text: str) -> None:
        self.lines.append("    " + text)

    def label(self) -> str:
        self.nlabel += 1
        return f"L{self.nlabel}"

    def place(self, lab: str) -> None:
        self.lines.append(f"{lab}:")

    def temp(self) -> str:
        if not self.free_temps:
            raise CompileError("expression too complex (out of temporaries)")
        return self.free_temps.pop()

    def free(self, r: str) -> None:
        if r in self.temps and r not in self.free_temps:
            self.free_temps.append(r)

    # ---- variables
    def read_home(self, key: str) -> str:
        """Register holding the variable (loads it into a temporary if it lives in the scratchpad)."""
        h = self.home[key]
        if not h.startswith("@"):
            return h
        t = self.temp()
        self.emit(f"ld {t}, [s0+{h[1:]}]")
        return t

    def write_home(self, key: str, src: str) -> None:
        h = self.home[key]
        if h.startswith("@"):
            self.emit(f"st {src}, [s0+{h[1:]}]")
        elif h != src:
            self.emit(f"mov {h}, {src}")

    # ---- expressions: return a register holding the value (a temporary, or a variable's home register)
    def expr(self, e) -> str:
        if isinstance(e, Const):
            t = self.temp()
            self.emit(f"li {t}, {e.value}")
            return t
        if isinstance(e, Var):
            if e.kind == "param":
                return f"s{self.param_reg[e.name]}"
            return self.read_home(("v:" if e.kind == "var" else "l:") + e.name)
        if isinstance(e, Load):
            a = self.address(e.array, e.idx)
            t = self.own(a)
            self.emit(f"ld {t}, [{a}+{self.spm[e.array]}]")
            return t
        if isinstance(e, Un):
            x = self.expr(e.a)
            a = self.own(x)
            if a != x:
                self.emit(f"mov {a}, {x}")
            if e.op == "-":
                self.emit(f"sub {a}, s0, {a}")
            elif e.op == "~":
                self.emit(f"xor {a}, {a}, -1")
            elif e.op == "not":
                self.emit(f"seq {a}, {a}, 0")
            else:  # abs(x) = max(x, -x)
                t = self.temp()
                self.emit(f"sub {t}, s0, {a}")
                self.emit(f"max {a}, {a}, {t}")
                self.free(t)
            return a
        if isinstance(e, Sel):
            return self.branchy(e)
        if isinstance(e, Bin) and e.op in ("and", "or"):
            return self.branchy(e)
        a = self.expr(e.a)
        a = self.spill_push(a)
        b = self.expr(e.b)
        a = self.spill_pop(a)
        d = self.own(a, b)
        op = e.op
        simple = {"+": "add", "-": "sub", "*": "mul", "&": "and", "|": "or", "^": "xor", "<<": "shl", ">>": "sra",
                  "min": "min", "max": "max", "<": "slt", "==": "seq", "!=": "sne"}
        if op in simple:
            self.emit(f"{simple[op]} {d}, {a}, {b}")
        elif op == ">":
            self.emit(f"slt {d}, {b}, {a}")
        elif op == "<=":                 # a <= b  ==  not (b < a)
            self.emit(f"slt {d}, {b}, {a}")
            self.emit(f"xor {d}, {d}, 1")
        elif op == ">=":                 # a >= b  ==  not (a < b)
            self.emit(f"slt {d}, {a}, {b}")
            self.emit(f"xor {d}, {d}, 1")
        else:
            raise CompileError(f"unknown operator {op}")
        for r in (a, b):
            if r != d:
                self.free(r)
        return d

    def own(self, a: str, b: str | None = None) -> str:
        """A temporary we may overwrite: a itself if it is a temporary, else a fresh one."""
        if a in self.temps:
            return a
        if b is not None and b in self.temps:
            return b
        return self.temp()

    def spill_push(self, r: str) -> str:
        if len(self.free_temps) >= 3 or r not in self.temps:
            return r
        addr = self.spill_base + self.spill_depth
        self.spill_depth += 1
        self.emit(f"st {r}, [s0+{addr}]")
        self.free(r)
        return f"@spill{addr}"

    def spill_pop(self, r: str) -> str:
        if not r.startswith("@spill"):
            return r
        self.spill_depth -= 1
        t = self.temp()
        self.emit(f"ld {t}, [s0+{r[6:]}]")
        return t

    def branchy(self, e) -> str:
        """`a if c else b`, `a and b`, `a or b`: only evaluate what the language says is evaluated."""
        d = self.temp()
        end = self.label()
        if isinstance(e, Sel):
            other = self.label()
            c = self.expr(e.cond)
            self.emit(f"bz {c}, {other}")
            self.free(c)
            v = self.expr(e.a)
            self.emit(f"mov {d}, {v}")
            self.free(v)
            self.emit(f"j {end}")
            self.place(other)
            v = self.expr(e.b)
            self.emit(f"mov {d}, {v}")
            self.free(v)
        else:
            a = self.expr(e.a)
            self.emit(f"sne {d}, {a}, 0")
            self.free(a)
            self.emit(f"{'bz' if e.op == 'and' else 'bnz'} {d}, {end}")
            b = self.expr(e.b)
            self.emit(f"sne {d}, {b}, 0")
            self.free(b)
        self.place(end)
        return d

    def address(self, arr: str, idx) -> str:
        """Register holding the row-major element index (the array's SPM base is added as an offset)."""
        dims = self.prog.array_dims(arr)
        r = self.expr(idx[0])
        if len(dims) == 2:
            t = self.own(r)
            self.emit(f"mul {t}, {r}, {dims[1]}")
            r = t
            r = self.spill_push(r)
            c = self.expr(idx[1])
            r = self.spill_pop(r)
            self.emit(f"add {r}, {r}, {c}")
            self.free(c)
        return r

    # ---- statements
    def stmts(self, ss) -> None:
        for s in ss:
            self.stmt(s)

    def stmt(self, s) -> None:
        if isinstance(s, Assign):
            v = self.expr(s.expr)
            self.write_home("v:" + s.name, v)
            self.free(v)
        elif isinstance(s, Store):
            v = self.expr(s.expr)
            v = self.spill_push(v)
            a = self.address(s.array, s.idx)
            v = self.spill_pop(v)
            self.emit(f"st {v}, [{a}+{self.spm[s.array]}]")
            self.free(a)
            self.free(v)
        elif isinstance(s, If):
            other, end = self.label(), self.label()
            c = self.expr(s.cond)
            self.emit(f"bz {c}, {other}")
            self.free(c)
            self.stmts(s.then)
            self.emit(f"j {end}")
            self.place(other)
            self.stmts(s.orelse)
            self.place(end)
        elif isinstance(s, For):
            top, end = self.label(), self.label()
            lo = self.expr(s.lo)
            self.write_home(f"l:{s.var}", lo)
            self.free(lo)
            hi = self.expr(s.hi)          # the bounds are evaluated once, when the loop starts
            self.write_home(f"h:{id(s)}", hi)
            self.free(hi)
            self.place(top)
            v = self.read_home(f"l:{s.var}")
            h = self.read_home(f"h:{id(s)}")
            c = self.temp()
            self.emit(f"slt {c}, {v}, {h}")
            self.free(v)
            self.free(h)
            self.emit(f"bz {c}, {end}")
            self.free(c)
            self.stmts(s.body)
            v = self.read_home(f"l:{s.var}")    # v += step
            self.emit(f"add {v}, {v}, {s.step}")
            self.write_home(f"l:{s.var}", v)
            self.free(v)
            self.emit(f"j {top}")
            self.place(end)
        else:
            raise CompileError(f"unknown statement {type(s).__name__}")

    # ---- whole program
    def program(self) -> str:
        p = self.prog
        self.lines.append("# compiled by the starter compiler (cc/codegen.py)")
        t = "s0"
        for prm in p.params:                       # copy every In array into its scratchpad region
            if prm.kind == "in":
                t = self.temps[0]
                self.emit(f"li {t}, {self.spm[prm.name]}")
                self.emit(f"dload {t}, s{self.param_reg[prm.name]}, {prm.size}, 0")
        self.emit("dwait 0")
        self.stmts(p.body)
        for prm in p.params:                       # copy every Out array back to DRAM
            if prm.kind == "out":
                t = self.temps[0]
                self.emit(f"li {t}, {self.spm[prm.name]}")
                self.emit(f"dstore s{self.param_reg[prm.name]}, {t}, {prm.size}, 1")
        self.emit("halt")
        return "\n".join(self.lines) + "\n"


def generate(prog: Program) -> str:
    return CodeGen(prog).program()
