"""Generate the spec_impl (Strata 1.2) conformance cases.

Deterministic: a fixed seed per feature area. Each case is a set of source files + an entry file; the expected
outcome (canonical JSON text or `error:CODE`) comes from the host reference implementation
(src/ttc_autoresearch/evals/data/spec_impl/strata_ref.py). Cases are split public/hidden 50/50 stratified by
(area, template). Cases on which the independent cross-check implementation disagrees with the reference are
dropped (see scripts/crosscheck_spec_impl.py, which writes data/spec_impl/crosscheck_drop.json).

Usage: uv run python scripts/gen_spec_impl_cases.py
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import random
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "src" / "ttc_autoresearch" / "evals" / "data" / "spec_impl"


def load_ref():
    spec = importlib.util.spec_from_file_location("strata_ref", DATA / "strata_ref.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["strata_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ helpers
NAMES = ["app", "svc", "db", "cache", "web", "api", "worker", "queue", "auth", "billing", "gateway", "search"]
KEYS = ["host", "port", "replicas", "timeout", "retries", "name", "region", "tags", "enabled", "pool_size", "limit",
        "mode", "level", "owner", "weight"]
WORDS = ["alpha", "beta", "prod", "dev", "eu-west", "us-east", "blue", "green", "v2", "edge", "core", "main"]
ODD_STRS = ["", " ", "a b", "Ünïcødé", "日本", "tab\there", "x\"y", "back\\slash", "😀", "a,b,,c", "  pad  ", "MiXeD",
            "straße", "ß", "line\nbreak", "${not}", "50%", "a.b.c"]


def q(s: str) -> str:
    """Render a Python string as a Strata regular string literal."""
    out = []
    for c in s:
        if c == '"':
            out.append('\\"')
        elif c == "\\":
            out.append("\\\\")
        elif c == "\n":
            out.append("\\n")
        elif c == "\t":
            out.append("\\t")
        elif c == "\r":
            out.append("\\r")
        elif c == "$":
            out.append("\\$")
        elif ord(c) < 0x20 or ord(c) == 0x7F:
            out.append("\\u{%x}" % ord(c))
        else:
            out.append(c)
    return '"' + "".join(out) + '"'


class Gen:
    def __init__(self, seed: int):
        self.R = random.Random(seed)

    def c(self, xs):
        return self.R.choice(xs)

    def p(self, prob):
        return self.R.random() < prob

    def ri(self, a, b):
        return self.R.randint(a, b)

    # ---- literal sources
    def int_src(self, n=None):
        n = self.ri(-60, 300) if n is None else n
        if n < 0:
            return "-" + self.int_src(-n)
        form = self.R.random()
        if form < 0.6 or n == 0:
            return str(n)
        if form < 0.7:
            return hex(n)
        if form < 0.8:
            return "0o" + format(n, "o")
        if form < 0.85:
            return bin(n)
        s = str(n)
        if len(s) > 1:
            k = self.ri(1, len(s) - 1)
            return s[:k] + "_" + s[k:]
        return s

    def dec_src(self):
        r = self.R.random()
        if r < 0.5:
            return f"{self.ri(-20, 99)}.{self.c(['0', '5', '25', '50', '125', '1', '75', '05', '333', '10'])}"
        if r < 0.7:
            return self.c(["1e3", "2.5e-2", "1E2", "0.1", "0.2", "3.0", "100.00", "1e0", "4.5e1", "0.000_1"])
        return f"{self.ri(0, 9)}.{self.ri(0, 999):03d}"

    def dur_src(self):
        r = self.R.random()
        if r < 0.4:
            return f"{self.c([1, 2, 5, 10, 15, 30, 45, 90, 100, 250, 1500])}{self.c(['ms', 's', 'm', 'h', 'd'])}"
        if r < 0.8:
            units = sorted(self.R.sample(["w", "d", "h", "m", "s", "ms"], self.ri(2, 3)),
                           key=["w", "d", "h", "m", "s", "ms"].index)
            return "".join(f"{self.ri(1, 59)}{u}" for u in units)
        return self.c(["1.5h", "0.5s", "2.25m", "1.5d", "0.001s", "1w"])

    def size_src(self):
        u = self.c(["B", "KB", "MB", "GB", "KiB", "MiB", "GiB"])
        n = self.c([1, 2, 4, 8, 16, 100, 512, 1000, 1024, 3])
        if u != "B" and self.p(0.2):
            return f"{n}.5{u}"
        return f"{n}{u}"

    def str_src(self):
        r = self.R.random()
        if r < 0.5:
            return q(self.c(WORDS))
        if r < 0.75:
            return q(self.c(ODD_STRS))
        if r < 0.9:
            return "'" + self.c(WORDS + ["C:\\tmp", "it''s", "${x}", "100%"]) + "'"
        return q(self.c(WORDS) + "-" + str(self.ri(0, 99)))

    def scalar_src(self):
        return self.c([self.int_src, self.dec_src, self.dur_src, self.size_src, self.str_src,
                       lambda: self.c(["true", "false", "null"])])()

    def value_src(self, depth=2):
        r = self.R.random()
        if depth <= 0 or r < 0.55:
            return self.scalar_src()
        if r < 0.8:
            n = self.ri(0, 4)
            return "[" + ", ".join(self.value_src(depth - 1) for _ in range(n)) + "]"
        n = self.ri(0, 3)
        ks = self.R.sample(KEYS, n)
        return "{" + ", ".join(f"{k} = {self.value_src(depth - 1)}" for k in ks) + "}"

    def list_src(self, kind="int", n=None):
        n = self.ri(0, 6) if n is None else n
        f = {"int": lambda: str(self.ri(-5, 30)), "str": lambda: q(self.c(WORDS)), "mixed": self.scalar_src,
             "dec": self.dec_src, "dur": self.dur_src}[kind]
        return "[" + ", ".join(f() for _ in range(n)) + "]"


def prog(*lines) -> str:
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ areas
def area_lexical(g: Gen):
    out = []
    fixed = [
        "a = 1 # trailing\n// whole line\nb = /* inline */ 2\n/* multi\nline */ c = 3\n",
        "a = \"# not a comment\"\nb = '// nor this'\nc = \"/* or this */\"\n",
        "a = 1 /* unterminated\nb = 2\n",
        "a = 1 /* a /* nested */ b = 2 */\n",
        "x = 10\ny = x//2\n",
        "x = 10\ny = x / 2\n",
        "x = 10\ny = x/*2*/+1\n",
        "a = 1, b = 2; c = 3,\n",
        "a = 1,, b = 2\n",
        ", a = 1\n",
        "a = 1;\n;\n",
        "a = 1 b = 2 c = [1, 2] d = {x = 1 y = 2}\n",
        "a = [1 2]\n",
        "a = [1, 2,]\nb = [,]\n",
        "a = [1, 2,]\nb = []\n",
        "max-conns = 5\nx = max-conns - 1\n",
        "max-conns = 5\nx = max-conns-1\n",
        "a = 3\nb = 1\nc = a -b\nd = a- b\ne = a - -b\n",
        "a-1 = 7\nb = a-1\n",
        "x = 4\ny = x--1\n",
        "x-y-z = 1\nw = x-y-z * 2\n",
        "_private-key = 1\nvisible = _private-key + 1\n",
        "\"if\" = 1\n\"for\" = 2\nx = root[\"if\"] + root.for\n",
        "if = 1\n",
        "cfg { default = 1, \"then\" = 2 }\nx = cfg.default + cfg.then\n",
        "a.if = 1\na.else = 2\n",
        "true = 1\n",
        "as = 1\nany = 2\nint = 3\nlist = [as, any, int]\n",
        "x = 1 & 2\n",
        "x = !true\n",
        "x = 1 ^ 2\n",
        "x = é\n",
        "@foo \"x.sta\"\n",
        "x = 1\n@ include \"x.sta\"\n",
        "a = 1\r\nb = \"x\"\r\nc = a + 1\r\n",
        "a\t=\t1\tb=2\n",
        "\"key with spaces\" = 1\n\"a.b\" = 2\nx = root[\"key with spaces\"] + root[\"a.b\"]\n",
        "'raw key' = 1\nx.'y z' = 2\n",
        "a.\"b.c\".d = 1\ne = a[\"b.c\"].d\n",
        "\"\" = 1\nx = root[\"\"]\n",
        "x?=1\n",
        "x = 1\ny = x==1\n",
        "a = 1\na?=2\nb+=[1]\nb+=[2]\n",
        "a = 1 ;b = 2;c = 3\n",
        "x = 1\n/* c1 */ /* c2 */ # c3\n// c4\ny = 2 # end",
        "x = 1 # comment at EOF without newline",
        "x = \"unterminated\n",
        "x = 1\ny = 2\n}",
        "x = (1\n",
        "x = 1)\n",
        "x =\n",
        "= 1\n",
        "x 1\n",
        "a = 1\nb = a.\n",
        "a = {b = 1}\nc = a . b\n",
        "x = [1, 2]\ny = x [0]\n",
        "x = len (\"abc\")\n",
        "a = 1 /\n 2\n",
        "a = 1\nb = a\n+ 1\n",
        "a = [1]\nb = a\n[0]\n",
    ]
    for src in fixed:
        out.append(("fixed", src))
    for _ in range(70):
        # random statement soup with comments/separators
        n = g.ri(2, 5)
        parts = []
        for i in range(n):
            k = g.c(KEYS) + (str(i) if g.p(0.5) else "") + g.c(["", "-x", "_y"])
            parts.append(f"{k} = {g.value_src(1)}")
        seps = []
        src = ""
        for i, st in enumerate(parts):
            src += st
            r = g.R.random()
            if r < 0.3:
                src += ", "
            elif r < 0.5:
                src += "; "
            elif r < 0.6:
                src += " # note\n"
            elif r < 0.7:
                src += " /* c */ "
            elif r < 0.75:
                src += ",, "
            elif r < 0.8:
                src += " // x\n"
            else:
                src += "\n"
            seps.append(r)
        out.append(("soup", src + "\n"))
    for _ in range(25):
        a, b = g.ri(1, 9), g.ri(1, 9)
        nm = g.c(["max", "min", "pool", "retry", "x"]) + "-" + g.c(["size", "conns", "1", "a", "b2"])
        form = g.c([f"{nm} - {b}", f"{nm}-{b}", f"{nm} -{b}", f"-{nm}", f"{nm}--{b}", f"({nm})-{b}"])
        out.append(("hyphen", prog(f"{nm} = {a}", f"r = {form}")))
    return out


def area_numbers(g: Gen):
    out = []
    bad = ["007", "1__0", "1_", "0x", "0X1F", "1.", ".5", "1e", "0b2", "0o8", "1_.5", "1._5", "12ab", "0x1G",
           "1.2.3", "0x_1", "1e5x", "00", "0.5.", "1e+", "08.5", "5_000_", "0b", "1E2_0"]
    good = ["0", "0x1f", "0xFF_FF", "0o777", "0b1010_1010", "1_000_000", "0.5", "10.25", "1e3", "1E-3", "2.5e+2",
            "0.000_001", "123_456.789_1", "1e0", "0e5", "9.000"]
    for s in bad:
        out.append(("bad_literal", prog("ok = 1", f"x = {s}")))
    for s in good:
        out.append(("good_literal", prog(f"x = {s}", "t = type_of(x)")))
    for _ in range(90):
        out.append(("arith", prog(f"x = {num_expr(g, g.ri(1, 3))}")))
    for _ in range(40):
        a = g.c([g.int_src(), g.dec_src(), str(g.ri(-20, 20))])
        b = g.c([g.int_src(), g.dec_src(), str(g.ri(-9, 9)), "0", "0.0"])
        op = g.c(["/", "%", "/", "%", "*", "-"])
        out.append(("divmod", prog(f"a = {a}", f"b = {b}", f"r = a {op} b", "t = type_of(r)")))
    canon = ["1.000", "-0.0", "0.0", "1e-7", "123456789.123456789", "1e20", "0.1 + 0.2", "1.5 - 1.5", "-1.50",
             "2.50 * 4", "1 / 8.0", "10 / 4.0", "1 / 7.0", "2 / 3.0", "-2 / 3.0", "0.5 * 0.5 * 0.5",
             "100.0 / 3", "1e2 + 1", "5 % 3.0", "-5 % 3.0", "5.5 % -2", "-0.0 * 3", "1.0 == 1", "3 - 3.0",
             "0.000000000001 / 2", "0.0000000000015 / 1", "0.0000000000025 / 1.0", "7 / 2.0", "1e1", "12e-1"]
    for e in canon:
        out.append(("canonical", prog(f"x = {e}")))
    return out


def num_expr(g: Gen, d: int) -> str:
    if d <= 0:
        r = g.R.random()
        if r < 0.55:
            return str(g.ri(-12, 40))
        if r < 0.85:
            return g.dec_src()
        return g.c(["0", "1", "2", "0.5", "-3"])
    r = g.R.random()
    if r < 0.65:
        op = g.c(["+", "-", "*", "/", "%", "+", "*"])
        a, b = num_expr(g, d - 1), num_expr(g, d - 1)
        if g.p(0.3):
            return f"({a} {op} {b})"
        return f"{a} {op} {b}"
    if r < 0.75:
        return f"-{num_expr(g, d - 1)}"
    if r < 0.9:
        f = g.c(["abs", "floor", "ceil", "round", "int", "decimal"])
        return f"{f}({num_expr(g, d - 1)})"
    return f"round({num_expr(g, d - 1)}, {g.ri(-2, 3)})"


def area_strings(g: Gen):
    out = []
    fixed = [
        r'a = "q\"uote" b = "back\\slash" c = "tab\tnl\ncr\r" d = "\$5"',
        r'a = "\'"',
        r'a = "\/"',
        r'a = "\b"',
        r'a = "\u0041"',
        r'a = "\u{41}\u{e9}\u{1F600}\u{0}"',
        r'a = "\u{110000}"',
        r'a = "\u{D800}"',
        r'a = "\u{1234567}"',
        r'a = "\u{}"',
        r'a = "\u{12"',
        r'a = "\x41"',
        'a = "line\nbreak"',
        "a = 'raw\nline'",
        r"a = 'C:\new\table' b = 'it''s' c = '''' d = ''",
        r"a = 'unterminated",
        r'x = 1 a = "${x}${x}" b = "$${x}" c = "\${x}" d = "$x" e = "${ x + 1 }" f = "$"',
        'x = 1\na = "${}"',
        'x = 1\na = "${ x\n}"',
        'x = 1\na = "${ x # c }"',
        'x = 1\na = "${ x /* c */ }"',
        'a = "${ "inner ${ "deep" }" }"',
        'a = "${ {k = "v"}.k }-${ [1, 2][1] }"',
        'a = "${ {k = "}"}.k }"',
        'a = "${ \'}\' }"',
        'a = "${[1]}"',
        'a = "${ {} }"',
        'a = "${null}|${true}|${1.50}|${-0.0}|${1h30m}|${0s}|${2048B}|${1500B}|${1000000B}"',
        'a = "${ 1 + }"',
        'a = "x" + 1',
        'a = "x" * 3\nb = 2 * "ab"\nc = "x" * 0',
        'a = "x" * -1',
        'a = "abc" < "abd"\nb = "B" < "a"\nc = "é" > "z"\nd = "" < "a"',
        'k = "x"\n"${k}" = 1',
        'x = "a" "b"',
    ]
    for s in fixed:
        out.append(("fixed", s + "\n"))
    ml = [
        'x = """\n    a\n      b\n    c\n    """\n',
        'x = """\n    a\n\n    b\n    """\n',
        'x = """\n    a\n  \t \n    b\n    """\n',
        'x = """\n    a\n   b\n    """\n',
        'x = """ \n    a\n    """\n',
        'x = """a\n    """\n',
        'x = """\n  """\n',
        'x = """\n\n"""\n',
        'x = """\n    no close\n',
        'x = """\n\ta\n\t\tb\n\t"""\n',
        'x = """\n    a\n\t"""\n',
        'x = """\n    "quoted" and \\"escaped\\"\n    """\n',
        'x = """\n    a \\n b ${1 + 1} \\${raw}\n    """\n',
        'x = """\n    ${ 1 +\n    2 }\n    """\n',
        'x = """\n    a\n    """ + "!"\n',
        'x = """\n    a\n    """ y = 2\n',
        'x = """\nflush\n  indented\n"""\n',
        'x = """\n    a """ b\n    """\n',
        'x = """"""\n',
        'x = ""\ny = """\n  q\n  """\n',
        'x = """\n    trailing   \n    """\n',
        'x = """\n    \\q\n    """\n',
    ]
    for s in ml:
        out.append(("multiline", s))
    for _ in range(45):
        ind = g.c(["  ", "    ", "\t", "", "      "])
        lines = []
        for _ in range(g.ri(1, 4)):
            r = g.R.random()
            if r < 0.15:
                lines.append(g.c(["", "  "]))
            else:
                extra = g.c(["", "", "  ", "    "])
                txt = g.c(WORDS + ["key = val", "\"q\"", "a\\tb", "${n}", "${n * 2}", "50%", "x}y"])
                lines.append(ind + extra + txt)
        if g.p(0.1):
            lines.append(ind[:-1] + "bad" if ind else " x")
        src = "n = 21\nx = \"\"\"\n" + "\n".join(lines) + "\n" + ind + "\"\"\"\n"
        out.append(("multiline_rand", src))
    for _ in range(60):
        parts = []
        for _ in range(g.ri(1, 4)):
            r = g.R.random()
            if r < 0.3:
                parts.append(g.c(WORDS + [" ", ":", "/", "-"]))
            elif r < 0.5:
                parts.append("${" + g.c(["n", "d", "s", "f", "b", "z", "sz"]) + "}")
            elif r < 0.6:
                parts.append("${" + g.c(["n + 1", "d * 2", "s + \"!\"", "upper(s)", "l[0]", "m.k", "l", "m",
                                         "if b then 1 else 2", "n > 1", "{x = n}.x"]) + "}")
            elif r < 0.75:
                parts.append(g.c(["\\n", "\\t", "\\\"", "\\\\", "\\$", "\\u{263A}", "$", "$$", "\\${n}"]))
            else:
                parts.append(g.c(["é", "日本", "😀", "{", "}", "'"]))
        src = prog("n = 7", "d = 2.50", "s = \"str\"", "f = 90s", "b = true", "z = null", "sz = 1536B",
                   "l = [1, 2]", "m = {k = \"v\"}", "out = \"" + "".join(parts) + "\"")
        out.append(("interp", src))
    for _ in range(25):
        s = "".join(g.c(["a", "\\u{1}", "\\u{1f}", "\\u{7f}", "\\u{80}", "\\u{2028}", "\\u{8}", "\\u{c}", "\"", "\\\\",
                         "\\t", "/", "\\u{feff}", "\\u{10FFFF}"]) for _ in range(g.ri(1, 6)))
        k = g.c(["k", "\"we\\\"ird\"", "\"tab\\tkey\"", "\"é\"", "\"\\u{1}\""])
        out.append(("export_escape", f"{k} = \"{s}\"\n"))
    return out


def area_units(g: Gen):
    out = []
    bad = ["1h30", "30m1h", "1m1m", "0.5ms", "1.5ms", "1e3s", "1hr", "1H", "5min", "1h 30m", "1kb", "1Kib", "1.5B",
           "1.0001KB", "2KiB3B", "1h30mx", "0x10s", "1_h", "1h_30m", "1.h", "01s", "1s500", "1w2w", "1ms1s"]
    good = ["1w2d", "1d", "36h", "90m", "1.5s", "0.25s", "2d4h30m15s500ms", "0ms", "0s", "1_000ms", "0.001s",
            "1.5KiB", "0.5MiB", "2GB", "1TiB", "0B", "1_024B", "0.001KB", "3.5GiB", "1.25KiB"]
    for s in bad:
        out.append(("bad_literal", prog("ok = 1s", f"x = {s}")))
    for s in good:
        out.append(("good_literal", prog(f"x = {s}", "s = string(x)", "t = type_of(x)")))
    for _ in range(55):
        a, b = g.dur_src(), g.dur_src()
        e = g.c([f"{a} + {b}", f"{a} - {b}", f"{a} * {g.ri(-3, 5)}", f"{g.ri(1, 4)} * {a}", f"{a} * {g.dec_src()}",
                 f"{a} / {g.c([2, 3, 7, 0, 4])}", f"{a} / {g.dec_src()}", f"{a} / {b}", f"-{a}", f"{a} < {b}",
                 f"{a} == {b}", f"{a} % {b}", f"{a} + {g.ri(1, 9)}", f"abs(-{a})", f"max({a}, {b})",
                 f"sum([{a}, {b}])", f"{a} - {b} - {b}", f"({a} - {b}) * 2.5", f"{a} >= {b}"])
        out.append(("dur_arith", prog(f"x = {e}", "s = string(x)")))
    for _ in range(55):
        a, b = g.size_src(), g.size_src()
        e = g.c([f"{a} + {b}", f"{a} - {b}", f"{a} * {g.ri(0, 5)}", f"{a} * {g.dec_src()}", f"{a} / {g.ri(0, 7)}",
                 f"{a} / {b}", f"-{a}", f"-0B", f"{a} < {b}", f"{a} == {b}", f"{a} + 1", f"{a} * -1",
                 f"{a} / 2.5", f"sum([{a}, {b}])", f"min([{a}, {b}])", f"int({a})", f"{a} % 2"])
        out.append(("size_arith", prog(f"x = {e}", "s = string(x)")))
    for _ in range(35):
        ms = g.c([0, 1, 999, 1000, 60000, 3600000, 86400000, 604800000, g.ri(0, 10 ** 9), -g.ri(1, 10 ** 8)])
        b = g.c([0, 1, 1000, 1024, 1536, 2048, 10 ** 6, 1024 ** 2, 1000 * 1024, 3 * 1024 ** 3, 10 ** 12,
                 1024 ** 4, 5 * 10 ** 9, g.ri(0, 10 ** 7)])
        out.append(("canonical", prog(f"d = duration({ms})", f"z = size({b})", "ds = string(d)", "zs = string(z)")))
    convs = ["duration(\"1h30m\")", "duration(\"-90s\")", "duration(\"90\")", "duration(\" 1h\")", "duration(\"1H\")",
             "duration(\"-\")", "duration(1500)", "duration(-1)", "duration(1.5)", "duration(\"1.5h\")",
             "duration(\"1h-30m\")", "duration(\"0.5ms\")", "size(\"1.5KiB\")", "size(\"-1KiB\")", "size(-1)",
             "size(1536)", "size(\"1 KiB\")", "size(\"1h\")", "size(1h)", "duration(2KiB)", "size(\"0B\")",
             "duration(\"2w\")", "size(\"1e3B\")", "int(1h)", "int(1KiB)", "decimal(1h)", "duration(null)",
             "size(\"10\")", "duration(\"1_000ms\")", "size(true)"]
    for e in convs:
        out.append(("convert", prog(f"x = {e}")))
    return out


def area_structure(g: Gen):
    out = []
    fixed = [
        "a { x = 1 }\na { y = 2 }\na.z = 3\n",
        "a { x = 1 }\na = { y = 2 }\n",
        "a = { y = 2 }\na { x = 1 }\n",
        "a = 1\na { x = 1 }\n",
        "a = [1]\na.x = 1\n",
        "a = null\na.x = 1\n",
        "a = 1\nb = 2\na = 3\n",
        "a = 1\nb = 2\ndelete a\na = 3\n",
        "delete nothing\nx = 1\n",
        "delete x.y.z\nw = 1\n",
        "a { b = 1 }\ndelete a.b\n",
        "a { b = 1 }\ndelete a\na.c = 2\n",
        "a = 5\na ?= 6\nb ?= 7\nb ?= 8\n",
        "a = [1]\na += [2]\na += [3]\n",
        "a += \"x\"\na += \"y\"\n",
        "a = 1\na += 2\na += 3.5\n",
        "a = {x = 1}\na += {y = 2}\na.z = 3\n",
        "a = {x = 1}\na += {x = 2}\n",
        "a { x = 1 }\na += {y = 2}\na { z = 3 }\n",
        "a = 1\na += \"x\"\n",
        "a = 1h\na += 30m\n",
        "a = [1]\ndelete a\na += [2]\n",
        "base = {p = 1, q = {r = 2, s = 3}}\nc = base\nc.q.r = 20\nc.q.t = 4\n",
        "base = {p = 1, q = {r = 2, s = 3}}\nc = base\ndelete c.q.s\nc.p ?= 9\nc.new ?= 9\n",
        "base = {p = 1, q = 5}\nc = base\nc.q.r = 1\n",
        "base = {tags = [\"a\"]}\nc = base\nc.tags += [\"b\"]\nc.extra += [\"z\"]\n",
        "base = {p = 1}\nc = base\nc.p = 2\nbase.p = 3\n",
        "m = merge({a = 1}, {b = 2})\nm.c = 3\ndelete m.a\n",
        "m = merge({a = 1}, {b = 2})\ndelete m.zz.y\n",
        "a = {x = 1, y = 2}\nb = a\nb.x = 10\nc = b\nc.y = 20\n",
        "x = {a = {b = {c = 1}}}\nx.a.b.d = 2\nx.a.e = 3\n",
        "x = ({a = 1})\nx.b = 2\n",
        "x = if true then {a = 1} else {a = 2}\nx.b = 2\n",
        "k = {a = 1}\nk = {b = 2}\nk.c = 3\n",
        "k.a.b = 1\nk.a = 2\n",
        "k.a = 2\nk.a.b = 1\n",
        "k { a { b { c = 1 } } }\nk.a.b.d = 2\nk.a { e = 3 }\n",
        "k { x = 1 }\nk.x { y = 1 }\n",
        "a = 1\nb { c = 2 }\na = 3\nd = 4\ndelete b\nb = 5\n",
        "z = 1\na = 2\nm = 3\n_h = 4\nb = 5\n",
        "x { _h = 1, v = _h + 1 }\n",
        "x = {_h = 1, v = 2}\ny = keys(x)\nz = len(x)\n",
        "a ?= {x = 1}\na.y = 2\n",
        "a ?= {x = 1, y = a.x}\n",
        "a += {x = 1, y = a.x}\n",
        "a = {x = 1, y = a.x}\n",
        "a = {}\na.b = 1\n",
        "a { }\nb = {}\nc = [{}]\n",
        "a.b.c = 1\na.b.c += 1\na.b.c += 1\n",
        "a.\"x y\".z = 1\na[\"x y\"].w = 2\n",
        "delete a.b\na.c = 1\n",
        "a = [1, 2]\na ?= [3]\na += a\n",
        "a = 1\na += a\n",
        "l = [1]\nl += l\n",
    ]
    for s in fixed:
        out.append(("fixed", s))
    # random operation sequences on a small set of keys
    for _ in range(110):
        keys = g.R.sample(["a", "b", "c"], 2)
        subs = ["x", "y", "z"]
        lines = []
        for _ in range(g.ri(3, 7)):
            k = g.c(keys)
            s = g.c(subs)
            r = g.R.random()
            if r < 0.17:
                lines.append(f"{k} = {g.c(['1', '[1]', '{x = 1}', '{y = 2, x = 3}', 'merge({z = 1}, {x = 2})', '\"s\"'])}")
            elif r < 0.32:
                lines.append(f"{k}.{s} = {g.ri(0, 9)}")
            elif r < 0.45:
                lines.append(f"{k} {{ {s} = {g.ri(0, 9)} }}")
            elif r < 0.55:
                lines.append(f"delete {k}" + (f".{s}" if g.p(0.6) else ""))
            elif r < 0.68:
                lines.append(f"{k}.{s} += {g.c(['1', '[1]', '\"t\"'])}")
            elif r < 0.76:
                lines.append(f"{k} += {g.c(['{w = 1}', '[2]', '1'])}")
            elif r < 0.88:
                lines.append(f"{k}.{s} ?= {g.ri(0, 9)}")
            elif r < 0.94:
                lines.append(f"{k} ?= {g.c(['{x = 5}', '7'])}")
            else:
                other = g.c([kk for kk in keys if kk != k])
                lines.append(f"{k} = {other}")
        out.append(("opseq", prog(*lines)))
    return out


def area_scoping(g: Gen):
    out = []
    fixed = [
        "let a = 1\nlet a = 2\nx = a\n",
        "let a = 1\nx = a\ny { let a = 2, v = a }\nz = a\n",
        "x = y\nlet y = 5\n",
        "let port = 1\nport = port + 1\n",
        "a = 1\nb { a = 2, c = a }\nd = a\n",
        "a = 1\nb { c = a, a = 2 }\n",
        "b { c = root.a }\na = 1\nb.a = 2\n",
        "srv { host = \"h\", url = \"${host}:${port}\" }\nsrv.port = 80\nport = 1\n",
        "srv.url = \"${host}\"\nsrv.host = \"in\"\nhost = \"out\"\n",
        "base = {host = \"a\"}\ncopy = base\ncopy { url = host }\n",
        "base = {host = \"a\"}\ncopy = base\ncopy { url = copy.host }\n",
        "base = {host = \"a\"}\ncopy = base\ncopy { url = root.copy.host }\n",
        "x = undefined_name\n",
        "x = [for i in [1, 2]: i]\ny = i\n",
        "a { p = 1; q = a.p }\n",
        "a { p = 1; q = len(a) }\n",
        "a { p = 1; q = keys(a) }\n",
        "a { p = 1 }\nb = a\na.q = len(b)\n",
        "a = {p = 1, q = a.p}\n",
        "a = ({p = 1, q = a.p})\n",
        "let a = {p = 1, q = 2}\nb = a.q\n",
        "a = b\nb = c\nc = a\n",
        "a = b\nb = 1\n",
        "let x = x + 1\ny = x\n",
        "let x = y\nlet y = x\nz = 1\n",
        "let x = y\nlet y = x\nz = x\n",
        "_a = _b\n_b = _a\nz = 1\n",
        "a { b { c = d } }\nd = 1\n",
        "a { b { c = d }, d = 2 }\nd = 1\n",
        "a { b { d = 3, c = d }, d = 2 }\n",
        "a.b.c = d\na.d = 5\nd = 1\n",
        "a.b.c = d\na.b.d = 5\nd = 1\n",
        "a { let d = 7\n b.c = d }\n",
        "a { let d = 7 }\na { c = d }\n",
        "x = root.y\ny = 2\n",
        "x = root\n",
        "x { y = root.x.z, z = 1 }\n",
        "x { y = (root.x).z, z = 1 }\n",
        "x { y = root[\"x\"][\"z\"], z = 1 }\n",
        "x { y = x?.z, z = 1 }\n",
        "x { y = x?.nope, z = 1 }\n",
        "x { y = x.nope, z = 1 }\n",
        "x { y = x[1], z = 1 }\n",
        "x { z = 1 }\ndelete x.z\ny = x.z\n",
        "x { z = 1 }\ndelete x.z\ny = x?.z\n",
        "m = merge({a = 1}, {})\nm.b = 2\nr = m.a + m.b\n",
        "m = merge({a = 1}, {})\nm.b = 2\nr = m.c\n",
        "m = merge({a = 1}, {})\ndelete m.a\nr = m.a\n",
        "len = 3\nx = len\ny = len([1])\n",
        "x = nope(1)\n",
        "x = nope(1 / 0)\n",
        "x = len(1 / 0, 2)\n",
        "x = len(1, 2 / 0)\n",
        "x = [1, 2]\ny = x.len()\n",
        "a = 1\nb = (a)(2)\n",
        "let f = 1\nx = f\nx2 = {let f = 2, g = f}.g\n",
        "x = {a = 1, b = {c = a}}\n",
        "x = {a = 1, b = {a = 2, c = a}}\n",
        "x = [for a in [1]: {a = 2, b = a}]\n",
        "a = 10\nx = [for a in [1]: a]\n",
        "x = [for x in [1, 2]: x]\n",
        "x = {for k in {a = 1}: k => k}\n",
        "app { name = \"x\"; label = \"app-${app.name}\" }\n",
        "app { name = \"x\"; label = \"app-${app[\"name\"]}\" }\n",
        "app { name = \"x\"; label = \"app-${app[\"na\" + \"me\"]}\" }\n",
        "app { name = \"x\" }\nk = \"name\"\nv = app[k]\n",
        "app { name = \"x\" }\nv = app[0]\n",
        "a { b = 1 }\nc = a.b.c\n",
        "a { b = {c = 1} }\nd = a.b.c\n",
        "a { b { c = a.b.d, d = 2 } }\n",
        "a { b { c = len(a.b), d = 2 } }\n",
        "x = 1\ny = x\nx = 2\n",
        "_h = 1/0\nv = 1\n",
        "_h = 1/0\nv = _h\n",
        "a { _h = 1/0, v = 1 }\n",
        "a { _h = 1/0, v = 1 }\nb = a\n",
        "a { _h = 1/0, v = 1 }\nb = a.v\n",
        "let unused = 1 / 0\nv = 1\n",
    ]
    for s in fixed:
        out.append(("fixed", s))
    for _ in range(45):
        # random late-binding layer cake
        svc = g.c(NAMES)
        k1, k2 = g.R.sample(["host", "port", "name", "region"], 2)
        v1, v2, v3 = q(g.c(WORDS)), q(g.c(WORDS)), q(g.c(WORDS))
        lines = [f"{svc} {{ {k1} = {v1}, label = \"${{{k1}}}/${{{k2}}}\" }}"]
        r = g.R.random()
        if r < 0.3:
            lines.append(f"{svc}.{k2} = {v2}")
        elif r < 0.5:
            lines.append(f"{k2} = {v2}")
        elif r < 0.7:
            lines.append(f"let {k2} = {v2}")
            if g.p(0.5):
                lines.append(f"{svc}.{k2} = {v3}")
        elif r < 0.85:
            lines.append(f"{svc} {{ let {k2} = {v2} }}")
        else:
            lines.append(f"{svc} = {{ {k2} = {v2} }}")
        if g.p(0.4):
            lines.append(f"{svc}.{k1} = {v3}")
        if g.p(0.3):
            lines.append(f"copy = {svc}")
        g.R.shuffle(lines) if g.p(0.3) else None
        out.append(("layers", prog(*lines)))
    return out


def area_operators(g: Gen):
    out = []
    fixed = [
        "x = 1 + if true then 2 else 3\n",
        "x = 1 + (if true then 2 else 3)\n",
        "x = if true then 1 else if false then 2 else 3\n",
        "x = if false then 1 else 2 + 3\n",
        "x = if 1 then 2 else 3\n",
        "x = if null then 2 else 3\n",
        "x = if true then 1 else 1 / 0\n",
        "x = 1 < 2 < 3\n",
        "x = 1 == 1 == true\n",
        "x = (1 < 2) == true\n",
        "x = not 1 == 2\n",
        "x = not 1\n",
        "x = not not true\n",
        "x = 1 == not true\n",
        "x = - - 3\n",
        "x = -(-3)\n",
        "x = -{a = 1}.a\n",
        "x = -[1][0]\n",
        "x = -true\n",
        "x = -\"a\"\n",
        "x = 2 + 3 * 4 - 6 / 4 % 3\n",
        "x = (2 + 3) * (4 - 6) / -4\n",
        "x = true or false and false\n",
        "x = (true or false) and false\n",
        "x = false and 1\n",
        "x = true and 1\n",
        "x = false or 1\n",
        "x = 1 or true\n",
        "x = null ?? 1\n",
        "x = 0 ?? 1\n",
        "x = false ?? 1\n",
        "x = null ?? null ?? 3\n",
        "x = null ?? (1 / 0)\n",
        "x = 2 ?? (1 / 0)\n",
        "m = {a = null}\nx = m.a ?? 5\ny = m?.b ?? 6\n",
        "m = {}\nx = m.b ?? 6\n",
        "x = 1 ?? 2 + 3\n",
        "x = null ?? 2 == 2\n",
        "x = 1 in [1, 2]\ny = 1.0 in [1, 2]\nz = \"1\" in [1]\nw = [1] in [[1], 2]\n",
        "x = \"a\" in {a = 1}\ny = \"b\" not in {a = 1}\nz = \"ell\" in \"hello\"\nw = \"\" in \"\"\n",
        "x = 1 in {a = 1}\n",
        "x = 1 in \"123\"\n",
        "x = 1 in 1\n",
        "x = null in [null]\n",
        "x = not 1 in [1]\n",
        "x = 1 not in [2] and 2 in [2]\n",
        "x = {a = 1, b = 2} == {b = 2, a = 1}\ny = [1, 2] == [2, 1]\nz = {a = 1.0} == {a = 1}\n",
        "x = null == false\ny = 0 == false\nz = \"\" == null\nw = [] == {}\n",
        "x = 1h == 3600000\ny = 1KiB == 1024\nz = 60s == 1m\nw = 1KB == 1000B\n",
        "x = 1 < \"2\"\n",
        "x = true < false\n",
        "x = null < 1\n",
        "x = [1] < [2]\n",
        "x = 1 < 1.5\ny = 2.0 >= 2\nz = -1 > -1.0\n",
        "x = 1h < 61m\ny = 1KiB > 1000B\n",
        "x = 1h < 1KiB\n",
        "x = 1h < 5\n",
        "m = null\nx = m?.a\n",
        "m = null\nx = m?.a.b\n",
        "m = null\nx = m.a\n",
        "m = 5\nx = m?.a\n",
        "m = {a = {b = null}}\nx = m?.a?.b?.c\n",
        "m = {a = {b = null}}\nx = m.a.b.c\n",
        "m = [1]\nx = m.a\n",
        "m = \"s\"\nx = m.a\n",
        "m = {a = 1}\nx = m[\"a\"]\ny = m[\"b\"]\n",
        "m = {a = 1}\nx = m[0]\n",
        "l = [1, 2, 3]\nx = l[true]\n",
        "l = [1, 2, 3]\nx = l[1.0]\n",
        "l = [1, 2, 3]\nx = l[\"0\"]\n",
        "l = [1, 2, 3]\nx = l[-3]\ny = l[-4]\n",
        "l = [1, 2, 3]\nx = l[3]\n",
        "x = 5[0]\n",
        "x = null[0]\n",
        "s = \"abc\"\nx = s[1:]\ny = s[:-1]\nz = s[5:]\nw = s[-10:2]\nv = s[2:1]\n",
        "s = \"abc\"\nx = s[1.0:]\n",
        "s = {a = 1}\nx = s[0:1]\n",
        "s = [1, 2]\nx = s[:]\n",
        "s = [1, 2]\nx = s[null:1]\n",
        "x = (1)\ny = ((2 + 3))\n",
        "x = ()\n",
        "x = 1 +\n",
        "x = [1, 2] + [3]\ny = {a = 1} + {b = 2}\nz = [1] + {}\n",
        "x = [1] * 2 + [0] * 0\n",
        "x = [1] * -2\n",
        "x = \"ab\" * 600000\n",
        "x = \"ab\" * 400000\ny = len(x)\n_z = 1\n",
        "x = 1 / 0\n",
        "x = 1 % 0\n",
        "x = 1.5 / 0\n",
        "x = 1h / 0\n",
        "x = 1h / 0s\n",
        "x = 1KiB / 0B\n",
        "x = 1 % 0.0\n",
    ]
    for s in fixed:
        out.append(("fixed", s))
    for _ in range(60):
        cls = g.c([g.int_src, g.dec_src, g.dur_src, g.size_src, g.str_src, lambda: g.value_src(1)])
        a = cls()
        b = cls() if g.p(0.7) else g.value_src(1)
        op = g.c(["==", "!=", "<", "<=", ">", ">=", "in", "not in", "+", "-", "*", "??"])
        if op in ("in", "not in") and g.p(0.6):
            b = "[" + ", ".join([a] + [cls() for _ in range(g.ri(0, 2))]) + "]" if g.p(0.5) else b
        out.append(("binop_rand", prog(f"a = {a}", f"b = {b}", f"r = a {op} b")))
    for _ in range(40):
        # mixed precedence
        atoms = ["t", "f", "n", "1", "2", "x", "y", "\"s\"", "null"]
        e = g.c(atoms)
        for _ in range(g.ri(2, 4)):
            op = g.c(["and", "or", "==", "!=", "<", "+", "*", "-", "??", "in"])
            rhs = g.c(atoms)
            if g.p(0.2):
                rhs = "not " + rhs
            if g.p(0.2):
                e = f"({e})"
            e = f"{e} {op} {rhs}"
        out.append(("precedence", prog("t = true", "f = false", "n = null", "x = 3", "y = [1, 3]", f"r = {e}")))
    for _ in range(30):
        n = g.ri(0, 5)
        lst = "[" + ", ".join(str(g.ri(0, 9)) for _ in range(n)) + "]"
        idx = g.c([str(g.ri(-6, 6)), f"{g.ri(-6, 6)}:{g.ri(-6, 6)}", f":{g.ri(-3, 6)}", f"{g.ri(-6, 3)}:", ":"])
        s = q("".join(g.c(["a", "é", "z", "😀"]) for _ in range(g.ri(0, 4))))
        out.append(("index_rand", prog(f"l = {lst}", f"s = {s}", f"a = l[{idx}]", f"b = s[{idx}]")))
    return out


def area_comprehensions(g: Gen):
    out = []
    fixed = [
        "x = [for x in [1, 2, 3] if x > 1 if x < 3: x]\n",
        "x = [for x in [1, 2] for y in [x, x * 10]: y]\n",
        "x = [for x in [1, 2] if x > 1 for y in [3]: x + y]\n",
        "x = [for i, v in [\"a\", \"b\"]: \"${i}${v}\"]\n",
        "x = [for k in {b = 1, a = 2}: k]\n",
        "x = [for k, v in {b = 1, a = 2}: v]\n",
        "x = [for c in \"abc\": c]\n",
        "x = [for c in chars(\"abc\"): upper(c)]\n",
        "x = [for c in 5: c]\n",
        "x = [for c in null: c]\n",
        "x = [for x in [1] if 1: x]\n",
        "x = [for x in [1] if null: x]\n",
        "x = [for x, x in [1]: x]\n",
        "x = [for x in []: 1 / 0]\n",
        "x = [for x in [0]: 1 / x]\n",
        "x = [if true: 1]\n",
        "x = [for x in [1, 2]]\n",
        "x = {for k, v in {a = 1, b = 2}: k => v * 10}\n",
        "x = {for v in [\"a\", \"b\", \"a\"]: v => 1}\n",
        "x = {for v in [1, 2]: v => v}\n",
        "x = {for v in [1, 2]: string(v) => v}\n",
        "x = {for v in [\"_h\", \"s\"]: v => 1}\ny = len(x)\n",
        "x = {for v in [\"a\"]: v: 1}\n",
        "x = {for i, v in [\"a\", \"b\"]: v => i if true}\n",
        "x = {for i, v in [\"a\", \"b\"] if i > 0: v => i}\n",
        "x = {for v in [\"a\", \"a\"]: v => 1 / 0}\n",
        "x = {for v in [\"a\", \"b\"]: v => if v == \"a\" then 1 else 1 / 0}\n",
        "s { a = 1, b = 2 }\nx = [for k, v in s: \"${k}=${v}\"]\n",
        "s { a = 1, b = [for k in s: k] }\n",
        "s { a = 1 }\ns.b = 2\nx = [for k in s: k]\n",
        "x = [for x in [[1, 2], [3]] for y in x: y * 2]\n",
        "x = [for x in [1, 2]: [for y in [1, 2] if y <= x: \"${x}${y}\"]]\n",
        "x = [for x in range(3): {n = x, sq = n * n}]\n",
        "x = [for x in range(3): {n = x, sq = x * x}]\n",
        "a = 100\nx = [for a in [1]: a + root.a]\n",
        "x = [for k, v in {a = 1}: {k = v}]\n",
        "x = {for k, v in {a = {n = 1}, b = {n = 2}} if v.n > 1: k => v}\n",
        "x = [for v in [1, \"a\", 2.0] if type_of(v) != \"string\": v * 2]\n",
    ]
    for s in fixed:
        out.append(("fixed", s))
    for _ in range(80):
        lst = g.list_src(g.c(["int", "int", "str", "mixed", "dec"]))
        var2 = g.p(0.4)
        head = "for i, x in xs" if var2 else "for x in xs"
        filt = g.c(["", "", " if x > 2", " if i % 2 == 0" if var2 else " if x != 3", " if type_of(x) == \"int\"",
                    " if len(\"${x}\") > 1", " if x"])
        body = g.c(["x", "x * 2", "\"${x}\"", "[x, x]", "{v = x}", "x + 1", "i" if var2 else "x",
                    "string(x) + \"!\""])
        if g.p(0.4):
            kexpr = g.c(["\"${x}\"", "string(i)" if var2 else "string(x)", "x", "\"k\""])
            src = prog(f"xs = {lst}", f"r = {{{head}{filt}: {kexpr} => {body}}}")
        else:
            src = prog(f"xs = {lst}", f"r = [{head}{filt}: {body}]")
        out.append(("rand", src))
    return out


def area_builtins_str(g: Gen):
    out = []
    calls = []
    S = lambda: g.c(ODD_STRS + WORDS + ["a-b-c", "x,y", "aaa", "abcabc", "Hello World", "path/to/file.txt"])
    for _ in range(170):
        f = g.c(["len", "upper", "lower", "trim", "trim_prefix", "trim_suffix", "split", "join", "replace",
                 "starts_with", "ends_with", "index_of", "pad_left", "pad_right", "chars", "matches",
                 "base64_encode", "base64_decode", "reverse"])
        s = S()
        if f in ("len", "upper", "lower", "trim", "chars", "base64_encode", "reverse"):
            args = [q(s)] if g.p(0.85) else [g.c(["1", "null", "[\"a\"]", "{a = 1}", "true"])]
            if f in ("len", "reverse") and g.p(0.2):
                args = [g.c(["[1, 2]", "{a = 1, _b = 2}", "[]"])]
        elif f in ("trim_prefix", "trim_suffix", "starts_with", "ends_with"):
            p = g.c(["", s[:2], s[-2:], "zz", " ", s])
            args = [q(s), q(p) if g.p(0.9) else "1"]
        elif f == "split":
            args = [q(s), q(g.c([",", " ", "-", "", "a", "ab", "/", s or "x"]))]
        elif f == "join":
            args = [g.c(["[\"a\", \"b\"]", "[]", "[\"x\"]", "[\"a\", 1]", "split(\"a-b\", \"-\")", "\"ab\""]),
                    q(g.c([",", "", " - ", "/"]))]
        elif f == "replace":
            args = [q(s), q(g.c(["a", "", "aa", "b", " ", "-"])), q(g.c(["", "X", "aa", "$1"]))]
        elif f == "index_of":
            args = g.c([[q(s), q(g.c(["a", "", "b", "zz", s[-1:] or "q"]))],
                        [g.c(["[1, 2, 1]", "[\"a\", 1.0]", "[]", "[[1]]"]), g.c(["1", "\"a\"", "[1]", "1.0"])],
                        ["1", "1"]])
        elif f in ("pad_left", "pad_right"):
            args = [q(s), str(g.ri(-1, 12))]
            if g.p(0.5):
                args.append(q(g.c(["*", "0", "", "ab", "é"])))
            if g.p(0.05):
                args = [q(s), "\"3\""]
        elif f == "matches":
            pat = g.c(["*", "a*", "*.txt", "?????", "*-*", "\\*", "a\\", "h?llo*", "*o*o*", "", "[a]", "*\\?",
                       "path/*", "*/*/*"])
            args = [q(s), q(pat)]
        elif f == "base64_decode":
            args = [q(g.c(["aGVsbG8=", "aGVsbG8", "aGVs bG8=", "YQ==", "YWI=", "YWJj", "", "====", "YQ=a",
                           "w6k=", "/w==", "YQ==YQ==", "Zm9v\n", "YR==", "8J+YgA==", "_-8=", "YWJjZA"]))]
        calls.append((f, f"{f}({', '.join(args)})"))
    for f, c in calls:
        out.append((f, prog(f"r = {c}")))
    roundtrip = ["base64_decode(base64_encode(\"héllo 😀\"))", "base64_encode(\"\")", "base64_encode(\"ab\")",
                 "base64_encode(\"é\")", "upper(\"straße\")", "lower(\"ÀÉ ABC\")", "trim(\"\\u{a0}x\\u{a0}\")",
                 "trim(\"\\t\\n x \\r\")", "split(\"a,,b,\", \",\")", "split(\"\", \",\")", "split(\"aaa\", \"aa\")",
                 "replace(\"aaa\", \"aa\", \"b\")", "len(\"😀é\")", "index_of(\"héllo\", \"l\")",
                 "pad_left(\"é\", 3, \"😀\")", "reverse(\"abc\")", "chars(\"\")", "matches(\"a/b/c\", \"a*c\")",
                 "matches(\"\", \"*\")", "matches(\"abc\", \"a?c\")", "matches(\"a\\nb\", \"a?b\")",
                 "trim_suffix(\"abc\", \"\")", "trim_prefix(\"aab\", \"a\")", "join([], \",\")"]
    for e in roundtrip:
        out.append(("fixed", prog(f"r = {e}")))
    return out


def area_builtins_coll(g: Gen):
    out = []
    M = lambda: g.c(["{a = 1, b = 2}", "{b = {x = 1}, a = [1]}", "{}", "{_h = 1, v = 2}", "{a = {x = 1, y = 2}}",
                     "{z = null}"])
    L = lambda: g.c(["[3, 1, 2]", "[]", "[1, 1.0, \"1\", 1]", "[\"b\", \"a\", \"c\"]", "[[1], [1], 2]",
                     "[2.5, 1, 3]", "[1h, 30m]", "[2KiB, 1KB]", "[true, false]", "[1, \"a\"]", "[null]",
                     "[[1, [2]], 3, []]", "[1, 2, 3, 4, 5]"])
    for _ in range(190):
        f = g.c(["keys", "values", "items", "has", "get", "merge", "pick", "omit", "sort", "reverse", "unique",
                 "flatten", "zip", "range", "min", "max", "sum", "any", "all", "len"])
        if f in ("keys", "values", "items"):
            args = [M() if g.p(0.85) else L()]
        elif f == "has":
            args = [M(), q(g.c(["a", "b", "_h", "zz", "x"])) if g.p(0.9) else "1"]
        elif f == "get":
            if g.p(0.6):
                args = [M(), q(g.c(["a", "zz", "_h"])) if g.p(0.85) else "0", g.c(["0", "null", "\"d\"", "1 / 0"])]
            else:
                args = [L(), str(g.ri(-4, 4)) if g.p(0.85) else "\"0\"", g.c(["-1", "null"])]
        elif f == "merge":
            args = [M() for _ in range(g.ri(1, 3))]
            if g.p(0.1):
                args.append("[1]")
            if g.p(0.05):
                args = []
        elif f in ("pick", "omit"):
            args = [M(), g.c(["[\"a\"]", "[\"b\", \"a\"]", "[]", "[\"zz\"]", "[1]", "\"a\"", "[\"_h\", \"v\"]"])]
        elif f in ("sort", "reverse", "unique", "flatten", "sum", "any", "all", "len"):
            args = [L()]
            if f in ("any", "all") and g.p(0.5):
                args = [g.c(["[true, false]", "[]", "[false, false]", "[true, 1]", "[1, true]", "[true]"])]
        elif f == "zip":
            args = [L(), L()]
        elif f == "range":
            args = [str(g.ri(-3, 8)) for _ in range(g.ri(1, 3))]
            if g.p(0.15):
                args[-1] = g.c(["0", "1.0", "\"2\"", "2000000"])
        else:  # min/max
            if g.p(0.5):
                args = [L()]
            else:
                args = [g.c(["1", "2.5", "\"a\"", "1h", "1KiB", "-3", "2", "2.0"]) for _ in range(g.ri(0, 3))]
        out.append((f, prog(f"r = {f}({', '.join(args)})")))
    fixed = ["sort([2, 1.0, 1, 0.5])", "unique([1, 1.0, \"1\"])", "max(1, 1.0)", "min(1.0, 1)", "max([2, 2.0])",
             "merge({a = {x = 1}, b = 1}, {a = {y = 2}, b = {z = 1}}, {a = {x = 3}})", "merge({a = 1})",
             "pick({c = 1, b = 2, a = 3}, [\"a\", \"c\"])", "omit({c = 1, b = 2, a = 3}, [\"b\"])",
             "range(5, 0, -2)", "range(0)", "range(-3)", "zip([1, 2, 3], [\"a\"])", "flatten([[[1]]])",
             "sum([1, 2.0])", "sum([1h, 2])", "sum([])", "items({_a = 1})", "len(items({}))",
             "get([1, 2], -3, \"d\")", "get({}, \"a\", 1 / 0)", "sort([\"b\", \"B\", \"a\", \"é\"])",
             "sort([1h, 1m, 1s])", "sort([1, \"a\"])", "sort([[1]])", "sort([])", "reverse([])",
             "unique([{a = 1, b = 2}, {b = 2, a = 1}])", "min([])", "max(\"b\", \"a\", \"c\")", "min(5)",
             "keys(merge({b = 1}, {a = 2}, {b = 3}))", "flatten([1, [2, [3]], []])"]
    for e in fixed:
        out.append(("fixed", prog(f"r = {e}")))
    return out


def area_builtins_conv(g: Gen):
    out = []
    vals = ["1", "-7", "2.5", "-2.5", "3.5", "-0.5", "0.125", "1.005", "\"42\"", "\"+42\"", "\"-0\"", "\" 1\"",
            "\"1_0\"", "\"1.50\"", "\"1.\"", "\".5\"", "\"1e3\"", "\"abc\"", "\"true\"", "\"false\"", "\"True\"",
            "true", "null", "[1]", "{a = 1}", "90s", "1KiB", "\"\"", "1e3", "123456789.987654321", "\"٣\""]
    for _ in range(160):
        f = g.c(["abs", "floor", "ceil", "round", "int", "decimal", "string", "bool", "type_of", "to_json",
                 "round"])
        v = g.c(vals)
        if f == "round" and g.p(0.6):
            out.append((f, prog(f"r = round({v}, {g.c(['0', '1', '2', '-1', '-2', '3', '1.0', 'true'])})")))
        else:
            out.append((f, prog(f"r = {f}({v})")))
    jsons = ["{\"a\": 1, \"b\": [true, null, 1.5, 2e2, -0, -0.0]}", "[1, 2,]", "NaN", "Infinity", "{\"a\": 1, \"a\": 2}",
             "{\"a\": 1, \"b\": 2, \"a\": 3}", "  [ ]  ", "\"\\ud83d\\ude00\"", "\"\\ud800\"", "1e400", "{a: 1}",
             "// c\n1", "\"x\" \"y\"", "", "null", "12345678901234567890", "0.1", "-1.5E-3", "\"tab\\tq\\\"\"",
             "[\"\\u0041\"]", "{\"_h\": 1, \"v\": 2}", "01", "1.", "true false", "{\"a\":{\"b\":{}}}"]
    for js in jsons:
        out.append(("from_json", prog(f"r = from_json({q(js)})")))
    tos = ["to_json({a = 1.50, b = [1h, 2KiB], _c = 1, d = {_e = 2}})", "to_json(\"q\\\"\\n\")", "to_json(null)",
           "to_json([])", "to_json(-0.0)", "from_json(to_json({x = [1, 2.5, \"s\"]}))", "to_json(from_json(\"1.0\"))",
           "type_of(from_json(\"1.0\"))", "type_of(from_json(\"10\"))", "to_json(\"é😀\\u{1}\")"]
    for e in tos:
        out.append(("to_json", prog(f"r = {e}")))
    for _ in range(30):
        v = g.value_src(2)
        out.append(("type_of", prog(f"v = {v}", "t = type_of(v)", "s = to_json(v)")))
    return out


def area_format(g: Gen):
    out = []
    fixed = [
        'r = format("{}-{}", "x", 42)', 'r = format("{1}/{0}/{1}", "a", "b")', 'r = format("{} {0}", 1)',
        'r = format("{0} {}", 1)', 'r = format("{2}", 1)', 'r = format("{}")', 'r = format("{")', 'r = format("}")',
        'r = format("{{}}")', 'r = format("a}}b{{c")', 'r = format("{x}", 1)', 'r = format("{-1}", 1)',
        'r = format("{:>5}", "é")', 'r = format("{:05}", 42)', 'r = format("{:.2}", "s")', 'r = format("{:.2}", 1h)',
        'r = format("{:.0}", 0.5)', 'r = format("{:.0}", 1.5)', 'r = format("{:.1}", -0.04)',
        'r = format("{:.2}", 2.675)', 'r = format("{:.3}", 7)', 'r = format("{:x}", 1)', 'r = format("{:>}", 1)',
        'r = format("{:}", 1)', 'r = format("{:<<5}|", 1)', 'r = format("{:^^6}", "ab")', 'r = format("{:^6}", "abc")',
        'r = format("{:>3}", "toolong")', 'r = format("{}", [1])', 'r = format("{}", {a = 1})', 'r = format("{}", null)',
        'r = format("{} {}", 1.50, 90m)', 'r = format(1)', 'r = format("{:10.3}|{:<10.1}|", 3.14159, 2)',
        'r = format("{0:*>4}{0:*<4}", 7)', 'r = format("{:.2}", -1.005)', 'r = format("{:.2}", 10)',
        'r = format("{::>3}", 1)', 'r = format("{:a}", 1)', 'r = format("{0:}", "x")', 'r = format("{01}", "a", "b")',
        'r = format("{:.}", 1)', 'r = format("{:5.}", 1)', 'r = format("{:+5}", 1)', 'r = format("{: >5}", true)',
        'r = format("{}", 1, 2, 3)', 'r = format("{} {", [1])', 'r = format("{", [1])',
        'r = format("{:😀^5}", 1)', 'r = format("{:.30}", 0.1)',
    ]
    for s in fixed:
        out.append(("fixed", s + "\n"))
    for _ in range(140):
        n = g.ri(1, 3)
        auto = g.p(0.6)
        fields = []
        for i in range(n):
            spec = ""
            if g.p(0.7):
                fill = g.c(["", "", "*", "0", "-", " ", "é"])
                align = g.c(["", "<", ">", "^"])
                if align == "":
                    fill = ""
                width = g.c(["", "", "4", "7", "10", "1"])
                prec = g.c(["", "", ".0", ".1", ".2", ".4"])
                spec = ":" + fill + align + width + prec
                if spec == ":" and g.p(0.5):
                    spec = ""
            idx = "" if auto else str(g.ri(0, n - 1 + (1 if g.p(0.05) else 0)))
            fields.append("{" + idx + spec + "}")
        lit = lambda: g.c(["", "", " ", "|", "x=", "{{", "}}", " - "])
        tmpl = lit() + "".join(f + lit() for f in fields)
        numeric = any("." in f and ":" in f for f in fields)
        args = [g.c([g.int_src(), g.dec_src(), "-0.004", "123.456", "0", "2.5", "-1.005"]) if (numeric and g.p(0.9))
                else g.c([g.int_src(), g.dec_src(), q(g.c(WORDS)), "1h30m", "2KiB", "true", "null", "-0.004",
                          "123.456", "0"]) for _ in range(n)]
        out.append(("rand", prog(f"r = format({q(tmpl)}, {', '.join(args)})")))
    return out


def area_modules(g: Gen):
    out = []
    F = []  # list of files dicts
    F += [
        {"main.sta": '@include "common/base.sta"\nenv = "prod"\n', "common/base.sta": 'env = "dev"\nname = "svc-${env}"\n'},
        {"main.sta": 'env = "prod"\n@include "common/base.sta"\n', "common/base.sta": 'env = "dev"\nname = "svc-${env}"\n'},
        {"main.sta": '@include "a.sta"\n', "a.sta": '@include "b.sta"\nx = y + 1\n', "b.sta": 'y = 1\n'},
        {"main.sta": '@include "a.sta"\n', "a.sta": '@include "main.sta"\n'},
        {"main.sta": '@include "main.sta"\n'},
        {"main.sta": '@include "missing.sta"\n'},
        {"main.sta": 'x = 1\n@include "bad.sta"\n', "bad.sta": 'y = = 2\n'},
        {"main.sta": '@include "x.sta"\n@include "x.sta"\n', "x.sta": 'n += [1]\n'},
        {"main.sta": '@include "x.sta"\n@include "x.sta"\n', "x.sta": 'let k = 1\nv = k\n'},
        {"main.sta": 'svc { @include "frag.sta" }\n', "frag.sta": 'port = 80\nurl = "h:${port}"\n'},
        {"main.sta": 'svc { @include "frag.sta" }\n', "frag.sta": '@import "lib.sta" as l\nport = l.p\n', "lib.sta": "p = 1\n"},
        {"main.sta": '@include "frag.sta"\nport = l.p\n', "frag.sta": '@import "lib.sta" as l\n', "lib.sta": "p = 1\n"},
        {"main.sta": 'svc { @include "frag.sta" }\n', "frag.sta": 'schema S { a: int }\n'},
        {"main.sta": 'x = {@include "frag.sta"}\n', "frag.sta": 'a = 1\n'},
        {"main.sta": 'svc { @include "sub/frag.sta" }\n', "sub/frag.sta": '@include "../other.sta"\n', "other.sta": 'q = 1\n'},
        {"main.sta": '@include "sub/frag.sta"\n', "sub/frag.sta": '@include "/top.sta"\n', "top.sta": 'q = 2\n'},
        {"main.sta": '@include "../x.sta"\n', "x.sta": 'q = 1\n'},
        {"main.sta": '@include "sub/../sub/./f.sta"\n', "sub/f.sta": 'q = 3\n'},
        {"main.sta": '@include "sub//f.sta"\n', "sub/f.sta": 'q = 4\n'},
        {"main.sta": 'n = "f"\n@include "${n}.sta"\n', "f.sta": 'q = 1\n'},
        {"main.sta": '@include \'f.sta\'\n', "f.sta": 'q = 1\n'},
        {"main.sta": '@import "lib/db.sta" as db\nurl = "${db.host}:${db.port}"\n', "lib/db.sta": 'host = "h"\nport = 5432\n_pw = "x"\n'},
        {"main.sta": '@import "lib/db.sta" as db\nall = db\n', "lib/db.sta": 'host = "h"\n_pw = "x"\n'},
        {"main.sta": '@import "lib/db.sta" as db\nn = len(db)\nk = keys(db)\n', "lib/db.sta": 'host = "h"\n_pw = "x"\n'},
        {"main.sta": '@import "lib/db.sta" as db\nx = 1\n', "lib/db.sta": 'host = 1 / 0\n'},
        {"main.sta": '@import "lib/db.sta" as db\nx = db.ok\n', "lib/db.sta": 'ok = 1\nbad = 1 / 0\n'},
        {"main.sta": '@import "lib/db.sta" as db\nx = db.ok\n', "lib/db.sta": 'ok = 1\n_bad = 1 / 0\n'},
        {"main.sta": '@import "lib/db.sta" as db\nx = 1\n', "lib/db.sta": 'ok = = 1\n'},
        {"main.sta": '@import "lib/db.sta" as db\nx = db.ok\n', "lib/db.sta": 'ok = 1\nassert ok > 1\n'},
        {"main.sta": '@import "lib/db.sta" as db\nx = 1\n', "lib/db.sta": 'ok = 1\nassert ok > 1\n'},
        {"main.sta": '@import "a.sta" as a\n', "a.sta": '@import "main.sta" as m\n'},
        {"main.sta": '@import "main.sta" as m\n'},
        {"main.sta": '@import "a.sta" as a\n', "a.sta": '@include "b.sta"\n', "b.sta": '@import "a.sta" as a2\n'},
        {"main.sta": '@import "a.sta" as a\n@import "b.sta" as b\nx = a.v + b.v\n', "a.sta": '@import "c.sta" as c\nv = c.v + 1\n',
         "b.sta": '@import "c.sta" as c\nv = c.v + 2\n', "c.sta": 'v = 10\n'},
        {"main.sta": '@import "a.sta" as a\n@import "a.sta" as b\nx = a == b\n', "a.sta": 'v = [1]\n'},
        {"main.sta": '@import "a.sta" as a\n@import "b.sta" as a\n', "a.sta": "", "b.sta": ""},
        {"main.sta": '@import "a.sta" as x\nx = 5\ny = x\n', "a.sta": 'v = 1\n'},
        {"main.sta": '@import "a.sta" as x\nlet x = 5\ny = x\n', "a.sta": 'v = 1\n'},
        {"main.sta": 'y = x.v\n@import "a.sta" as x\n', "a.sta": 'v = 1\n'},
        {"main.sta": 'svc { y = x.v }\n@import "a.sta" as x\n', "a.sta": 'v = 1\n'},
        {"main.sta": 'svc { @import "a.sta" as x }\n', "a.sta": 'v = 1\n'},
        {"main.sta": '@import "a.sta"\n', "a.sta": 'v = 1\n'},
        {"main.sta": '@import "a.sta" as\n', "a.sta": 'v = 1\n'},
        {"main.sta": '@import "a.sta" from x\n', "a.sta": 'v = 1\n'},
        {"main.sta": '@import "a.sta" as x\ny = x.r\n', "a.sta": 'v = 1\nr = root.v + 1\n'},
        {"main.sta": '@include "a.sta"\nv = 5\n', "a.sta": 'r = root.v + 1\n'},
        {"main.sta": '@import "a.sta" as x\ny = x.w\n', "a.sta": 'v = 1\nw = v\nv = 2\n'},
        {"main.sta": '@import "sub/a.sta" as x\ny = x.v\n', "sub/a.sta": '@import "b.sta" as b\nv = b.q\n', "sub/b.sta": 'q = "sub"\n', "b.sta": 'q = "top"\n'},
        {"main.sta": '@import "sub/a.sta" as x\ny = x.v\n', "sub/a.sta": '@import "../b.sta" as b\nv = b.q\n', "b.sta": 'q = "top"\n'},
        {"main.sta": '@import "a.sta" as x\ny = x\n', "a.sta": ''},
        {"main.sta": '@import "a.sta" as x\ny = x.v\nx.v = 2\n', "a.sta": 'v = 1\n'},
        {"main.sta": '@import "a.sta" as x\nlocal = x\nlocal.v = 2\n', "a.sta": 'v = 1\nw = 3\n'},
        {"main.sta": '@import "a.sta" as x\ny = x.nope\n', "a.sta": 'v = 1\n'},
        {"main.sta": '@import "a.sta" as x\ny = x?.nope\n', "a.sta": 'v = 1\n'},
    ]
    for files in F:
        out.append(("fixed", files))
    # random layered environment configs
    for _ in range(110):
        files = {}
        env = g.c(["dev", "staging", "prod"])
        base_lines = [f"replicas = {g.ri(1, 3)}", f"region = {q(g.c(WORDS))}", "tags = [\"base\"]",
                      f"timeout = {g.dur_src()}", "label = \"${region}-${replicas}\""]
        files["conf/base.sta"] = prog(*base_lines)
        env_lines = []
        for _ in range(g.ri(1, 4)):
            env_lines.append(g.c([f"replicas = {g.ri(2, 9)}", "tags += [\"" + env + "\"]", f"region ?= \"x\"",
                                  f"timeout += {g.dur_src()}", f"extra.level = {g.ri(1, 5)}", "delete tags",
                                  "replicas += 1", f"region = {q(env)}", f"debug ?= {g.c(['true', 'false'])}",
                                  f"timeout = {g.dur_src()}", "label = \"${region}\"",
                                  g.c(["replicas = replicas + 1", "tags = tags + [\"x\"]", "replicas *= 2"])
                                  if g.p(0.15) else "replicas += 2"]))
        files[f"conf/{env}.sta"] = prog(*env_lines)
        files["lib/util.sta"] = prog(f"suffix = {q(g.c(WORDS))}", g.c(["_secret = 1 / 0"] + ["_secret = \"s3\""] * 5),
                                     "port = 8000 + 80")
        main = []
        how = g.R.random()
        if how < 0.6:
            main.append('@include "conf/base.sta"')
            main.append(f'@include "conf/{env}.sta"')
        elif how < 0.8:
            main.append('@import "conf/base.sta" as base')
            main.append("svc = base")
            main.append(f"svc.replicas = base.replicas * {g.ri(2, 3)}")
        else:
            main.append('svc { @include "conf/base.sta" }')
            main.append(f'svc {{ @include "conf/{env}.sta" }}')
        if g.p(0.6):
            main.append('@import "lib/util.sta" as util')
            main.append(g.c(["name = \"svc-${util.suffix}\"", "port = util.port", "all = util", "n = len(util)",
                             "s = util._secret", "u = util.missing"]))
        if g.p(0.1):
            main.append(g.c(['@include "conf/missing.sta"', '@import "/lib/util.sta" as u2', '@include "../x.sta"']))
        files["main.sta"] = prog(*main)
        out.append(("layered", files))
    return out


def area_schemas(g: Gen):
    out = []
    fixed = [
        'x: int = 1\ny: decimal = 1\n',
        'x: number = 1\ny: number = 1.5\nz: number = "1"\n',
        'x: any = null\ny: null = null\nz: bool = 0\n',
        'x: string? = null\ny: int? = 3\nz: int? = "a"\n',
        'x: list<int> = [1, 2]\ny: list<int> = [1, "2"]\n',
        'x: list = [1, "a"]\ny: map = {a = 1}\nz: map = []\n',
        'x: map<string> = {a = "x", b = "y"}\ny: map<string> = {a = 1}\n',
        'x: "a" | "b" = "b"\ny: "a" | "b" = "c"\n',
        'x: 1 | 2 = 2\ny: 1 | 2 = 2.0\n',
        'x: -1 | 0 = -1\n',
        'x: true = true\ny: false = true\n',
        'x: int | string = "s"\ny: int | string = 1.5\n',
        'x: int where $ > 0 = 5\ny: int where $ > 0 = 0\n',
        'x: int where $ > 0 = "a"\n',
        'x: int where 1 = 5\n',
        'x: int? where $ > 0 = null\n',
        'x: (int where $ > 0)? = null\n',
        'x: int where $ > 0 | string = "s"\n',
        'x: list<int where $ > 0> = [1]\n',
        'x: list<(int where $ > 0)> = [1, 2]\ny: list<(int where $ > 0)> = [1, 0]\n',
        'x: list<list<int>> = [[1], []]\n',
        'x: duration = 1h\ny: size = 1KiB\nz: duration = 1KiB\n',
        'x: int = 1\nx = "s"\n',
        'x: int = 1\nx: string = 1\n',
        'x: int = 1\ndelete x\nx = "s"\n',
        'x: int ?= 1\nx: string ?= "s"\n',
        'x = "s"\nx: int ?= 1\n',
        'x: int += 1\nx += 2\nx += "s"\n',
        'lim: int where $ <= max = 5\nmax = 10\n',
        'lim: int where $ <= max = 50\nmax = 10\n',
        'y = $\n',
        'x: int where $ > 0 = 1\ny = $\n',
        'x: Unknown = 1\n',
        'x: int | Unknown = 1\n',
        'x: int | Unknown = "s"\n',
        'x: nope.T = 1\n',
        'schema int { a: int }\n',
        'schema list { a: int }\n',
        'schema S { a: int }\nschema S { b: int }\n',
        'schema S { a: int, a: string }\n',
        'schema S { a?: int = 1 }\n',
        'schema S { ..., ... }\n',
        'svc { schema S { a: int } }\n',
        'schema S { a: int }\nx: S = {a = 1}\ny: S = {a = 1, b = 2}\n',
        'schema S { a: int, ... }\nx: S = {a = 1, b = 2}\n',
        'schema S { a: int }\nx: S = {a = 1, _b = 2}\ny = x._b\n',
        'schema S { a: int }\nx: S = {}\n',
        'schema S { a: int = 5 }\nx: S = {}\ny = x.a\n',
        'schema S { a: int = 5 }\nx: S = {a = null}\n',
        'schema S { a: int? = 5 }\nx: S = {a = null}\n',
        'schema S { a?: int }\nx: S = {}\ny = x?.a\n',
        'schema S { a?: int }\nx: S = {a = null}\n',
        'schema S { a: int = "bad" }\nx: S = {}\n',
        'schema S { a: int = 1 / 0 }\nx: S = {a = 1}\n',
        'schema S { a: int = 1 / 0 }\nx: S = {}\n',
        'schema S { b: int = 2, a: int = 1 }\nx: S = {c = 0, ...}\n',
        'schema S { b: int = 2, a: int = 1, ... }\nx: S = {c = 0, a = 9}\n',
        'schema S { a: int }\nx: S = 5\n',
        'schema S { a: int }\nx: S? = null\n',
        'schema S { a: int }\nx: list<S> = [{a = 1}, {a = 2}]\n',
        'schema S { a: int = 0 }\nx: map<S> = {p = {}, q = {a = 1}}\n',
        'schema A { k: "a", v: int = 1 }\nschema B { k: "b", w: int = 2 }\nx: A | B = {k = "b"}\ny: A | B = {k = "a"}\n',
        'schema A { k: "a", v: int = 1 }\nschema B { k: "b", w: int = 2 }\nx: A | B = {k = "c"}\n',
        'schema A { v: int = 1 }\nschema B { w: int = 2 }\nx: A | B = {}\n',
        'schema A { v: int where $ > 10 = 1 }\nschema B { w: int = 2 }\nx: A | B = {}\n',
        'schema A { v: int where $ > 10 = 1 }\nschema B { w: int = 2, ... }\nx: A | B = {v = 3}\n',
        'schema A { v: int where 1 / 0 > 1 = 1 }\nschema B { w: int = 2 }\nx: A | B = {}\n',
        'schema Base { a: int = 1, b: int = 2 }\nschema D extends Base { b: string = "x", c: int = 3 }\nx: D = {}\n',
        'schema Base { a: int = 1, ... }\nschema D extends Base { c: int = 3 }\nx: D = {z = 1}\n',
        'schema D extends Nope { c: int = 3 }\nx = 1\n',
        'schema D extends Nope { c: int = 3 }\nx: D = {}\n',
        'schema A extends B { a: int = 1 }\nschema B extends A { b: int = 1 }\nx: A = {}\n',
        'schema A extends A { a: int = 1 }\nx: A = {}\n',
        'schema Node { v: int, kids: list<Node> = [] }\nt: Node = {v = 1, kids = [{v = 2}, {v = 3, kids = [{v = 4}]}]}\n',
        'schema Node { v: int, kids: list<Node> = [] }\nt: Node = {v = 1, kids = [{v = "x"}]}\n',
        'schema S { a: int = base + 1 }\nlet base = 10\nx: S = {}\n',
        'schema S { a: int = base + 1 }\nx: S = {}\nx.base = 10\n',
        'schema S { a: int = root.base + 1 }\nbase = 1\nx: S = {}\n',
        'schema S { a: int }\nsrv: S { a = 1, b = 2 }\n',
        'schema S { a: int, b: int = a }\nsrv: S { a = 1 }\n',
        'schema S { a: int = 7 }\nsrv: S { }\nv = srv.a\n',
        'schema S { a: int = 7 }\nsrv: S { b = srv.a }\n',
        'schema S { a: int = 7, ... }\nsrv: S { }\nsrv.b = 1\nv = srv.b\n',
        'schema S { a: int = 7 }\nsrv { b = 1 }\nsrv: S { }\n',
        'schema S { a: int = 7 }\nsrv: S { a = 1 }\ndelete srv\nsrv { z = 1 }\n',
        'schema S { a: int = 7, ... }\nsrv: S { _h = 1 / 0 }\n',
        'schema S { a: int = 7, ... }\nsrv { _h = 1 / 0 }\n',
        'x: int = 1\ny: int = x + "s"\n',
        'x: int where $ > y = 5\ny: int where $ > x = 3\n',
        'x: map<(int where $ >= 0)> = {a = 1}\nx.b = -1\n',
        'x: list<int> += [1]\nx += ["s"]\n',
        'schema S { "weird key": int = 1, "x.y"?: string }\nv: S = {}\n',
        'schema S { a: int, }\nv: S = {a = 1}\n',
        'schema S { a: int; b: int = 2 }\nv: S = {a = 1}\n',
        'schema S { a: int b: int = 2 }\nv: S = {a = 1}\n',
        'schema S { a: int,, b: int = 2 }\n',
        'schema S {}\nv: S = {}\nw: S = {a = 1}\n',
        'x: list<int>= [1]\n',
        'x: int?= 1\n',
        'x: int? = 1\n',
    ]
    for s in fixed:
        out.append(("fixed", s))
    # imported schemas
    lib = prog("schema Port { n: int where $ > 0 and $ < 65536 = 80 }",
               "schema Svc { name: string, port: Port = {}, tags: list<string> = [], timeout: duration = default_to, ... }",
               "default_to = 30s")
    for _ in range(25):
        name = q(g.c(WORDS))
        body = [f"name = {name}"]
        if g.p(0.5):
            body.append(f"port = {{ n = {g.c([443, 0, 70000, 8080, '\"80\"'])} }}")
        if g.p(0.4):
            body.append(f"tags = {g.c(['[\"a\"]', '[1]', '[]', 'null'])}")
        if g.p(0.3):
            body.append(f"timeout = {g.c(['5s', '5', 'null'])}")
        if g.p(0.2):
            body.append("extra = true")
        if g.p(0.1):
            body = body[1:]
        ann = g.c(["s.Svc", "s.Svc", "s.Svc?", "s.Nope", "x.Svc", "Svc"])
        main = prog('@import "lib/schemas.sta" as s', f"svc: {ann} {{ {'; '.join(body)} }}",
                    g.c(["p = svc.port.n", "t = svc.timeout", "x = 1", "k = keys(svc)"]))
        out.append(("imported", {"main.sta": main, "lib/schemas.sta": lib}))
    # random schema conformance: values are generated from the field types, with occasional violations
    TY = [
        ("int", ["1", "8080", "-3", "0"], ["\"1\"", "1.0", "true"]),
        ("string", ["\"a\"", "''", "\"x y\""], ["1", "null", "[\"a\"]"]),
        ("bool", ["true", "false"], ["1", "\"true\""]),
        ("decimal", ["1.5", "0.0", "-2.25"], ["1", "\"1.5\""]),
        ("number", ["1", "2.5"], ["\"1\"", "1h"]),
        ("duration", ["1h", "30s", "1m30s"], ["30", "\"30s\""]),
        ("size", ["1KiB", "0B", "2MB"], ["1024", "\"1KiB\""]),
        ("list<int>", ["[1, 2]", "[]"], ["[1, \"2\"]", "1"]),
        ("list<string>", ["[\"a\"]", "[]"], ["[1]", "\"a\""]),
        ("map<string>", ["{k = \"v\"}", "{}"], ["{k = 1}", "[]"]),
        ("map<int>", ["{a = 1, b = 2}"], ["{a = \"1\"}"]),
        ("int?", ["null", "3"], ["\"a\""]),
        ("string?", ["null", "\"s\""], ["1"]),
        ("\"tcp\" | \"udp\"", ["\"tcp\"", "\"udp\""], ["\"http\"", "1"]),
        ("int | string", ["1", "\"s\""], ["1.5", "null"]),
        ("int where $ >= 0 and $ <= 100", ["0", "100", "42"], ["101", "-1", "\"5\""]),
        ("string where len($) > 0", ["\"x\""], ["\"\"", "5"]),
        ("duration where $ <= 1h", ["30m", "1h"], ["2h", "5"]),
        ("list<(int where $ > 0)>", ["[1, 2]", "[]"], ["[0]", "[1, -1]"]),
        ("any", ["1", "null", "[1]"], []),
        ("1 | 2 | 3", ["1", "3"], ["4", "1.0"]),
    ]
    for _ in range(140):
        nf = g.ri(1, 5)
        names = g.R.sample(["host", "port", "mode", "tags", "ttl", "cap", "env", "proto", "owner"], nf)
        fields, vals = [], []
        bad_budget = 1 if g.p(0.35) else 0
        for nm in names:
            t, goods, bads = g.c(TY)
            r = g.R.random()
            if r < 0.3:
                d = g.c(goods) if (g.p(0.9) or not bads) else g.c(bads)
                fields.append(f"{nm}: {t} = {d}")
                present = g.p(0.4)
            elif r < 0.45:
                fields.append(f"{nm}?: {t}")
                present = g.p(0.5)
            else:
                fields.append(f"{nm}: {t}")
                present = g.p(0.95)
            if present:
                if bad_budget and bads and g.p(0.5):
                    bad_budget -= 1
                    vals.append(f"{nm} = {g.c(bads)}")
                else:
                    vals.append(f"{nm} = {g.c(goods)}")
        is_open = g.p(0.25)
        if is_open:
            fields.append("...")
        if g.p(0.25):
            vals.append(f"{g.c(['extra', '_note'])} = 1")
        g.R.shuffle(vals)
        val = "{" + ", ".join(vals) + "}"
        form = g.R.random()
        if form < 0.4:
            stmt = f"v: S = {val}"
        elif form < 0.8:
            stmt = f"v: S {val}"
        else:
            stmt = f"v: list<S> = [{val}]"
        tail = g.c(["", "k = keys(v)", "n = to_json(v)", f"x = v{'[0]' if form >= 0.8 else ''}.{names[0]} ?? \"none\""])
        out.append(("rand", prog("schema S { " + g.c([", ", "\n  "]).join(fields) + " }", stmt, tail)))
    return out


def area_assert_errors(g: Gen):
    out = []
    fixed = [
        "replicas = 2\nassert replicas >= 3 else \"need 3\"\n",
        "replicas = 3\nassert replicas >= 3 else \"need 3\"\n",
        "x = 1\nassert x\n",
        "x = 1\nassert x == 1 else msg\n",
        "x = 1\nassert x == 1 else \"m${x}\"\n",
        "x = 1\nassert x == 1 else 'raw'\n",
        "x = {assert true}\n",
        "x { assert y == 2 }\ny = 2\n",
        "x { assert y == 2, y = 3 }\ny = 2\n",
        "x { assert false }\nx = 1\n",
        "x { assert false }\ndelete x\n",
        "assert _h > 0\n_h = 1\nv = 1\n",
        "assert _h > 0\n_h = 1 / 0\nv = 1\n",
        "assert false\nv = 1 / 0\n",
        "assert 1 / 0 == 1\nv = 1\n",
        "assert true\nassert false\nassert 1\n",
        "assert true\nassert 1\nassert false\n",
        "a = 1 / 0\nb = nope\n",
        "b = nope\na = 1 / 0\n",
        "a { x = 1 / 0 }\nb = nope\na.y = 2\n",
        "a.y = nope\na { x = 1 / 0 }\n",
        "z = 1\nz2 = {a = 1}.b\nz3 = [][0]\n",
        "_h = nope\nv = [][0]\n",
        "x = 1 / 0\ny = = 2\n",
        "x = 1\n@include \"nope.sta\"\ny = = 2\n",
        "x = [1, 2, 3][5] + nope\n",
        "x = nope + [1, 2, 3][5]\n",
        "x = f(nope)\n",
        "x = len(nope, [][0])\n",
        "x = len([][0], nope)\n",
        "x = {for k in [1]: nope => [][0]}\n",
        "x = {for k in [1]: k => nope}\n",
        "x = if nope then 1 else 2\n",
        "x = \"${nope}${[][0]}\"\n",
        "x = [][0] ?? 1\n",
        "a = b\nb = c\nc = 1 / 0\n",
        "a = 1\nb: string = a\nc = 1 / 0\n",
        "s { v = 1 / 0 }\nt = s.w\n",
        "t = s.w\ns { v = 1 / 0 }\n",
        "t = s\ns { v = 1 / 0, w = nope }\n",
        "m = {a = 1 / 0, b = nope}\n",
        "m = [nope, 1 / 0]\n",
        "x = \"q\\\"\\\\\\n\\t\\r\\u{8}\\u{c}\\u{0}\\u{1f}\\u{7f}\\u{85}\\u{2028}é😀\"\n",
        "\"k\\\"\\\\\" = 1\n\"\\u{1}\" = 2\n",
        "a = 1.0\nb = -0.0\nc = 1e-20\nd = 123.4500\ne = 0.5e1\n",
        "a = 1h\nb = 0s\nc = -1ms\nd = 1KiB\ne = 0B\nf = [1h, {g = 2KB}]\n",
        "x = {_a = 1, b = {_c = 2, d = [{_e = 3, f = 4}]}}\n",
        "_only = 1\n",
        "",
        "# just a comment\n",
    ]
    for s in fixed:
        out.append(("fixed", s))
    for _ in range(60):
        # export walk order vs. errors: random set of keys, some failing
        n = g.ri(2, 5)
        lines = []
        for i in range(n):
            k = g.c(["a", "b", "c", "_h", "d", "e"]) + str(i)
            e = g.c(["1", "1 / 0", "nope", "[][0]", "{}.k", "\"s\" + 1", "k0", "len(1)", "true", "[1, 2]",
                     "if true then 1 else nope", "false and nope", "null ?? 3", "{x = 1 / 0}.y"])
            lines.append(f"{k} = {e}")
        if g.p(0.4):
            lines.append(f"assert {g.c(['true', 'false', '1', 'a0 == 1', 'nope', '1 / 0 > 0'])}")
        if g.p(0.2):
            lines.append(g.c(["oops = = 1", "z = \"unterminated", "w = 007"]))
        if g.p(0.15):
            g.R.shuffle(lines)
        out.append(("order", prog(*lines)))
    for _ in range(30):
        # values of every type through export
        v = g.value_src(3)
        out.append(("export", prog(f"v = {v}", "j = to_json(v)")))
    return out


SCHEMAS_STA = """schema Limits {
  cpu: number where $ > 0 = 0.5
  memory: size = 256MiB
}
schema Probe { path: string = "/healthz", interval: duration where $ >= 1s = 10s, ... }
schema Service {
  name: string where len($) > 0 and not matches($, "* *")
  image: string
  replicas: int where $ >= 1 = 1
  port: int where $ > 0 and $ < 65536 = 8080
  protocol: "http" | "grpc" = "http"
  timeout: duration = 30s
  env: map<string> = {}
  limits: Limits = {}
  probe?: Probe
  tags: list<string> = []
}
"""


def area_integration(g: Gen):
    """Realistic multi-file service configurations combining most features."""
    out = []
    for _ in range(170):
        files = {"lib/schemas.sta": SCHEMAS_STA}
        env = g.c(["dev", "staging", "prod"])
        region = g.c(["eu-west-1", "us-east-2", "ap-south-1"])
        env_lines = [f"env = {q(env)}", f"region = {q(region)}", f"replica_factor = {g.ri(1, 4)}",
                     f"version = \"{g.ri(1, 3)}.{g.ri(0, 9)}.{g.ri(0, 20)}\""]
        if g.p(0.4):
            env_lines.append(f"debug = {g.c(['true', 'false'])}")
        if g.p(0.3):
            env_lines.append(f"timeout_scale = {g.c(['1', '2', '1.5', '0.5'])}")
        files[f"env/{env}.sta"] = prog(*env_lines)
        svcs = g.R.sample(["api", "worker", "web", "billing", "search", "auth"], g.ri(1, 3))
        main = ['@import "lib/schemas.sta" as s', f'@include "env/{env}.sta"', "", "let registry = \"registry.internal\""]
        if g.p(0.3):
            main.append("replica_factor ?= 1")
        for name in svcs:
            body = [f"name = {q(name)}", "image = \"${registry}/${name}:${version}\""]
            if g.p(0.6):
                body.append(f"replicas = {g.ri(1, 3)} * replica_factor")
            def rare(good, bad, p=0.15):
                return bad if g.p(p) else good
            if g.p(0.4):
                body.append("port = " + g.c(["8080", "9090", "443", "8000 + 1", rare("8443", g.c(["70000", "0"]))]))
            if g.p(0.3):
                body.append("protocol = " + g.c(['"grpc"', '"http"', rare('"grpc"', '"https"')]))
            if g.p(0.4):
                body.append(g.c(["timeout = 45s", "timeout = 30s * (root?.timeout_scale ?? 1)", "timeout = 2m",
                                 rare("timeout = 1m30s", g.c(['timeout = "30s"', "timeout = 30s * timeout_scale"]))]))
            if g.p(0.4):
                body.append(g.c(['env { LOG_LEVEL = if root?.debug ?? false then "debug" else "info" }',
                                 "env.REGION = region", 'env = {for k in ["A", "B"]: k => lower(k)}',
                                 "env.PORT = string(8080)", rare('env.ENV = root.env', g.c(["env.PORT = port", "env.ENV = env"]))]))
            if g.p(0.4):
                body.append(g.c(["limits { cpu = 0.25 * replica_factor }", "limits.memory = 512MiB",
                                 rare("limits { cpu = 1, memory = 1GiB }", "limits { cpu = 0, memory = 1GiB }"),
                                 "limits = { memory = 128MiB }",
                                 rare("limits.cpu = 1.5", "limits { cpu = 0.25 * replicas }")]))
            if g.p(0.25):
                body.append(g.c(["probe {}", rare("probe { interval = 5s }", "probe { interval = 500ms }", 0.3),
                                 'probe { path = "/ready", extra = 1 }']))
            if g.p(0.3):
                body.append(g.c(["tags = [root.env, region]", 'tags += ["team-${name}"]', rare("tags = [region]", "tags = [region, 1]")]))
            ann = "s.Service" if g.p(0.96) else g.c(["Service", "s.Svc"])
            main.append(f"services.{name}: {ann} {{")
            main += ["  " + b for b in body]
            main.append("}")
        if g.p(0.5):
            first = svcs[0]
            main.append(g.c([f"services.{first}.replicas = 5", f"services.{first} {{ tags += [\"override\"] }}",
                             f"delete services.{first}.port", f"services.{first}.limits.cpu = 2"]))
        derived = g.R.sample([
            "total_replicas = sum([for n, svc in services: svc.replicas])",
            "total_memory = sum([for n, svc in services: svc.limits.memory * svc.replicas])",
            "endpoints = {for n, svc in services: n => format(\"{}://{}.{}.svc:{}\", svc.protocol, n, region, svc.port)}",
            "names = sort(keys(services))",
            "summary = format(\"{:<8}|{:>3}|{:.1}\", env, len(services), sum([for n, svc in services: svc.limits.cpu]))",
            "slowest = max([for n, svc in services: svc.timeout])",
            "_hosts = [for n, svc in services for i in range(svc.replicas): \"${n}-${i}\"]\nhost_count = len(_hosts)",
            "images = unique([for n, svc in services: split(svc.image, \":\")[1]])",
            "grpc = [for n, svc in services if svc.protocol == \"grpc\": n]",
            "manifest = to_json(services)",
            f"first_port = services.{svcs[0]}.port",
            f"first_env = services.{svcs[0]}?.env?.LOG_LEVEL ?? \"none\"",
        ], g.ri(1, 3))
        main += derived
        if g.p(0.4):
            main.append(g.c(["assert len(services) > 0", "assert all([for n, svc in services: svc.replicas <= 6]) "
                             "else \"too many replicas\"", "assert env in [\"dev\", \"staging\", \"prod\"]"]))
        files["main.sta"] = prog(*main)
        out.append(("service", files))
    return out


def area_edge(g: Gen):
    """Fuzz of the subtlest parts of the model: navigation vs materialization, laziness, precedence of errors,
    rounding ties, scoping corners and the clarified edge rules."""
    out = []
    fixed = [
        "true-1 = 5\nx = true-1\n", "x = 1\ny = true-x\n", "not-x = 1\nin-place = 2\nr = not-x + in-place\n",
        "x = 1h05m\n", "x = duration(\"1h05m\")\n", "x = 1.5h30m\n", "x = 0.0005s\n", "x = 1.0005s\n",
        "x = \"${ }\"\n", "x = 1B * -0.4\n", "x = 1B * -0.6\n", "x = 3B / -4\n", "x = 2B / 4\n", "x = 3B / 2\n",
        "x = 5ms / 2\ny = 7ms / 2\nz = 1ms * 0.5\nw = 3ms * 0.5\n", "x = 1KB / 3 * 3\n",
        "x: (int?) where $ > 0 = null\n", "x: (int where $ > 0)? = null\n", "x: int? where $ > 0 = null\n",
        "x: (int)? where $ > 0 = null\n", "x: (int | null) where $ > 0 = null\n",
        "schema S extends Nope { a: int }\nx: S = 5\n", "schema S extends S { a: int }\nx: S = 5\n",
        "x = format(\"{:.2} {\", \"x\")\n", "x = format(\"{} {\", [1])\n", "x = format(\"{5:.2}\", 1)\n",
        "x = format(\"{:q} {5}\", 1)\n", "x = format(\"{0:q}\", [1])\n",
        "x = \"${[1]}${1 / 0}\"\n", "x = \"${1 / 0}${[1]}\"\n",
        "x = a.\"k${1}\"\na = {k1 = 1}\n", "a = {\"k\" = 1}\nx = a.'k'\ny = a.\"\"\"\n  k\n  \"\"\"\n",
        "x = \"\"\"\n  say \"hi\"\n  \"\"\"\n",
        "@import \"a.sta\" as m\nm = 1\nx: m.S = {}\n",
        "_p = 80\n_p.n = 1\nx = _p.n\n", "_p = 80\n_p.n = 1\nx = _p\n", "p = 80\np.n = 1\nx = 1\n",
        "a: map { b = 1, c = a.b }\n", "a { b = 1, c = a.b }\n", "a: map { b = 1 }\nc = a.b\n",
        "schema S { a: int = 1 }\nv: S { b = a }\n", "schema S { a: int = 1, ... }\nv: S { b = 2 }\nw = v.a + v.b\n",
        "b = {x = 1}\nb.y.z = 1\n", "b = {x = 1}\ndelete b.y.z\n", "b = merge({x = {}}, {})\nb.x.y += [1]\n",
        "x = [for a in [1]: {a = 2, b = a}]\n", "x = [for a in [1]: {let a = 3, b = a}]\n",
        "a = 5\nx = {for a in [\"k\"]: a => {b = a}}\n", "x = [for v in [1]: [for v in [2]: v]]\n",
        "x = [for k in [\"q\"]: root[k]]\nq = 9\n",
        "let a = 1\nlet a = 2\n@include \"missing.sta\"\n", "@include \"missing.sta\"\nlet a = 1\nlet a = 2\n",
        "@include \"missing.sta\"\nsvc { @import \"x.sta\" as y }\n", "@include \"missing.sta\"\nx = {let a = 1, let a = 2}\n",
        "@include \"missing.sta\"\nschema S {}\nschema S {}\n", "schema S {}\nschema S {}\n@include \"missing.sta\"\n",
        "@include \"missing.sta\"\nx = 007\n",
    ]
    for src in fixed:
        files = {"main.sta": src}
        if "a.sta" in src:
            files["a.sta"] = "schema S { q: int = 1 }\n"
        out.append(("fixed", files))
    forms = ["a.p", "a[\"p\"]", "a?.p", "(a).p", "len(a)", "keys(a)", "a == a", "root.a.p", "a.q", "a._h",
             "[for k in a: k]", "has(a, \"p\")", "to_json(a)", "a.missing", "a?.missing", "a[0]", "{x = a}.x.p"]
    for _ in range(140):
        # self/sibling references inside a structure, defined in various ways
        hdef = g.c(["1", "1", "2 * p", "1 / 0", "a.p", "len(a)" if g.p(0.3) else "1", "nope" if g.p(0.2) else "3"])
        q = g.c(forms)
        how = g.R.random()
        if how < 0.35:
            src = f"a {{ p = 1, _h = {hdef}, q = {q} }}\n"
        elif how < 0.5:
            src = f"a = {{ p = 1, _h = {hdef}, q = {q} }}\n"
        elif how < 0.6:
            src = f"a = ({{ p = 1, _h = {hdef}, q = {q} }})\n"
        elif how < 0.75:
            src = f"a: map {{ p = 1, _h = {hdef}, q = {q} }}\n"
        elif how < 0.9:
            src = f"base = {{ p = 1, _h = {hdef} }}\na = base\na.q = {q}\n"
        else:
            src = f"a {{ p = 1, _h = {hdef} }}\nr = {q}\n"
        if g.p(0.3):
            src += g.c(["b = a\n", f"c = {g.c(forms)}\n", "a.p = 2\n", "delete a.p\n", "a._h = 0\n"])
        out.append(("navigation", src))
    for _ in range(70):
        # rounding ties and canonical forms
        e = g.c([
            f"round({g.ri(-9, 9)}.5)", f"round({g.ri(-9, 9)}.{g.c(['25', '35', '125', '005'])}, {g.ri(1, 2)})",
            f"round({g.ri(-999, 999)}5, -1)", f"{g.ri(1, 9)}ms / 2", f"{g.ri(1, 99)}ms * {g.c(['0.5', '1.5', '2.5', '0.25'])}",
            f"{g.ri(1, 99)}B / {g.c([2, 4, 8])}", f"{g.ri(1, 99)}B * {g.c(['0.5', '1.5', '0.25', '2.5'])}",
            f"format(\"{{:.{g.ri(0, 2)}}}\", {g.ri(-9, 9)}.{g.c(['5', '05', '25', '125', '995', '005'])})",
            f"{g.ri(1, 9)} / {g.c(['3.0', '7.0', '6.0', '1.6'])}", f"-{g.ri(1, 9)} / {g.ri(2, 4)}",
            f"-{g.ri(1, 9)}.5 % {g.c(['2', '-2', '0.75'])}", f"{g.ri(1, 9)} % -{g.ri(2, 4)}",
            f"floor(-{g.ri(0, 9)}.5)", f"ceil(-{g.ri(0, 9)}.5)", f"int(-{g.ri(0, 9)}.9)",
            f"1d / {g.c([7, 3, 9, 11])}", f"1KiB / {g.c([3, 7, 9, 6])}", f"10s / 3s", f"1GiB / 1GB",
        ])
        out.append(("rounding", prog(f"x = {e}", "s = string(x)")))
    for _ in range(60):
        # several errors in one document: which one is reported
        lines = []
        errs = ["1 / 0", "nope", "[][0]", "{}.k", "\"s\" + 1", "x1 + 1"]
        for i in range(g.ri(2, 4)):
            k = g.c(["x", "_h", "y", "s"]) + str(i)
            r = g.R.random()
            if r < 0.3:
                lines.append(f"{k} = {g.c(errs)}")
            elif r < 0.5:
                lines.append(f"{k} {{ a = {g.c(errs + ['1'])}, _b = {g.c(errs)}, c = {g.c(errs + ['2'])} }}")
            elif r < 0.65:
                lines.append(f"{k} = [{g.c(errs + ['1'])}, {g.c(errs)}]")
            elif r < 0.8:
                lines.append(f"{k}: int = {g.c(['\"s\"', '1', '2.5'])}")
            else:
                lines.append(f"assert {g.c(['false', '1', 'nope', 'true'])}")
        if g.p(0.12):
            lines.insert(g.ri(0, len(lines)), g.c(["let z = 1\nlet z = 2", "@include \"missing.sta\"", "q = 08"]))
        out.append(("precedence", prog(*lines)))
    return out


AREAS = [
    ("lexical", area_lexical), ("numbers", area_numbers), ("strings", area_strings), ("units", area_units),
    ("structure", area_structure), ("scoping", area_scoping), ("operators", area_operators),
    ("comprehensions", area_comprehensions), ("builtins_str", area_builtins_str),
    ("builtins_coll", area_builtins_coll), ("builtins_conv", area_builtins_conv), ("format", area_format),
    ("modules", area_modules), ("schemas", area_schemas), ("assert_export", area_assert_errors),
    ("integration", area_integration), ("edge", area_edge),
]


def build(ref, max_out=20000):
    cases = []
    seen = set()
    stats = {"crash": 0, "dup": 0, "too_large": 0}
    for ai, (area, fn) in enumerate(AREAS):
        g = Gen(20261205 + 1000 * ai)
        for tmpl, src in fn(g):
            files = src if isinstance(src, dict) else {"main.sta": src}
            key = json.dumps([files, "main.sta"], sort_keys=True)
            if key in seen:
                stats["dup"] += 1
                continue
            seen.add(key)
            try:
                exp = ref.run_case(files, "main.sta")
            except Exception:  # noqa: BLE001 - reference crash: the case is not well-defined, drop it
                stats["crash"] += 1
                continue
            if len(exp) > max_out:
                stats["too_large"] += 1
                continue
            cases.append({"area": area, "template": tmpl, "files": files, "entry": "main.sta", "expected": exp})
    return cases, stats


def split(cases, seed=20261205):
    groups: dict[tuple, list] = {}
    for c in cases:
        groups.setdefault((c["area"], c["template"]), []).append(c)
    rng = random.Random(seed)
    for key in sorted(groups):
        grp = groups[key]
        rng.shuffle(grp)
        half = len(grp) // 2 + (1 if len(grp) % 2 and rng.random() < 0.5 else 0)
        for i, c in enumerate(grp):
            c["split"] = "public" if i < half else "hidden"


def main() -> None:
    ref = load_ref()
    cases, stats = build(ref)
    drop_path = DATA / "crosscheck_drop.json"
    dropped = 0
    if drop_path.exists():
        drop = set(json.loads(drop_path.read_text())["drop"])
        before = len(cases)
        cases = [c for c in cases if json.dumps([c["files"], c["entry"]], sort_keys=True) not in drop]
        dropped = before - len(cases)
    split(cases)
    for i, c in enumerate(cases):
        c["id"] = i
    (DATA / "cases.json.gz").write_bytes(gzip.compress(json.dumps(cases, ensure_ascii=False).encode(), mtime=0))
    by_area: dict[str, list[int]] = {}
    for c in cases:
        a = by_area.setdefault(c["area"], [0, 0, 0])
        a[0 if c["split"] == "public" else 1] += 1
        a[2] += c["expected"].startswith("error:")
    print(f"{len(cases)} cases ({stats}, cross-check dropped {dropped})")
    for k, (p, h, e) in by_area.items():
        print(f"  {k:16s} public {p:4d}  hidden {h:4d}  errors {e:4d}")


if __name__ == "__main__":
    main()
