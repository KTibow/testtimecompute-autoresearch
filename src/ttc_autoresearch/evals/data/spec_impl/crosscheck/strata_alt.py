"""Clean-room implementation of the Strata 1.2 configuration language (from SPEC.md only).

API:
    class StrataError(Exception)  -- .code is one of the E_* codes of spec section 12.1
    evaluate(files: dict[str, str], entry: str) -> str
"""
from __future__ import annotations

import math
import re
import sys
import threading
from fractions import Fraction

try:
    sys.set_int_max_str_digits(0)
except AttributeError:  # pragma: no cover
    pass


class StrataError(Exception):
    def __init__(self, code: str, msg: str = ""):
        super().__init__(f"{code}: {msg}" if msg else code)
        self.code = code


def _err(code, msg=""):
    raise StrataError(code, msg)


def syn(msg="syntax error"):
    raise StrataError("E_SYNTAX", msg)


# ----------------------------------------------------------------------------------------------
# Values
# ----------------------------------------------------------------------------------------------

class Dec:
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = Fraction(v)

    def __repr__(self):
        return f"Dec({dec_str(self.v)})"


class Dur:
    __slots__ = ("ms",)

    def __init__(self, ms):
        self.ms = ms

    def __repr__(self):
        return f"Dur({dur_str(self.ms)})"


class Size:
    __slots__ = ("b",)

    def __init__(self, b):
        self.b = b

    def __repr__(self):
        return f"Size({self.b})"


def kind(v):
    if v is None:
        return "null"
    t = type(v)
    if t is bool:
        return "bool"
    if t is int:
        return "int"
    if t is Dec:
        return "decimal"
    if t is str:
        return "string"
    if t is Dur:
        return "duration"
    if t is Size:
        return "size"
    if t is list:
        return "list"
    if t is dict:
        return "map"
    raise AssertionError(f"bad value {v!r}")


def is_num(v):
    t = type(v)
    return t is int or t is Dec


def F(v):
    return Fraction(v) if type(v) is int else v.v


def dec_str(f: Fraction) -> str:
    n, d = f.numerator, f.denominator
    a = b = 0
    dd = d
    while dd % 2 == 0:
        dd //= 2
        a += 1
    while dd % 5 == 0:
        dd //= 5
        b += 1
    if dd != 1:
        raise AssertionError("non-decimal fraction")
    k = max(a, b)
    m = n * (10 ** k // d)
    sign = "-" if m < 0 else ""
    s = str(abs(m)).rjust(k + 1, "0")
    if k:
        ip, fp = s[:-k], s[-k:]
    else:
        ip, fp = s, ""
    fp = fp.rstrip("0") or "0"
    if m == 0:
        sign = ""
    return sign + ip + "." + fp


def dur_str(ms: int) -> str:
    if ms == 0:
        return "0s"
    sign = "-" if ms < 0 else ""
    m = abs(ms)
    d, r = divmod(m, 86400000)
    h, r = divmod(r, 3600000)
    mi, r = divmod(r, 60000)
    s, x = divmod(r, 1000)
    out = []
    for val, u in ((d, "d"), (h, "h"), (mi, "m"), (s, "s"), (x, "ms")):
        if val:
            out.append(f"{val}{u}")
    return sign + "".join(out)


BIN_UNITS = [("TiB", 1024 ** 4), ("GiB", 1024 ** 3), ("MiB", 1024 ** 2), ("KiB", 1024)]
DEC_UNITS = [("TB", 10 ** 12), ("GB", 10 ** 9), ("MB", 10 ** 6), ("KB", 1000)]


def size_str(b: int) -> str:
    if b == 0:
        return "0B"
    for u, m in BIN_UNITS:
        if b % m == 0:
            return f"{b // m}{u}"
    for u, m in DEC_UNITS:
        if b % m == 0:
            return f"{b // m}{u}"
    return f"{b}B"


def conv(v) -> str:
    """String conversion of spec 3.3."""
    t = type(v)
    if v is None:
        return "null"
    if t is bool:
        return "true" if v else "false"
    if t is int:
        return str(v)
    if t is Dec:
        return dec_str(v.v)
    if t is str:
        return v
    if t is Dur:
        return dur_str(v.ms)
    if t is Size:
        return size_str(v.b)
    _err("E_TYPE", "cannot convert list/map to string")


def jstr(s: str) -> str:
    out = ['"']
    for ch in s:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\r":
            out.append("\\r")
        elif ord(ch) < 0x20:
            out.append("\\u%04x" % ord(ch))
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def jexport(v) -> str:
    t = type(v)
    if v is None:
        return "null"
    if t is bool:
        return "true" if v else "false"
    if t is int:
        return str(v)
    if t is Dec:
        return dec_str(v.v)
    if t is str:
        return jstr(v)
    if t is Dur:
        return jstr(dur_str(v.ms))
    if t is Size:
        return str(v.b)
    if t is list:
        return "[" + ",".join(jexport(x) for x in v) + "]"
    if t is dict:
        return "{" + ",".join(jstr(k) + ":" + jexport(x) for k, x in v.items() if not k.startswith("_")) + "}"
    raise AssertionError


def deq(a, b) -> bool:
    if is_num(a) and is_num(b):
        return F(a) == F(b)
    ta, tb = type(a), type(b)
    if ta is not tb:
        return False
    if a is None:
        return True
    if ta is bool or ta is str:
        return a == b
    if ta is Dur:
        return a.ms == b.ms
    if ta is Size:
        return a.b == b.b
    if ta is list:
        return len(a) == len(b) and all(deq(x, y) for x, y in zip(a, b))
    if ta is dict:
        if len(a) != len(b) or set(a) != set(b):
            return False
        return all(deq(a[k], b[k]) for k in a)
    return False


def ord_cat(v):
    t = type(v)
    if t is int or t is Dec:
        return "num"
    if t is str:
        return "str"
    if t is Dur:
        return "dur"
    if t is Size:
        return "size"
    return None


def ord_key(v):
    t = type(v)
    if t is int:
        return v
    if t is Dec:
        return v.v
    if t is str:
        return v
    if t is Dur:
        return v.ms
    return v.b


def compare(a, b) -> int:
    ca, cb = ord_cat(a), ord_cat(b)
    if ca is None or ca != cb:
        _err("E_TYPE", "values are not ordered")
    ka, kb = ord_key(a), ord_key(b)
    return -1 if ka < kb else (1 if ka > kb else 0)


# ----------------------------------------------------------------------------------------------
# Lexer
# ----------------------------------------------------------------------------------------------

KEYWORDS = {"true", "false", "null", "if", "then", "else", "for", "in", "let", "and", "or", "not",
            "root", "assert", "delete", "schema", "where", "extends"}
PUNCT2 = {"??", "?.", "?=", "+=", "==", "!=", "<=", ">=", "=>"}
PUNCT1 = set("{}[](),;:.?=<>+-*/%|$")
DIGITS = set("0123456789")
HEXD = set("0123456789abcdefABCDEF")
OCTD = set("01234567")
BIND = set("01")

DUR_UNITS = {"w": 604800000, "d": 86400000, "h": 3600000, "m": 60000, "s": 1000, "ms": 1}
DUR_ORDER = ["w", "d", "h", "m", "s", "ms"]
SIZE_UNITS = {"B": 1, "KB": 1000, "MB": 10 ** 6, "GB": 10 ** 9, "TB": 10 ** 12,
              "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3, "TiB": 1024 ** 4}


def is_letter(c):
    return ("a" <= c <= "z") or ("A" <= c <= "Z")


def is_digit(c):
    return "0" <= c <= "9"


def is_idchar(c):
    return is_letter(c) or is_digit(c) or c == "_"


class Tok:
    __slots__ = ("k", "v", "interp")

    def __init__(self, k, v, interp=False):
        self.k = k
        self.v = v
        self.interp = interp

    def __repr__(self):
        return f"Tok({self.k},{self.v!r})"


def scan_digits(s, j, digs):
    n = len(s)
    j += 1
    while j < n:
        c = s[j]
        if c in digs:
            j += 1
        elif c == "_":
            if j + 1 < n and s[j + 1] in digs:
                j += 2
            else:
                syn("misplaced underscore in number")
        else:
            break
    return j


def scan_decint(s, j):
    n = len(s)
    if j >= n or not is_digit(s[j]):
        syn("digit expected")
    if s[j] == "0":
        j += 1
        if j < n and (is_digit(s[j]) or s[j] == "_"):
            syn("leading zero")
        return j
    return scan_digits(s, j, DIGITS)


def scan_frac(s, j):
    if j + 1 < len(s) and s[j] == "." and is_digit(s[j + 1]):
        k = scan_digits(s, j + 1, DIGITS)
        return s[j + 1:k].replace("_", ""), k
    return None, j


def check_follow(s, j):
    if j < len(s) and (is_idchar(s[j]) or s[j] == "."):
        syn("invalid character after numeric literal")


def frac_value(ip, fp):
    if fp is None:
        return Fraction(int(ip))
    return Fraction(int(ip + fp), 10 ** len(fp))


def validate_units(comps):
    units = [u for _, u in comps]
    if all(u in DUR_UNITS for u in units):
        idx = [DUR_ORDER.index(u) for u in units]
        for a, b in zip(idx, idx[1:]):
            if not a < b:
                syn("duration units out of order")
        total = sum((v * DUR_UNITS[u] for v, u in comps), Fraction(0))
        if total.denominator != 1:
            syn("duration is not a whole number of milliseconds")
        return "dur", int(total)
    if len(comps) == 1 and units[0] in SIZE_UNITS:
        v, u = comps[0]
        total = v * SIZE_UNITS[u]
        if total.denominator != 1:
            syn("size is not a whole number of bytes")
        return "size", int(total)
    syn("invalid unit")


def scan_num_literal(s, i):
    """Scan a numeric/duration/size literal at s[i] (a digit). Returns (kind, value, end)."""
    n = len(s)
    if s[i] == "0" and i + 1 < n and s[i + 1] in "xob":
        digs, base = {"x": (HEXD, 16), "o": (OCTD, 8), "b": (BIND, 2)}[s[i + 1]]
        j = i + 2
        if j >= n or s[j] not in digs:
            syn("bad prefixed literal")
        j = scan_digits(s, j, digs)
        check_follow(s, j)
        return "int", int(s[i + 2:j].replace("_", ""), base), j
    j = scan_decint(s, i)
    ip = s[i:j].replace("_", "")
    fp, j = scan_frac(s, j)
    if j < n and s[j] in "eE":
        k = j + 1
        if k < n and s[k] in "+-":
            k += 1
        if k < n and is_digit(s[k]):
            while k < n and is_digit(s[k]):
                k += 1
            exp = int(s[j + 1:k])
            val = frac_value(ip, fp) * (Fraction(10) ** exp)
            check_follow(s, k)
            return "dec", val, k
    if j < n and is_letter(s[j]):
        comps = []
        num = frac_value(ip, fp)
        while True:
            k = j
            while k < n and is_letter(s[k]):
                k += 1
            comps.append((num, s[j:k]))
            j = k
            if j < n and is_digit(s[j]):
                st = j
                j = scan_decint(s, j)
                ip2 = s[st:j].replace("_", "")
                fp2, j = scan_frac(s, j)
                if not (j < n and is_letter(s[j])):
                    syn("duration component without unit")
                num = frac_value(ip2, fp2)
                continue
            break
        check_follow(s, j)
        k2, val = validate_units(comps)
        return k2, val, j
    check_follow(s, j)
    if fp is None:
        return "int", int(ip), j
    return "dec", frac_value(ip, fp), j


def scan_str(s, i, quoted):
    """Process string content starting at s[i]. quoted: stop at an unescaped '"'.
    Returns (parts, has_interp, end). parts: list of str and token lists."""
    parts = []
    buf = []
    hi = False
    n = len(s)
    while True:
        if i >= n:
            if quoted:
                syn("unterminated string")
            break
        c = s[i]
        if quoted and c == '"':
            i += 1
            break
        if quoted and c == "\n":
            syn("newline in string")
        if c == "\\":
            i += 1
            if i >= n:
                syn("bad escape")
            e = s[i]
            if e == '"' or e == "\\":
                buf.append(e)
                i += 1
            elif e == "n":
                buf.append("\n")
                i += 1
            elif e == "t":
                buf.append("\t")
                i += 1
            elif e == "r":
                buf.append("\r")
                i += 1
            elif e == "$":
                buf.append("$")
                i += 1
            elif e == "u":
                i += 1
                if i >= n or s[i] != "{":
                    syn("bad \\u escape")
                i += 1
                st = i
                while i < n and s[i] in HEXD:
                    i += 1
                hx = s[st:i]
                if i >= n or s[i] != "}" or not (1 <= len(hx) <= 6):
                    syn("bad \\u escape")
                i += 1
                cp = int(hx, 16)
                if cp > 0x10FFFF or 0xD800 <= cp <= 0xDFFF:
                    syn("bad code point")
                buf.append(chr(cp))
            else:
                syn("bad escape")
        elif c == "$" and i + 1 < n and s[i + 1] == "{":
            if buf:
                parts.append("".join(buf))
                buf = []
            toks, i = tokenize(s, i + 2, True)
            if len(toks) == 1:
                syn("empty interpolation")
            parts.append(toks)
            hi = True
        else:
            buf.append(c)
            i += 1
    if buf or not parts:
        parts.append("".join(buf))
    return parts, hi, i


def lex_multiline(s, i):
    n = len(s)
    j = i + 3
    if j >= n or s[j] != "\n":
        syn('""" must be followed by a newline')
    j += 1
    lines = []
    while True:
        if j > n:
            syn("unterminated multi-line string")
        e = s.find("\n", j)
        line = s[j:e] if e >= 0 else s[j:]
        stripped = line.lstrip(" \t")
        if stripped.startswith('"""'):
            ind = line[:len(line) - len(stripped)]
            end = j + len(ind) + 3
            break
        lines.append(line)
        if e < 0:
            syn("unterminated multi-line string")
        j = e + 1
    out = []
    for L in lines:
        if L.strip(" \t") == "":
            out.append("")
        elif L.startswith(ind):
            out.append(L[len(ind):])
        else:
            syn("bad indentation in multi-line string")
    joined = "\n".join(out)
    parts, hi, _ = scan_str(joined, 0, False)
    return Tok("str", parts, hi), end


def tokenize(s, i=0, interp=False):
    toks = []
    n = len(s)
    depth = 0
    while True:
        while i < n:
            c = s[i]
            if c == " " or c == "\t" or c == "\r":
                i += 1
            elif c == "\n":
                if interp:
                    syn("newline in interpolation")
                i += 1
            elif c == "#" or (c == "/" and i + 1 < n and s[i + 1] == "/"):
                if interp:
                    syn("comment in interpolation")
                j = s.find("\n", i)
                i = n if j < 0 else j
            elif c == "/" and i + 1 < n and s[i + 1] == "*":
                if interp:
                    syn("comment in interpolation")
                j = s.find("*/", i + 2)
                if j < 0:
                    syn("unterminated block comment")
                i = j + 2
            else:
                break
        if i >= n:
            if interp:
                syn("unterminated interpolation")
            toks.append(Tok("eof", None))
            return toks, i
        c = s[i]
        if interp and c == "}" and depth == 0:
            toks.append(Tok("eof", None))
            return toks, i + 1
        if is_letter(c) or c == "_":
            j = i + 1
            while j < n and (is_idchar(s[j]) or (s[j] == "-" and j + 1 < n and is_idchar(s[j + 1]))):
                j += 1
            w = s[i:j]
            toks.append(Tok("kw" if w in KEYWORDS else "id", w))
            i = j
            continue
        if is_digit(c):
            k, v, i = scan_num_literal(s, i)
            if k == "dec":
                v = Dec(v)
            elif k == "dur":
                v = Dur(v)
            elif k == "size":
                v = Size(v)
            toks.append(Tok("num", v))
            continue
        if c == '"':
            if s.startswith('"""', i):
                tok, i = lex_multiline(s, i)
            else:
                parts, hi, i = scan_str(s, i + 1, True)
                tok = Tok("str", parts, hi)
            toks.append(tok)
            continue
        if c == "'":
            j = i + 1
            buf = []
            while True:
                if j >= n:
                    syn("unterminated raw string")
                ch = s[j]
                if ch == "\n":
                    syn("newline in raw string")
                if ch == "'":
                    if j + 1 < n and s[j + 1] == "'":
                        buf.append("'")
                        j += 2
                        continue
                    j += 1
                    break
                buf.append(ch)
                j += 1
            toks.append(Tok("str", ["".join(buf)], False))
            i = j
            continue
        if c == "@":
            j = i + 1
            while j < n and (is_idchar(s[j]) or (s[j] == "-" and j + 1 < n and is_idchar(s[j + 1]))):
                j += 1
            w = s[i + 1:j]
            if w not in ("import", "include"):
                syn("bad directive")
            toks.append(Tok("dir", w))
            i = j
            continue
        if s.startswith("...", i):
            toks.append(Tok("p", "..."))
            i += 3
            continue
        two = s[i:i + 2]
        if two in PUNCT2:
            toks.append(Tok("p", two))
            i += 2
            continue
        if c in PUNCT1:
            if interp:
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
            toks.append(Tok("p", c))
            i += 1
            continue
        syn(f"unexpected character {c!r}")


# ----------------------------------------------------------------------------------------------
# Parser
# ----------------------------------------------------------------------------------------------

PRIM_TYPES = {"any", "bool", "int", "decimal", "number", "string", "duration", "size"}
RESERVED_SCHEMA = PRIM_TYPES | {"null", "list", "map"}
CMP_OPS = {"==", "!=", "<", "<=", ">", ">="}
CHAIN = {"ident", "root", "member", "index"}


class Parser:
    def __init__(self, toks, in_where=False):
        self.t = toks
        self.i = 0
        self.in_where = in_where

    def peek(self, o=0):
        j = self.i + o
        if j >= len(self.t):
            return self.t[-1]
        return self.t[j]

    def next(self):
        t = self.t[self.i]
        if self.i < len(self.t) - 1:
            self.i += 1
        return t

    def is_p(self, v, o=0):
        t = self.peek(o)
        return t.k == "p" and t.v == v

    def is_kw(self, v, o=0):
        t = self.peek(o)
        return t.k == "kw" and t.v == v

    def expect_p(self, v):
        if not self.is_p(v):
            syn(f"expected {v!r}, got {self.peek()!r}")
        self.next()

    def expect_kw(self, v):
        if not self.is_kw(v):
            syn(f"expected {v!r}")
        self.next()

    def expect_ident(self):
        t = self.peek()
        if t.k != "id":
            syn(f"identifier expected, got {t!r}")
        self.next()
        return t.v

    def plain_string(self):
        t = self.peek()
        if t.k != "str" or t.interp:
            syn("plain string literal expected")
        self.next()
        return "".join(t.v)

    def is_sep(self):
        return self.is_p(",") or self.is_p(";")

    # ---- statements ----
    def parse_file(self):
        body = self.parse_body("file")
        if self.peek().k != "eof":
            syn("unexpected token")
        return body

    def parse_body(self, ctx):
        stmts = []
        lets = set()
        if self.is_sep():
            syn("leading separator")
        while not (self.peek().k == "eof" or self.is_p("}")):
            st = self.parse_stmt(ctx)
            if st[0] == "let":
                if st[1] in lets:
                    syn("duplicate let")
                lets.add(st[1])
            stmts.append(st)
            if self.is_sep():
                self.next()
                if self.is_sep():
                    syn("double separator")
        return stmts

    def parse_path(self):
        t = self.peek()
        if t.k == "id":
            keys = [t.v]
            self.next()
        elif t.k == "str":
            keys = [self.plain_string()]
        else:
            syn(f"statement expected, got {t!r}")
        while self.is_p("."):
            self.next()
            keys.append(self.parse_name())
        return keys

    def parse_name(self):
        t = self.peek()
        if t.k in ("id", "kw"):
            self.next()
            return t.v
        if t.k == "str":
            return self.plain_string()
        syn("name expected")

    def parse_stmt(self, ctx):
        t = self.peek()
        if t.k == "kw":
            if t.v == "let":
                self.next()
                name = self.expect_ident()
                self.expect_p("=")
                return ("let", name, self.parse_expr())
            if t.v == "assert":
                if ctx == "map":
                    syn("assert inside a map literal")
                self.next()
                e = self.parse_expr()
                if self.is_kw("else"):
                    self.next()
                    self.plain_string()
                return ("assert", e)
            if t.v == "delete":
                self.next()
                return ("delete", self.parse_path())
            if t.v == "schema":
                if ctx != "file":
                    syn("schema not at the top level of the file")
                return self.parse_schema()
            syn(f"unexpected keyword {t.v}")
        if t.k == "dir":
            if ctx == "map":
                syn("directive inside a map literal")
            if t.v == "import" and ctx != "file":
                syn("@import not at the top level of the file")
            self.next()
            p = self.plain_string()
            if t.v == "include":
                return ("include", p)
            a = self.peek()
            if not (a.k == "id" and a.v == "as"):
                syn("'as' expected")
            self.next()
            alias = self.expect_ident()
            return ("import", p, alias)
        path = self.parse_path()
        typ = None
        if self.is_p(":"):
            self.next()
            typ = self.parse_type()
        if self.is_p("=") or self.is_p("+=") or self.is_p("?="):
            op = self.next().v
            return ("def", path, typ, op, self.parse_expr())
        if self.is_p("{"):
            self.next()
            body = self.parse_body("map" if ctx == "map" else "block")
            self.expect_p("}")
            return ("block", path, typ, body)
        syn(f"unexpected token {self.peek()!r}")

    def parse_schema(self):
        self.next()
        name = self.expect_ident()
        if name in RESERVED_SCHEMA:
            syn("reserved schema name")
        ext = None
        if self.is_kw("extends"):
            self.next()
            a = self.expect_ident()
            if self.is_p("."):
                self.next()
                b = self.expect_ident()
                ext = (a, b)
            else:
                ext = (None, a)
        self.expect_p("{")
        fields = []
        names = set()
        is_open = False
        if self.is_sep():
            syn("leading separator")
        while not self.is_p("}"):
            if self.is_p("..."):
                if is_open:
                    syn("duplicate ...")
                is_open = True
                self.next()
            else:
                t = self.peek()
                if t.k == "id":
                    fname = t.v
                    self.next()
                elif t.k == "str":
                    fname = self.plain_string()
                else:
                    syn("field name expected")
                opt = False
                if self.is_p("?"):
                    self.next()
                    opt = True
                self.expect_p(":")
                typ = self.parse_type()
                default = None
                if self.is_p("="):
                    if opt:
                        syn("optional field with default")
                    self.next()
                    default = self.parse_expr()
                if fname in names:
                    syn("duplicate field")
                names.add(fname)
                fields.append((fname, typ, default, opt))
            if self.is_sep():
                self.next()
                if self.is_sep():
                    syn("double separator")
        self.expect_p("}")
        return ("schema", name, ext, fields, is_open)

    # ---- types ----
    def parse_type(self):
        alts = [self.parse_alt()]
        while self.is_p("|"):
            self.next()
            alts.append(self.parse_alt())
        if len(alts) == 1:
            return alts[0]
        return ("union", alts)

    def parse_alt(self):
        base = self.parse_tbase()
        opt = False
        if self.is_p("?"):
            self.next()
            opt = True
        where = None
        if self.is_kw("where"):
            self.next()
            save = self.in_where
            self.in_where = True
            where = self.parse_expr()
            self.in_where = save
        if not opt and where is None:
            return base
        return ("alt", base, opt, where)

    def parse_tbase(self):
        t = self.peek()
        if t.k == "id":
            self.next()
            if t.v in PRIM_TYPES:
                return ("prim", t.v)
            if t.v in ("list", "map"):
                param = None
                if self.is_p("<"):
                    self.next()
                    param = self.parse_type()
                    self.expect_p(">")
                return (t.v, param)
            if self.is_p("."):
                self.next()
                n2 = self.expect_ident()
                return ("schema", t.v, n2)
            return ("schema", None, t.v)
        if t.k == "kw":
            if t.v == "null":
                self.next()
                return ("prim", "null")
            if t.v in ("true", "false"):
                self.next()
                return ("lit", t.v == "true")
            syn("type expected")
        if t.k == "str":
            return ("lit", self.plain_string())
        if self.is_p("-"):
            self.next()
            t2 = self.peek()
            if t2.k != "num" or type(t2.v) is not int:
                syn("int literal expected")
            self.next()
            return ("lit", -t2.v)
        if t.k == "num":
            if type(t.v) is not int:
                syn("only int literal types")
            self.next()
            return ("lit", t.v)
        if self.is_p("("):
            self.next()
            ty = self.parse_type()
            self.expect_p(")")
            return ty
        syn("type expected")

    # ---- expressions ----
    def parse_expr(self):
        if self.is_kw("if"):
            self.next()
            c = self.parse_expr()
            self.expect_kw("then")
            a = self.parse_expr()
            self.expect_kw("else")
            b = self.parse_expr()
            return ("if", c, a, b)
        return self.parse_coal()

    def parse_coal(self):
        a = self.parse_or()
        if self.is_p("??"):
            self.next()
            return ("coal", a, self.parse_coal())
        return a

    def parse_or(self):
        a = self.parse_and()
        while self.is_kw("or"):
            self.next()
            a = ("or", a, self.parse_and())
        return a

    def parse_and(self):
        a = self.parse_not()
        while self.is_kw("and"):
            self.next()
            a = ("and", a, self.parse_not())
        return a

    def parse_not(self):
        if self.is_kw("not"):
            self.next()
            return ("not", self.parse_not())
        return self.parse_cmp()

    def cmpop(self):
        t = self.peek()
        if t.k == "p" and t.v in CMP_OPS:
            return t.v, 1
        if t.k == "kw" and t.v == "in":
            return "in", 1
        if t.k == "kw" and t.v == "not" and self.is_kw("in", 1):
            return "not in", 2
        return None, 0

    def parse_cmp(self):
        a = self.parse_add()
        op, n = self.cmpop()
        if op is None:
            return a
        for _ in range(n):
            self.next()
        b = self.parse_add()
        if self.cmpop()[0] is not None:
            syn("chained comparison")
        return ("cmp", op, a, b)

    def parse_add(self):
        a = self.parse_mul()
        while self.is_p("+") or self.is_p("-"):
            op = self.next().v
            a = ("bin", op, a, self.parse_mul())
        return a

    def parse_mul(self):
        a = self.parse_unary()
        while self.is_p("*") or self.is_p("/") or self.is_p("%"):
            op = self.next().v
            a = ("bin", op, a, self.parse_unary())
        return a

    def parse_unary(self):
        if self.is_p("-"):
            self.next()
            return ("neg", self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self):
        node = self.parse_primary()
        while True:
            if self.is_p("."):
                self.next()
                node = ("member", node, self.parse_name(), False)
            elif self.is_p("?."):
                self.next()
                node = ("member", node, self.parse_name(), True)
            elif self.is_p("["):
                self.next()
                if self.is_p(":"):
                    self.next()
                    hi = None if self.is_p("]") else self.parse_expr()
                    self.expect_p("]")
                    node = ("slice", node, None, hi)
                else:
                    e = self.parse_expr()
                    if self.is_p(":"):
                        self.next()
                        hi = None if self.is_p("]") else self.parse_expr()
                        self.expect_p("]")
                        node = ("slice", node, e, hi)
                    else:
                        self.expect_p("]")
                        node = ("index", node, e)
            else:
                return node

    def parse_args(self, close):
        items = []
        while not self.is_p(close):
            items.append(self.parse_expr())
            if self.is_p(","):
                self.next()
            elif not self.is_p(close):
                syn(f"expected ',' or {close!r}")
        self.expect_p(close)
        return items

    def parse_clauses(self):
        clauses = [self.parse_for()]
        while True:
            if self.is_kw("for"):
                clauses.append(self.parse_for())
            elif self.is_kw("if"):
                self.next()
                clauses.append(("if", self.parse_expr()))
            elif self.is_p(":"):
                self.next()
                return clauses
            else:
                syn("comprehension clause expected")

    def parse_for(self):
        self.expect_kw("for")
        v1 = self.expect_ident()
        v2 = None
        if self.is_p(","):
            self.next()
            v2 = self.expect_ident()
            if v2 == v1:
                syn("duplicate loop variable")
        self.expect_kw("in")
        return ("for", v1, v2, self.parse_expr())

    def parse_primary(self):
        t = self.peek()
        k = t.k
        if k == "kw":
            if t.v == "null":
                self.next()
                return ("const", None)
            if t.v == "true":
                self.next()
                return ("const", True)
            if t.v == "false":
                self.next()
                return ("const", False)
            if t.v == "root":
                self.next()
                return ("root",)
            syn(f"unexpected keyword {t.v}")
        if k == "num":
            self.next()
            return ("const", t.v)
        if k == "str":
            self.next()
            if not t.interp:
                return ("const", "".join(t.v))
            parts = []
            for p in t.v:
                if isinstance(p, str):
                    parts.append(p)
                else:
                    sub = Parser(p, self.in_where)
                    e = sub.parse_expr()
                    if sub.peek().k != "eof":
                        syn("bad interpolation")
                    parts.append(e)
            return ("interp", parts)
        if k == "id":
            self.next()
            if self.is_p("("):
                self.next()
                return ("call", t.v, self.parse_args(")"))
            return ("ident", t.v)
        if k == "p":
            if t.v == "$":
                if not self.in_where:
                    syn("$ outside where clause")
                self.next()
                return ("dollar",)
            if t.v == "(":
                self.next()
                e = self.parse_expr()
                self.expect_p(")")
                return ("paren", e)
            if t.v == "[":
                self.next()
                if self.is_kw("for"):
                    cl = self.parse_clauses()
                    v = self.parse_expr()
                    self.expect_p("]")
                    return ("listcomp", cl, v)
                return ("list", self.parse_args("]"))
            if t.v == "{":
                self.next()
                if self.is_kw("for"):
                    cl = self.parse_clauses()
                    ke = self.parse_expr()
                    self.expect_p("=>")
                    ve = self.parse_expr()
                    self.expect_p("}")
                    return ("mapcomp", cl, ke, ve)
                body = self.parse_body("map")
                self.expect_p("}")
                return ("map", body)
        syn(f"unexpected token {t!r}")


# ----------------------------------------------------------------------------------------------
# Runtime structures
# ----------------------------------------------------------------------------------------------

NODOL = object()
MISSING = object()
DELETED = object()
BUSY = 1
DONE = 2


class NavRef:
    __slots__ = ("S",)

    def __init__(self, S):
        self.S = S


class Doc:
    def __init__(self, path):
        self.path = path
        self.root = Structure(None)
        self.schemas = {}
        self.aliases = {}
        self.asserts = []
        self.top = None
        self.state = 0
        self.val = None


class BodyScope:
    __slots__ = ("lets", "struct", "parent", "doc")

    def __init__(self, struct, parent, doc):
        self.lets = {}
        self.struct = struct
        self.parent = parent
        self.doc = doc


class Env:
    __slots__ = ("vars", "dollar", "scope")

    def __init__(self, vars_, dollar, scope):
        self.vars = vars_
        self.dollar = dollar
        self.scope = scope


class Structure:
    __slots__ = ("base", "log", "cur", "ann", "kval", "kstate", "mval", "mstate")

    def __init__(self, base):
        self.base = base
        self.log = []
        self.cur = {}
        self.ann = {}
        self.kval = {}
        self.kstate = {}
        self.mval = None
        self.mstate = 0

    def has_set(self, k):
        d = self.cur.get(k)
        return d is not None and d is not DELETED

    def set(self, k, d):
        self.log.append(("set", k))
        self.cur[k] = d


class ExprDef:
    __slots__ = ("expr", "env", "state", "val")

    def __init__(self, expr, env):
        self.expr = expr
        self.env = env
        self.state = 0
        self.val = None


class AppendDef:
    __slots__ = ("prev", "expr", "env", "state", "val")

    def __init__(self, prev, expr, env):
        self.prev = prev
        self.expr = expr
        self.env = env
        self.state = 0
        self.val = None


class DefaultDef:
    __slots__ = ("inh", "expr", "env", "state", "val")

    def __init__(self, inh, expr, env):
        self.inh = inh
        self.expr = expr
        self.env = env
        self.state = 0
        self.val = None


class Inherited:
    __slots__ = ("S", "k")

    def __init__(self, S, k):
        self.S = S
        self.k = k


class LetDef:
    __slots__ = ("expr", "env", "state", "val")

    def __init__(self, expr, env):
        self.expr = expr
        self.env = env
        self.state = 0
        self.val = None


class SchemaDecl:
    def __init__(self, name, ext, fields, is_open, doc):
        self.name = name
        self.ext = ext
        self.fields = fields
        self.open = is_open
        self.doc = doc


# ----------------------------------------------------------------------------------------------
# Loader
# ----------------------------------------------------------------------------------------------

class Interp:
    def __init__(self, files):
        self.files = files
        self.parsed = {}
        self.docs = {}
        self.loading = []

    def parse(self, path):
        if path in self.parsed:
            return self.parsed[path]
        text = self.files[path].replace("\r\n", "\n")
        toks, _ = tokenize(text)
        ast = Parser(toks).parse_file()
        self.parsed[path] = ast
        return ast

    def resolve(self, cur_file, p):
        if p.startswith("/"):
            segs = []
        else:
            segs = cur_file.split("/")[:-1]
        for seg in p.split("/"):
            if seg == "" or seg == ".":
                continue
            if seg == "..":
                if not segs:
                    _err("E_IMPORT", "path escapes root")
                segs.pop()
            else:
                segs.append(seg)
        r = "/".join(segs)
        if r not in self.files:
            _err("E_IMPORT", f"no such file {r}")
        return r

    def load_doc(self, path):
        if path in self.loading:
            _err("E_IMPORT", "import cycle")
        if path in self.docs:
            return self.docs[path]
        ast = self.parse(path)
        D = Doc(path)
        D.top = BodyScope(D.root, None, D)
        self.loading.append(path)
        self.process(ast, D.top, None, NODOL, path, True)
        self.loading.pop()
        self.docs[path] = D
        return D

    def process(self, stmts, scope, vars_, dollar, file, doc_top):
        for st in stmts:
            self.process_stmt(st, scope, vars_, dollar, file, doc_top)

    def open_path(self, scope, keys):
        S = scope.struct
        sc = scope
        for k in keys:
            S = open_key(S, k)
            sc = BodyScope(S, sc, scope.doc)
        return S, sc

    def process_stmt(self, st, scope, vars_, dollar, file, doc_top):
        tag = st[0]
        doc = scope.doc
        if tag == "let":
            if st[1] in scope.lets:
                syn("duplicate let")
            scope.lets[st[1]] = LetDef(st[2], Env(vars_, dollar, scope))
        elif tag == "def":
            _, path, typ, op, expr = st
            S, sc = self.open_path(scope, path[:-1])
            k = path[-1]
            env = Env(vars_, dollar, sc)
            if typ is not None:
                S.ann.setdefault(k, []).append((typ, env))
            cur = S.cur.get(k)
            exists = cur is not None and cur is not DELETED
            inherited = cur is None and S.base is not None
            if op == "=":
                self.define(S, k, expr, env, True)
            elif op == "+=":
                if exists:
                    S.set(k, AppendDef(cur, expr, env))
                elif inherited:
                    S.set(k, AppendDef(Inherited(S, k), expr, env))
                else:
                    self.define(S, k, expr, env, False)
            else:  # ?=
                if exists:
                    pass
                elif inherited:
                    S.set(k, DefaultDef(Inherited(S, k), expr, env))
                else:
                    self.define(S, k, expr, env, True)
        elif tag == "block":
            _, path, typ, body = st
            S, sc = self.open_path(scope, path[:-1])
            k = path[-1]
            if typ is not None:
                S.ann.setdefault(k, []).append((typ, Env(vars_, dollar, sc)))
            T = open_key(S, k)
            inner = BodyScope(T, sc, doc)
            self.process(body, inner, vars_, dollar, file, False)
        elif tag == "delete":
            S, sc = self.open_path(scope, st[1][:-1])
            k = st[1][-1]
            S.log.append(("del", k))
            S.cur[k] = DELETED
            S.ann.pop(k, None)
        elif tag == "assert":
            doc.asserts.append((st[1], Env(vars_, dollar, scope)))
        elif tag == "include":
            target = self.resolve(file, st[1])
            if target in self.loading:
                _err("E_IMPORT", "include cycle")
            ast = self.parse(target)
            self.loading.append(target)
            self.process(ast, scope, vars_, dollar, target, doc_top)
            self.loading.pop()
        elif tag == "import":
            if not doc_top:
                syn("@import not at top level")
            alias = st[2]
            if alias in doc.aliases:
                syn("duplicate alias")
            target = self.resolve(file, st[1])
            doc.aliases[alias] = self.load_doc(target)
        elif tag == "schema":
            if not doc_top:
                syn("schema not at top level")
            name = st[1]
            if name in doc.schemas:
                syn("duplicate schema")
            doc.schemas[name] = SchemaDecl(name, st[2], st[3], st[4], doc)
        else:
            raise AssertionError(tag)

    def define(self, S, k, expr, env, maplit_rule):
        if maplit_rule and expr[0] == "map":
            T = Structure(None)
            inner = BodyScope(T, env.scope, env.scope.doc)
            self.process(expr[1], inner, env.vars, env.dollar, None, False)
            S.set(k, T)
        else:
            S.set(k, ExprDef(expr, env))


def open_key(S, k):
    d = S.cur.get(k)
    if isinstance(d, Structure):
        return d
    if d is not None and d is not DELETED:
        T = Structure(d)
    elif d is None and S.base is not None:
        T = Structure(Inherited(S, k))
    else:
        T = Structure(None)
    S.set(k, T)
    return T


INTERP: Interp = None  # set per evaluation (evaluation is single-threaded per call)
_local = threading.local()


def interp() -> Interp:
    return _local.interp


# ----------------------------------------------------------------------------------------------
# Evaluation of definitions / structures
# ----------------------------------------------------------------------------------------------

def base_value(S):
    """Value of S's base as a map ({} when no base or a missing inherited key)."""
    if S.base is None:
        return {}
    v = eval_def(S.base)
    if v is MISSING:
        return {}
    if type(v) is not dict:
        _err("E_TYPE", "base of a structure is not a map")
    return v


def eval_def(d):
    if isinstance(d, Structure):
        return materialize(d)
    if isinstance(d, Inherited):
        return base_value(d.S).get(d.k, MISSING)
    if d.state == DONE:
        return d.val
    if d.state == BUSY:
        _err("E_CYCLE", "definition depends on itself")
    d.state = BUSY
    if isinstance(d, ExprDef) or isinstance(d, LetDef):
        v = ev(d.expr, d.env)
    elif isinstance(d, AppendDef):
        p = eval_def(d.prev)
        x = ev(d.expr, d.env)
        v = x if p is MISSING else op_add(p, x)
    elif isinstance(d, DefaultDef):
        p = eval_def(d.inh)
        v = p if p is not MISSING else ev(d.expr, d.env)
    else:
        raise AssertionError(d)
    d.val = v
    d.state = DONE
    return v


def key_order(S, base):
    od = dict.fromkeys(base)
    for op, k in S.log:
        if op == "set":
            if k not in od:
                od[k] = None
        else:
            od.pop(k, None)
    return list(od)


def materialize(S):
    if S.mstate == DONE:
        return S.mval
    if S.mstate == BUSY:
        _err("E_CYCLE", "structure materialized while being materialized")
    S.mstate = BUSY
    base = base_value(S)
    res = {}
    for k in key_order(S, base):
        if S.has_set(k):
            res[k] = eval_key(S, k)
        else:
            res[k] = base[k]
    S.mval = res
    S.mstate = DONE
    return res


def eval_key(S, k):
    st = S.kstate.get(k)
    if st == DONE:
        return S.kval[k]
    if st == BUSY:
        _err("E_CYCLE", f"key {k} evaluated while being evaluated")
    S.kstate[k] = BUSY
    v = eval_def(S.cur[k])
    for typ, env in S.ann.get(k, ()):
        ok, v = conform(typ, v, env)
        if not ok:
            _err("E_SCHEMA", f"key {k} does not conform")
    S.kval[k] = v
    S.kstate[k] = DONE
    return v


def key_ref(S, k):
    d = S.cur[k]
    if isinstance(d, Structure) and not S.ann.get(k):
        return NavRef(d)
    return eval_key(S, k)


def ref_key(S, k):
    if S.has_set(k):
        return key_ref(S, k)
    if k in S.cur:  # deleted
        return MISSING
    if S.base is not None:
        return base_value(S).get(k, MISSING)
    return MISSING


def eval_let(L):
    return eval_def(L)


def doc_value(D):
    if D.state == DONE:
        return D.val
    if D.state == BUSY:
        _err("E_CYCLE", "document depends on itself")
    D.state = BUSY
    v = materialize(D.root)
    check_asserts(D)
    D.val = v
    D.state = DONE
    return v


def check_asserts(D):
    for expr, env in D.asserts:
        c = ev(expr, env)
        if type(c) is not bool:
            _err("E_TYPE", "assertion is not a bool")
        if not c:
            _err("E_ASSERT", "assertion failed")


def walk(S):
    base = base_value(S)
    parts = []
    for k in key_order(S, base):
        if k.startswith("_"):
            continue
        if S.has_set(k):
            d = S.cur[k]
            if isinstance(d, Structure) and not S.ann.get(k):
                js = walk(d)
            else:
                js = jexport(eval_key(S, k))
        else:
            js = jexport(base[k])
        parts.append(jstr(k) + ":" + js)
    return "{" + ",".join(parts) + "}"


# ----------------------------------------------------------------------------------------------
# Name resolution and expressions
# ----------------------------------------------------------------------------------------------

def lookup(name, env):
    v = env.vars
    while v is not None:
        if v[0] == name:
            return v[1]
        v = v[2]
    sc = env.scope
    while sc is not None:
        L = sc.lets.get(name)
        if L is not None:
            return eval_let(L)
        S = sc.struct
        if S.has_set(name):
            return key_ref(S, name)
        sc = sc.parent
    D = env.scope.doc
    if name in D.aliases:
        return doc_value(D.aliases[name])
    _err("E_NAME", f"unknown name {name}")


def access(o, name, opt):
    if isinstance(o, NavRef):
        r = ref_key(o.S, name)
        if r is MISSING:
            if opt:
                return None
            _err("E_KEY", f"missing key {name}")
        return r
    if o is None and opt:
        return None
    if type(o) is dict:
        if name in o:
            return o[name]
        if opt:
            return None
        _err("E_KEY", f"missing key {name}")
    _err("E_TYPE", "member access on a non-map")


def index_value(o, i):
    t = type(o)
    if t is list or t is str:
        if type(i) is not int:
            _err("E_TYPE", "index must be an int")
        L = len(o)
        j = i + L if i < 0 else i
        if not 0 <= j < L:
            _err("E_INDEX", "index out of range")
        return o[j]
    if t is dict:
        if type(i) is not str:
            _err("E_TYPE", "map index must be a string")
        if i in o:
            return o[i]
        _err("E_KEY", f"missing key {i}")
    _err("E_TYPE", "cannot index")


def ev_obj(node, env):
    if node[0] in CHAIN:
        return ev_ref(node, env)
    return ev(node, env)


def ev_ref(node, env):
    tag = node[0]
    if tag == "ident":
        return lookup(node[1], env)
    if tag == "root":
        return NavRef(env.scope.doc.root)
    if tag == "member":
        o = ev_obj(node[1], env)
        return access(o, node[2], node[3])
    if tag == "index":
        o = ev_obj(node[1], env)
        i = ev(node[2], env)
        if isinstance(o, NavRef):
            if type(i) is not str:
                _err("E_TYPE", "index into a structure must be a string")
            r = ref_key(o.S, i)
            if r is MISSING:
                _err("E_KEY", f"missing key {i}")
            return r
        return index_value(o, i)
    raise AssertionError(tag)


def ev(node, env):
    tag = node[0]
    if tag == "const":
        return node[1]
    if tag in CHAIN:
        r = ev_ref(node, env)
        if isinstance(r, NavRef):
            return materialize(r.S)
        return r
    if tag == "interp":
        out = []
        for p in node[1]:
            if isinstance(p, str):
                out.append(p)
            else:
                out.append(conv(ev(p, env)))
        return "".join(out)
    if tag == "bin":
        a = ev(node[2], env)
        b = ev(node[3], env)
        return BINOPS[node[1]](a, b)
    if tag == "cmp":
        a = ev(node[2], env)
        b = ev(node[3], env)
        return op_cmp(node[1], a, b)
    if tag == "and":
        a = ev(node[1], env)
        if type(a) is not bool:
            _err("E_TYPE", "and requires bools")
        if not a:
            return False
        b = ev(node[2], env)
        if type(b) is not bool:
            _err("E_TYPE", "and requires bools")
        return b
    if tag == "or":
        a = ev(node[1], env)
        if type(a) is not bool:
            _err("E_TYPE", "or requires bools")
        if a:
            return True
        b = ev(node[2], env)
        if type(b) is not bool:
            _err("E_TYPE", "or requires bools")
        return b
    if tag == "not":
        a = ev(node[1], env)
        if type(a) is not bool:
            _err("E_TYPE", "not requires a bool")
        return not a
    if tag == "coal":
        a = ev(node[1], env)
        if a is None:
            return ev(node[2], env)
        return a
    if tag == "if":
        c = ev(node[1], env)
        if type(c) is not bool:
            _err("E_TYPE", "if condition must be a bool")
        return ev(node[2] if c else node[3], env)
    if tag == "neg":
        return op_neg(ev(node[1], env))
    if tag == "paren":
        return ev(node[1], env)
    if tag == "list":
        return [ev(e, env) for e in node[1]]
    if tag == "map":
        T = Structure(None)
        inner = BodyScope(T, env.scope, env.scope.doc)
        interp().process(node[1], inner, env.vars, env.dollar, None, False)
        return materialize(T)
    if tag == "slice":
        o = ev(node[1], env)
        lo = ev(node[2], env) if node[2] is not None else None
        hi = ev(node[3], env) if node[3] is not None else None
        if type(o) is not list and type(o) is not str:
            _err("E_TYPE", "cannot slice")
        if (lo is not None and type(lo) is not int) or (hi is not None and type(hi) is not int):
            _err("E_TYPE", "slice bounds must be ints")
        return o[lo:hi]
    if tag == "call":
        return call_builtin(node[1], node[2], env)
    if tag == "dollar":
        if env.dollar is NODOL:
            syn("$ outside where")
        return env.dollar
    if tag == "listcomp":
        out = []
        run_comp(node[1], 0, env, lambda e: out.append(ev(node[2], e)))
        return out
    if tag == "mapcomp":
        out = {}

        def emit(e):
            k = ev(node[2], e)
            if type(k) is not str:
                _err("E_TYPE", "map comprehension key must be a string")
            v = ev(node[3], e)
            if k in out:
                _err("E_VALUE", "duplicate key in map comprehension")
            out[k] = v

        run_comp(node[1], 0, env, emit)
        return out
    raise AssertionError(tag)


def run_comp(clauses, idx, env, emit):
    if idx == len(clauses):
        emit(env)
        return
    cl = clauses[idx]
    if cl[0] == "for":
        _, v1, v2, e = cl
        coll = ev(e, env)
        if type(coll) is list:
            for i, x in enumerate(coll):
                if v2 is None:
                    vs = (v1, x, env.vars)
                else:
                    vs = (v2, x, (v1, i, env.vars))
                run_comp(clauses, idx + 1, Env(vs, env.dollar, env.scope), emit)
        elif type(coll) is dict:
            for k, x in list(coll.items()):
                if v2 is None:
                    vs = (v1, k, env.vars)
                else:
                    vs = (v2, x, (v1, k, env.vars))
                run_comp(clauses, idx + 1, Env(vs, env.dollar, env.scope), emit)
        else:
            _err("E_TYPE", "can only iterate lists and maps")
    else:
        c = ev(cl[1], env)
        if type(c) is not bool:
            _err("E_TYPE", "comprehension filter must be a bool")
        if c:
            run_comp(clauses, idx + 1, env, emit)


# ----------------------------------------------------------------------------------------------
# Operators
# ----------------------------------------------------------------------------------------------

LIMIT = 1_000_000


def round12(q):
    return Fraction(round(q * 10 ** 12), 10 ** 12)


def op_add(a, b):
    ta, tb = type(a), type(b)
    if ta is int and tb is int:
        return a + b
    if is_num(a) and is_num(b):
        return Dec(F(a) + F(b))
    if ta is str and tb is str:
        return a + b
    if ta is list and tb is list:
        return a + b
    if ta is dict and tb is dict:
        r = dict(a)
        r.update(b)
        return r
    if ta is Dur and tb is Dur:
        return Dur(a.ms + b.ms)
    if ta is Size and tb is Size:
        return Size(a.b + b.b)
    _err("E_TYPE", "bad operands for +")


def op_sub(a, b):
    ta, tb = type(a), type(b)
    if ta is int and tb is int:
        return a - b
    if is_num(a) and is_num(b):
        return Dec(F(a) - F(b))
    if ta is Dur and tb is Dur:
        return Dur(a.ms - b.ms)
    if ta is Size and tb is Size:
        r = a.b - b.b
        if r < 0:
            _err("E_VALUE", "negative size")
        return Size(r)
    _err("E_TYPE", "bad operands for -")


def _repeat(seq, n):
    if n < 0:
        _err("E_VALUE", "negative repetition count")
    if len(seq) * n > LIMIT:
        _err("E_VALUE", "repetition too large")
    return seq * n


def op_mul(a, b):
    ta, tb = type(a), type(b)
    if ta is int and tb is int:
        return a * b
    if is_num(a) and is_num(b):
        return Dec(F(a) * F(b))
    if ta is Dur and is_num(b):
        return Dur(a.ms * b if tb is int else round(a.ms * F(b)))
    if tb is Dur and is_num(a):
        return Dur(b.ms * a if ta is int else round(b.ms * F(a)))
    if ta is Size and is_num(b) or tb is Size and is_num(a):
        s, x = (a, b) if ta is Size else (b, a)
        r = s.b * x if type(x) is int else round(s.b * F(x))
        if r < 0:
            _err("E_VALUE", "negative size")
        return Size(r)
    if (ta is str or ta is list) and tb is int:
        return _repeat(a, b)
    if (tb is str or tb is list) and ta is int:
        return _repeat(b, a)
    _err("E_TYPE", "bad operands for *")


def op_div(a, b):
    ta, tb = type(a), type(b)
    if is_num(a) and is_num(b):
        if F(b) == 0:
            _err("E_VALUE", "division by zero")
        if ta is int and tb is int:
            return a // b
        return Dec(round12(F(a) / F(b)))
    if ta is Dur and is_num(b):
        if F(b) == 0:
            _err("E_VALUE", "division by zero")
        return Dur(round(Fraction(a.ms) / F(b)))
    if ta is Dur and tb is Dur:
        if b.ms == 0:
            _err("E_VALUE", "division by zero")
        return Dec(round12(Fraction(a.ms, b.ms)))
    if ta is Size and is_num(b):
        if F(b) == 0:
            _err("E_VALUE", "division by zero")
        r = round(Fraction(a.b) / F(b))
        if r < 0:
            _err("E_VALUE", "negative size")
        return Size(r)
    if ta is Size and tb is Size:
        if b.b == 0:
            _err("E_VALUE", "division by zero")
        return Dec(round12(Fraction(a.b, b.b)))
    _err("E_TYPE", "bad operands for /")


def op_mod(a, b):
    if is_num(a) and is_num(b):
        if F(b) == 0:
            _err("E_VALUE", "modulo by zero")
        if type(a) is int and type(b) is int:
            return a % b
        fa, fb = F(a), F(b)
        return Dec(fa - fb * math.floor(fa / fb))
    _err("E_TYPE", "bad operands for %")


def op_neg(a):
    t = type(a)
    if t is int:
        return -a
    if t is Dec:
        return Dec(-a.v)
    if t is Dur:
        return Dur(-a.ms)
    if t is Size:
        if a.b == 0:
            return a
        _err("E_VALUE", "negative size")
    _err("E_TYPE", "bad operand for unary -")


BINOPS = {"+": op_add, "-": op_sub, "*": op_mul, "/": op_div, "%": op_mod}


def op_in(a, b):
    tb = type(b)
    if tb is list:
        return any(deq(a, x) for x in b)
    if tb is dict:
        if type(a) is not str:
            _err("E_TYPE", "map membership needs a string")
        return a in b
    if tb is str:
        if type(a) is not str:
            _err("E_TYPE", "substring test needs a string")
        return a in b
    _err("E_TYPE", "bad operand for in")


def op_cmp(op, a, b):
    if op == "==":
        return deq(a, b)
    if op == "!=":
        return not deq(a, b)
    if op == "in":
        return op_in(a, b)
    if op == "not in":
        return not op_in(a, b)
    c = compare(a, b)
    if op == "<":
        return c < 0
    if op == "<=":
        return c <= 0
    if op == ">":
        return c > 0
    return c >= 0


# ----------------------------------------------------------------------------------------------
# Types
# ----------------------------------------------------------------------------------------------

def resolve_schema(alias, name, doc):
    if alias is not None:
        if alias not in doc.aliases:
            _err("E_NAME", f"unknown alias {alias}")
        doc = doc.aliases[alias]
    if name not in doc.schemas:
        _err("E_NAME", f"unknown schema {name}")
    return doc.schemas[name]


def effective_fields(decl, visiting=()):
    if decl in visiting:
        _err("E_CYCLE", "circular extends")
    fields = []
    is_open = decl.open
    if decl.ext is not None:
        parent = resolve_schema(decl.ext[0], decl.ext[1], decl.doc)
        pf, po = effective_fields(parent, visiting + (decl,))
        fields = list(pf)
        is_open = is_open or po
    for f in decl.fields:
        f = f + (decl.doc,)  # each field is evaluated in the document that declares it
        for i, g in enumerate(fields):
            if g[0] == f[0]:
                fields[i] = f
                break
        else:
            fields.append(f)
    return fields, is_open


def check_schema(decl, v):
    fields, is_open = effective_fields(decl)  # step 0: even if v is not a map
    if type(v) is not dict:
        return False, None
    res = dict(v)
    for fname, ftype, default, opt, fdoc in fields:
        env = Env(None, NODOL, fdoc.top)
        if fname in res:
            ok, r = conform(ftype, res[fname], env)
            if not ok:
                return False, None
            res[fname] = r
        elif default is not None:
            dv = ev(default, env)
            ok, r = conform(ftype, dv, env)
            if not ok:
                return False, None
            res[fname] = r
        elif opt:
            pass
        else:
            return False, None
    if not is_open:
        names = {f[0] for f in fields}
        for k in v:
            if k not in names and not k.startswith("_"):
                return False, None
    return True, res


def conform(T, v, env):
    tag = T[0]
    if tag == "prim":
        n = T[1]
        t = type(v)
        if n == "any":
            ok = True
        elif n == "null":
            ok = v is None
        elif n == "bool":
            ok = t is bool
        elif n == "int":
            ok = t is int
        elif n == "decimal":
            ok = t is Dec
        elif n == "number":
            ok = t is int or t is Dec
        elif n == "string":
            ok = t is str
        elif n == "duration":
            ok = t is Dur
        elif n == "size":
            ok = t is Size
        else:
            raise AssertionError(n)
        return (True, v) if ok else (False, None)
    if tag == "lit":
        lv = T[1]
        if type(v) is type(lv) and v == lv:
            return True, v
        return False, None
    if tag == "list":
        if type(v) is not list:
            return False, None
        if T[1] is None:
            return True, v
        out = []
        for x in v:
            ok, r = conform(T[1], x, env)
            if not ok:
                return False, None
            out.append(r)
        return True, out
    if tag == "map":
        if type(v) is not dict:
            return False, None
        if T[1] is None:
            return True, v
        out = {}
        for k, x in v.items():
            ok, r = conform(T[1], x, env)
            if not ok:
                return False, None
            out[k] = r
        return True, out
    if tag == "union":
        for alt in T[1]:
            ok, r = conform(alt, v, env)
            if ok:
                return True, r
        return False, None
    if tag == "alt":
        _, base, opt, where = T
        if v is None and (opt or (base[0] == "alt" and base[2] and base[3] is None)):
            return True, None
        ok, r = conform(base, v, env)
        if not ok:
            return False, None
        if where is not None:
            c = ev(where, Env(env.vars, r, env.scope))
            if type(c) is not bool:
                _err("E_TYPE", "where clause must yield a bool")
            if not c:
                return False, None
        return True, r
    if tag == "schema":
        decl = resolve_schema(T[1], T[2], env.scope.doc)
        return check_schema(decl, v)
    raise AssertionError(tag)


# ----------------------------------------------------------------------------------------------
# Built-in functions
# ----------------------------------------------------------------------------------------------

def tE(msg="wrong argument type"):
    _err("E_TYPE", msg)


def vE(msg="invalid argument value"):
    _err("E_VALUE", msg)


def need(cond, msg="wrong argument type"):
    if not cond:
        tE(msg)


def is_str(v):
    return type(v) is str


def is_int(v):
    return type(v) is int


def ascii_upper(s):
    return "".join(chr(ord(c) - 32) if "a" <= c <= "z" else c for c in s)


def ascii_lower(s):
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in s)


def b_len(x):
    if type(x) in (str, list, dict):
        return len(x)
    tE()


def b_upper(s):
    need(is_str(s))
    return ascii_upper(s)


def b_lower(s):
    need(is_str(s))
    return ascii_lower(s)


def b_trim(s):
    need(is_str(s))
    return s.strip(" \t\n\r")


def b_trim_prefix(s, p):
    need(is_str(s) and is_str(p))
    return s[len(p):] if s.startswith(p) else s


def b_trim_suffix(s, p):
    need(is_str(s) and is_str(p))
    return s[:len(s) - len(p)] if p and s.endswith(p) else s


def b_split(s, sep):
    need(is_str(s) and is_str(sep))
    if sep == "":
        vE("empty separator")
    return s.split(sep)


def b_join(lst, sep):
    need(type(lst) is list and is_str(sep))
    need(all(is_str(x) for x in lst))
    return sep.join(lst)


def b_replace(s, old, new):
    need(is_str(s) and is_str(old) and is_str(new))
    if old == "":
        vE("empty pattern")
    return s.replace(old, new)


def b_starts_with(s, p):
    need(is_str(s) and is_str(p))
    return s.startswith(p)


def b_ends_with(s, p):
    need(is_str(s) and is_str(p))
    return s.endswith(p)


def b_index_of(x, item):
    if is_str(x):
        need(is_str(item))
        return x.find(item)
    if type(x) is list:
        for i, e in enumerate(x):
            if deq(e, item):
                return i
        return -1
    tE()


def _pad(s, width, fill, left):
    need(is_str(s) and is_int(width) and is_str(fill))
    if len(fill) != 1:
        vE("fill must be one character")
    if len(s) >= width:
        return s
    p = fill * (width - len(s))
    return p + s if left else s + p


def b_pad_left(s, width, fill=" "):
    return _pad(s, width, fill, True)


def b_pad_right(s, width, fill=" "):
    return _pad(s, width, fill, False)


def b_chars(s):
    need(is_str(s))
    return list(s)


def glob_compile(p):
    toks = []
    i = 0
    while i < len(p):
        c = p[i]
        if c == "\\":
            if i + 1 >= len(p):
                vE("pattern ends with a lone backslash")
            toks.append(("lit", p[i + 1]))
            i += 2
        elif c == "*":
            toks.append(("*",))
            i += 1
        elif c == "?":
            toks.append(("?",))
            i += 1
        else:
            toks.append(("lit", c))
            i += 1
    return toks


def glob_match(toks, s):
    # iterative wildcard matching with backtracking
    ti = si = 0
    star_t = -1
    star_s = 0
    while si < len(s):
        if ti < len(toks) and (toks[ti][0] == "?" or (toks[ti][0] == "lit" and toks[ti][1] == s[si])):
            ti += 1
            si += 1
        elif ti < len(toks) and toks[ti][0] == "*":
            star_t = ti
            star_s = si
            ti += 1
        elif star_t >= 0:
            ti = star_t + 1
            star_s += 1
            si = star_s
        else:
            return False
    while ti < len(toks) and toks[ti][0] == "*":
        ti += 1
    return ti == len(toks)


def b_matches(s, pattern):
    need(is_str(s) and is_str(pattern))
    return glob_match(glob_compile(pattern), s)


B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
B64_RE = re.compile(r"(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?")


def b_base64_encode(s):
    need(is_str(s))
    import base64
    return base64.b64encode(s.encode("utf-8")).decode("ascii")


def b_base64_decode(s):
    need(is_str(s))
    if not B64_RE.fullmatch(s):
        vE("invalid base64")
    out = bytearray()
    for g in range(0, len(s), 4):
        grp = s[g:g + 4]
        pad = grp.count("=")
        vals = [B64.index(c) for c in grp.rstrip("=")]
        n = 0
        for v in vals:
            n = (n << 6) | v
        bits = 6 * len(vals)
        nbytes = 3 - pad
        n >>= bits - 8 * nbytes
        out += n.to_bytes(nbytes, "big")
    try:
        return bytes(out).decode("utf-8")
    except UnicodeDecodeError:
        vE("not UTF-8")


def b_keys(m):
    need(type(m) is dict)
    return list(m.keys())


def b_values(m):
    need(type(m) is dict)
    return list(m.values())


def b_items(m):
    need(type(m) is dict)
    return [[k, v] for k, v in m.items()]


def b_has(m, key):
    need(type(m) is dict and is_str(key))
    return key in m


def b_get(c, key, default):
    if type(c) is dict:
        need(is_str(key))
        return c[key] if key in c else default
    if type(c) is list:
        need(is_int(key))
        j = key + len(c) if key < 0 else key
        return c[j] if 0 <= j < len(c) else default
    tE()


def deep_merge(a, b):
    r = dict(a)
    for k, v in b.items():
        if k in r and type(r[k]) is dict and type(v) is dict:
            r[k] = deep_merge(r[k], v)
        else:
            r[k] = v
    return r


def b_merge(*ms):
    need(all(type(m) is dict for m in ms))
    r = ms[0]
    for m in ms[1:]:
        r = deep_merge(r, m)
    return dict(r)


def b_pick(m, ks):
    need(type(m) is dict and type(ks) is list and all(is_str(k) for k in ks))
    s = set(ks)
    return {k: v for k, v in m.items() if k in s}


def b_omit(m, ks):
    need(type(m) is dict and type(ks) is list and all(is_str(k) for k in ks))
    s = set(ks)
    return {k: v for k, v in m.items() if k not in s}


def same_order_cat(lst):
    cats = {ord_cat(x) for x in lst}
    if None in cats or len(cats) > 1:
        tE("elements are not mutually comparable")


def b_sort(lst):
    need(type(lst) is list)
    same_order_cat(lst)
    return sorted(lst, key=ord_key)


def b_reverse(x):
    if type(x) is list or is_str(x):
        return x[::-1]
    tE()


def b_unique(lst):
    need(type(lst) is list)
    out = []
    for x in lst:
        if not any(deq(x, y) for y in out):
            out.append(x)
    return out


def b_flatten(lst):
    need(type(lst) is list)
    out = []
    for x in lst:
        if type(x) is list:
            out.extend(x)
        else:
            out.append(x)
    return out


def b_zip(a, b):
    need(type(a) is list and type(b) is list)
    return [[x, y] for x, y in zip(a, b)]


def b_range(*args):
    need(all(is_int(a) for a in args))
    if len(args) == 1:
        a, b, st = 0, args[0], 1
    elif len(args) == 2:
        a, b, st = args[0], args[1], 1
    else:
        a, b, st = args
    if st == 0:
        vE("zero step")
    r = range(a, b, st)
    if len(r) > LIMIT:
        vE("range too large")
    return list(r)


def _minmax(args, want):
    if len(args) == 1:
        lst = args[0]
        need(type(lst) is list)
        if not lst:
            vE("empty list")
    else:
        lst = list(args)
    same_order_cat(lst)
    best = lst[0]
    for x in lst[1:]:
        c = compare(x, best)
        if c == want:
            best = x
    return best


def b_min(*args):
    return _minmax(args, -1)


def b_max(*args):
    return _minmax(args, 1)


def b_sum(lst):
    need(type(lst) is list)
    if not lst:
        return 0
    if all(is_num(x) for x in lst):
        if all(type(x) is int for x in lst):
            return sum(lst)
        return Dec(sum((F(x) for x in lst), Fraction(0)))
    if all(type(x) is Dur for x in lst):
        return Dur(sum(x.ms for x in lst))
    if all(type(x) is Size for x in lst):
        return Size(sum(x.b for x in lst))
    tE()


def b_any(lst):
    need(type(lst) is list and all(type(x) is bool for x in lst))
    return any(lst)


def b_all(lst):
    need(type(lst) is list and all(type(x) is bool for x in lst))
    return all(lst)


def b_abs(x):
    if type(x) is int:
        return abs(x)
    if type(x) is Dec:
        return Dec(abs(x.v))
    if type(x) is Dur:
        return Dur(abs(x.ms))
    tE()


def b_floor(x):
    need(is_num(x))
    return x if type(x) is int else math.floor(x.v)


def b_ceil(x):
    need(is_num(x))
    return x if type(x) is int else math.ceil(x.v)


def b_round(x, digits=0):
    need(is_num(x) and is_int(digits))
    f = F(x)
    if digits <= 0:
        sc = 10 ** (-digits)
        return round(f / sc) * sc
    if type(x) is int:
        return x
    return Dec(Fraction(round(f * 10 ** digits), 10 ** digits))


INT_RE = re.compile(r"[+-]?[0-9]+")
DEC_RE = re.compile(r"[+-]?[0-9]+(\.[0-9]+)?")


def parse_signed_dec(s):
    neg = s.startswith("-")
    if s[0] in "+-":
        s = s[1:]
    if "." in s:
        ip, fp = s.split(".")
        v = Fraction(int(ip + fp), 10 ** len(fp))
    else:
        v = Fraction(int(s))
    return -v if neg else v


def b_int(x):
    t = type(x)
    if t is int:
        return x
    if t is Dec:
        return int(x.v)  # truncates toward zero
    if t is str:
        if not INT_RE.fullmatch(x):
            vE("invalid int string")
        return int(x)
    if t is Dur:
        return x.ms
    if t is Size:
        return x.b
    tE()


def b_decimal(x):
    t = type(x)
    if t is int:
        return Dec(Fraction(x))
    if t is Dec:
        return x
    if t is str:
        if not DEC_RE.fullmatch(x):
            vE("invalid decimal string")
        return Dec(parse_signed_dec(x))
    tE()


def b_string(x):
    return conv(x)


def b_bool(x):
    if type(x) is bool:
        return x
    if is_str(x):
        if x == "true":
            return True
        if x == "false":
            return False
        vE("invalid bool string")
    tE()


def parse_unit_string(s, want):
    if s == "" or not is_digit(s[0]):
        return None
    try:
        k, v, end = scan_num_literal(s, 0)
    except StrataError:
        return None
    if end != len(s) or k != want:
        return None
    return v


def b_duration(x):
    t = type(x)
    if t is Dur:
        return x
    if t is int:
        return Dur(x)
    if t is str:
        neg = x.startswith("-")
        v = parse_unit_string(x[1:] if neg else x, "dur")
        if v is None:
            vE("invalid duration string")
        return Dur(-v if neg else v)
    tE()


def b_size(x):
    t = type(x)
    if t is Size:
        return x
    if t is int:
        if x < 0:
            vE("negative size")
        return Size(x)
    if t is str:
        v = parse_unit_string(x, "size")
        if v is None:
            vE("invalid size string")
        return Size(v)
    tE()


def b_type_of(x):
    return kind(x)


def b_to_json(x):
    return jexport(x)


class JSONParser:
    NUM_RE = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?")

    def __init__(self, s):
        self.s = s
        self.i = 0

    def fail(self):
        vE("invalid JSON")

    def ws(self):
        s = self.s
        while self.i < len(s) and s[self.i] in " \t\n\r":
            self.i += 1

    def parse(self):
        self.ws()
        v = self.value()
        self.ws()
        if self.i != len(self.s):
            self.fail()
        return v

    def value(self):
        s = self.s
        if self.i >= len(s):
            self.fail()
        c = s[self.i]
        if c == "{":
            self.i += 1
            out = {}
            self.ws()
            if self.i < len(s) and s[self.i] == "}":
                self.i += 1
                return out
            while True:
                self.ws()
                if self.i >= len(s) or s[self.i] != '"':
                    self.fail()
                k = self.string()
                self.ws()
                if self.i >= len(s) or s[self.i] != ":":
                    self.fail()
                self.i += 1
                self.ws()
                out[k] = self.value()
                self.ws()
                if self.i < len(s) and s[self.i] == ",":
                    self.i += 1
                    continue
                if self.i < len(s) and s[self.i] == "}":
                    self.i += 1
                    return out
                self.fail()
        if c == "[":
            self.i += 1
            out = []
            self.ws()
            if self.i < len(s) and s[self.i] == "]":
                self.i += 1
                return out
            while True:
                self.ws()
                out.append(self.value())
                self.ws()
                if self.i < len(s) and s[self.i] == ",":
                    self.i += 1
                    continue
                if self.i < len(s) and s[self.i] == "]":
                    self.i += 1
                    return out
                self.fail()
        if c == '"':
            return self.string()
        for lit, val in (("true", True), ("false", False), ("null", None)):
            if s.startswith(lit, self.i):
                self.i += len(lit)
                return val
        m = self.NUM_RE.match(s, self.i)
        if m and m.end() > self.i:
            self.i = m.end()
            txt = m.group(0)
            if m.group(2) is None and m.group(3) is None:
                return int(txt)
            neg = txt.startswith("-")
            body = txt[1:] if neg else txt
            mant, _, exp = body.replace("E", "e").partition("e")
            if "." in mant:
                ip, fp = mant.split(".")
            else:
                ip, fp = mant, ""
            v = Fraction(int(ip + fp), 10 ** len(fp))
            if exp:
                v = v * Fraction(10) ** int(exp)
            return Dec(-v if neg else v)
        self.fail()

    def hex4(self):
        s = self.s
        h = s[self.i:self.i + 4]
        if len(h) != 4 or any(c not in HEXD for c in h):
            self.fail()
        self.i += 4
        return int(h, 16)

    def string(self):
        s = self.s
        self.i += 1
        out = []
        while True:
            if self.i >= len(s):
                self.fail()
            c = s[self.i]
            if c == '"':
                self.i += 1
                return "".join(out)
            if c == "\\":
                self.i += 1
                if self.i >= len(s):
                    self.fail()
                e = s[self.i]
                self.i += 1
                simple = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
                if e in simple:
                    out.append(simple[e])
                elif e == "u":
                    cp = self.hex4()
                    if 0xD800 <= cp <= 0xDBFF:
                        if s.startswith("\\u", self.i):
                            self.i += 2
                            lo = self.hex4()
                            if not 0xDC00 <= lo <= 0xDFFF:
                                self.fail()
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                        else:
                            self.fail()
                    elif 0xDC00 <= cp <= 0xDFFF:
                        self.fail()
                    out.append(chr(cp))
                else:
                    self.fail()
            elif ord(c) < 0x20:
                self.fail()
            elif 0xD800 <= ord(c) <= 0xDFFF:
                self.fail()
            else:
                out.append(c)
                self.i += 1


def b_from_json(s):
    need(is_str(s))
    return JSONParser(s).parse()


def b_format(fmt, *args):
    need(is_str(fmt))
    out = []
    i = 0
    n = len(fmt)
    auto = 0
    mode = None
    while i < n:
        c = fmt[i]
        if c == "{":
            if i + 1 < n and fmt[i + 1] == "{":
                out.append("{")
                i += 2
                continue
            j = fmt.find("}", i + 1)
            if j < 0:
                vE("unterminated field")
            field = fmt[i + 1:j]
            i = j + 1
            if ":" in field:
                idx_text, spec = field.split(":", 1)
            else:
                idx_text, spec = field, ""
            if idx_text == "":
                if mode == "explicit":
                    vE("mixed automatic and explicit indexes")
                mode = "auto"
                idx = auto
                auto += 1
            elif all(is_digit(ch) for ch in idx_text):
                if mode == "auto":
                    vE("mixed automatic and explicit indexes")
                mode = "explicit"
                idx = int(idx_text)
            else:
                vE("bad index")
            if idx >= len(args):
                vE("index out of range")
            # spec
            fill, align, k = " ", None, 0
            if len(spec) >= 2 and spec[1] in "<>^":
                fill, align, k = spec[0], spec[1], 2
            elif len(spec) >= 1 and spec[0] in "<>^":
                align, k = spec[0], 1
            st = k
            while k < len(spec) and is_digit(spec[k]):
                k += 1
            width = int(spec[st:k]) if k > st else None
            prec = None
            if k < len(spec) and spec[k] == ".":
                k += 1
                st = k
                while k < len(spec) and is_digit(spec[k]):
                    k += 1
                if k == st:
                    vE("empty precision")
                prec = int(spec[st:k])
            if k != len(spec):
                vE("bad format spec")
            arg = args[idx]
            if prec is not None:
                if not is_num(arg):
                    tE("precision requires a number")
                q = round(F(arg) * 10 ** prec)
                sign = "-" if q < 0 else ""
                ds = str(abs(q)).rjust(prec + 1, "0")
                text = sign + (ds[:-prec] + "." + ds[-prec:] if prec else ds)
            else:
                text = conv(arg)
            if width is not None and len(text) < width:
                if align is None:
                    align = ">" if is_num(arg) else "<"
                pad = width - len(text)
                if align == "<":
                    text = text + fill * pad
                elif align == ">":
                    text = fill * pad + text
                else:
                    left = pad // 2
                    text = fill * left + text + fill * (pad - left)
            out.append(text)
        elif c == "}":
            if i + 1 < n and fmt[i + 1] == "}":
                out.append("}")
                i += 2
                continue
            vE("lone }")
        else:
            out.append(c)
            i += 1
    return "".join(out)


INF = 1 << 60
BUILTINS = {
    "len": (1, 1, b_len), "upper": (1, 1, b_upper), "lower": (1, 1, b_lower), "trim": (1, 1, b_trim),
    "trim_prefix": (2, 2, b_trim_prefix), "trim_suffix": (2, 2, b_trim_suffix), "split": (2, 2, b_split),
    "join": (2, 2, b_join), "replace": (3, 3, b_replace), "starts_with": (2, 2, b_starts_with),
    "ends_with": (2, 2, b_ends_with), "index_of": (2, 2, b_index_of), "pad_left": (2, 3, b_pad_left),
    "pad_right": (2, 3, b_pad_right), "chars": (1, 1, b_chars), "matches": (2, 2, b_matches),
    "format": (1, INF, b_format), "base64_encode": (1, 1, b_base64_encode),
    "base64_decode": (1, 1, b_base64_decode),
    "keys": (1, 1, b_keys), "values": (1, 1, b_values), "items": (1, 1, b_items), "has": (2, 2, b_has),
    "get": (3, 3, b_get), "merge": (1, INF, b_merge), "pick": (2, 2, b_pick), "omit": (2, 2, b_omit),
    "sort": (1, 1, b_sort), "reverse": (1, 1, b_reverse), "unique": (1, 1, b_unique),
    "flatten": (1, 1, b_flatten), "zip": (2, 2, b_zip), "range": (1, 3, b_range),
    "min": (1, INF, b_min), "max": (1, INF, b_max), "sum": (1, 1, b_sum), "any": (1, 1, b_any),
    "all": (1, 1, b_all),
    "abs": (1, 1, b_abs), "floor": (1, 1, b_floor), "ceil": (1, 1, b_ceil), "round": (1, 2, b_round),
    "int": (1, 1, b_int), "decimal": (1, 1, b_decimal), "string": (1, 1, b_string), "bool": (1, 1, b_bool),
    "duration": (1, 1, b_duration), "size": (1, 1, b_size), "type_of": (1, 1, b_type_of),
    "to_json": (1, 1, b_to_json), "from_json": (1, 1, b_from_json),
}


def call_builtin(name, arg_nodes, env):
    spec = BUILTINS.get(name)
    if spec is None:
        _err("E_NAME", f"unknown function {name}")
    args = [ev(a, env) for a in arg_nodes]
    lo, hi, fn = spec
    if not lo <= len(args) <= hi:
        _err("E_TYPE", f"wrong number of arguments to {name}")
    return fn(*args)


# ----------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------

def _evaluate(files, entry):
    if entry not in files:
        _err("E_IMPORT", "missing entry")
    it = Interp(files)
    _local.interp = it
    D = it.load_doc(entry)
    out = walk(D.root)
    check_asserts(D)
    return out


def evaluate(files: dict, entry: str) -> str:
    result = {}

    def run():
        try:
            result["v"] = _evaluate(files, entry)
        except StrataError as e:
            result["e"] = e
        except RecursionError:
            result["e"] = StrataError("E_CYCLE", "recursion limit exceeded")
        except BaseException as e:  # pragma: no cover
            result["x"] = e

    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_limit, 200000))
    old_stack = threading.stack_size()
    try:
        threading.stack_size(512 * 1024 * 1024)
        t = threading.Thread(target=run)
        t.start()
        t.join()
    finally:
        threading.stack_size(old_stack)
        sys.setrecursionlimit(old_limit)
    if "e" in result:
        raise result["e"]
    if "x" in result:
        raise result["x"]
    return result["v"]


if __name__ == "__main__":  # simple CLI: strata_alt.py main.sta [other files...]
    import os
    fs = {}
    for p in sys.argv[1:]:
        with open(p, encoding="utf-8") as fh:
            fs[os.path.basename(p)] = fh.read()
    try:
        print(evaluate(fs, os.path.basename(sys.argv[1])))
    except StrataError as e:
        print("error", e.code, e)
