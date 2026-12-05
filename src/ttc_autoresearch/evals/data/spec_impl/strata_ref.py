"""Reference implementation of the Strata Configuration Language 1.2 (see SPEC.md). HOST ONLY: never copied into
the agent's jail. Used by scripts/gen_spec_impl_cases.py to compute expected outputs.

API: evaluate(files: dict[str, str], entry: str) -> str  (canonical JSON text) or raises StrataError(code).
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal, localcontext

CODES = ("E_SYNTAX", "E_IMPORT", "E_NAME", "E_KEY", "E_INDEX", "E_TYPE", "E_VALUE", "E_CYCLE", "E_SCHEMA",
         "E_ASSERT")


class StrataError(Exception):
    def __init__(self, code: str, msg: str = ""):
        super().__init__(f"{code}: {msg}")
        self.code = code


def fail(code: str, msg: str = ""):
    raise StrataError(code, msg)


class Mismatch(Exception):
    """Internal: value does not conform to a type (becomes E_SCHEMA at the annotation level)."""


# ------------------------------------------------------------------------------------------------- values
class Duration:
    __slots__ = ("ms",)

    def __init__(self, ms: int):
        self.ms = ms


class Size:
    __slots__ = ("b",)

    def __init__(self, b: int):
        self.b = b


ABSENT = object()
LIMIT = 1_000_000


def is_int(x):
    return type(x) is int


def is_num(x):
    return type(x) is int or type(x) is Decimal


def is_map(x):
    return type(x) is dict


def type_name(x):
    if x is None:
        return "null"
    t = type(x)
    return {bool: "bool", int: "int", Decimal: "decimal", str: "string", Duration: "duration", Size: "size",
            list: "list", dict: "map"}[t]


DUR_UNITS = {"w": 604800000, "d": 86400000, "h": 3600000, "m": 60000, "s": 1000, "ms": 1}
DUR_ORDER = ["w", "d", "h", "m", "s", "ms"]
SIZE_UNITS = {"B": 1, "KB": 1000, "MB": 1000 ** 2, "GB": 1000 ** 3, "TB": 1000 ** 4,
              "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3, "TiB": 1024 ** 4}


def dec_str(d: Decimal) -> str:
    if d == 0:
        return "0.0"
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0")
        if s.endswith("."):
            s += "0"
    else:
        s += ".0"
    return s


def dur_str(ms: int) -> str:
    if ms == 0:
        return "0s"
    sign = "-" if ms < 0 else ""
    ms = abs(ms)
    out = []
    for u in ("d", "h", "m", "s", "ms"):
        q, ms = divmod(ms, DUR_UNITS[u])
        if q:
            out.append(f"{q}{u}")
    return sign + "".join(out)


def size_str(b: int) -> str:
    for u in ("TiB", "GiB", "MiB", "KiB", "TB", "GB", "MB", "KB"):
        n = SIZE_UNITS[u]
        if b >= n and b % n == 0:
            return f"{b // n}{u}"
    return f"{b}B"


def to_string(v) -> str:
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    t = type(v)
    if t is int:
        return str(v)
    if t is Decimal:
        return dec_str(v)
    if t is str:
        return v
    if t is Duration:
        return dur_str(v.ms)
    if t is Size:
        return size_str(v.b)
    fail("E_TYPE", f"cannot convert {type_name(v)} to string")


def json_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def export(v) -> str:
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    t = type(v)
    if t is int:
        return str(v)
    if t is Decimal:
        return dec_str(v)
    if t is str:
        return json_str(v)
    if t is Duration:
        return json_str(dur_str(v.ms))
    if t is Size:
        return str(v.b)
    if t is list:
        return "[" + ",".join(export(x) for x in v) + "]"
    if t is dict:
        return "{" + ",".join(json_str(k) + ":" + export(x) for k, x in v.items() if not k.startswith("_")) + "}"
    raise AssertionError(t)


def deep_eq(a, b) -> bool:
    if is_num(a) and is_num(b):
        return a == b
    ta, tb = type(a), type(b)
    if ta is not tb:
        return False
    if a is None or ta is bool or ta is str:
        return a == b
    if ta is Duration:
        return a.ms == b.ms
    if ta is Size:
        return a.b == b.b
    if ta is list:
        return len(a) == len(b) and all(deep_eq(x, y) for x, y in zip(a, b))
    if ta is dict:
        return a.keys() == b.keys() and all(deep_eq(a[k], b[k]) for k in a)
    return False


def order_class(x):
    if is_num(x):
        return "num"
    t = type(x)
    if t is str:
        return "str"
    if t is Duration:
        return "dur"
    if t is Size:
        return "size"
    return None


def order_key(x):
    t = type(x)
    if t is Duration:
        return x.ms
    if t is Size:
        return x.b
    return x


def compare(a, b) -> int:
    ca, cb = order_class(a), order_class(b)
    if ca is None or ca != cb:
        fail("E_TYPE", f"cannot compare {type_name(a)} and {type_name(b)}")
    ka, kb = order_key(a), order_key(b)
    return -1 if ka < kb else (1 if ka > kb else 0)


Q12 = Decimal(1).scaleb(-12)


def dec_div(a, b) -> Decimal:
    if b == 0:
        fail("E_VALUE", "division by zero")
    return (Decimal(a) / Decimal(b)).quantize(Q12, rounding=ROUND_HALF_EVEN)


def round_int(d) -> int:
    return int(Decimal(d).to_integral_value(rounding=ROUND_HALF_EVEN))


def mk_size(b: int) -> Size:
    if b < 0:
        fail("E_VALUE", "negative size")
    return Size(b)


def binop(op, a, b):
    ta, tb = type(a), type(b)
    if op == "+":
        if is_num(a) and is_num(b):
            return a + b if (ta is int and tb is int) else Decimal(a) + Decimal(b)
        if ta is tb:
            if ta is str:
                return a + b
            if ta is list:
                return a + b
            if ta is dict:
                out = dict(a)
                out.update(b)
                return out
            if ta is Duration:
                return Duration(a.ms + b.ms)
            if ta is Size:
                return Size(a.b + b.b)
        fail("E_TYPE", f"cannot add {type_name(a)} and {type_name(b)}")
    if op == "-":
        if is_num(a) and is_num(b):
            return a - b if (ta is int and tb is int) else Decimal(a) - Decimal(b)
        if ta is Duration and tb is Duration:
            return Duration(a.ms - b.ms)
        if ta is Size and tb is Size:
            return mk_size(a.b - b.b)
        fail("E_TYPE", f"cannot subtract {type_name(b)} from {type_name(a)}")
    if op == "*":
        if is_num(a) and is_num(b):
            return a * b if (ta is int and tb is int) else Decimal(a) * Decimal(b)
        if is_num(a) and tb in (Duration, Size, str, list):
            a, b, ta, tb = b, a, tb, ta
        if ta is Duration and is_num(b):
            return Duration(a.ms * b if tb is int else round_int(Decimal(a.ms) * b))
        if ta is Size and is_num(b):
            return mk_size(a.b * b if tb is int else round_int(Decimal(a.b) * b))
        if ta in (str, list) and tb is int:
            if b < 0:
                fail("E_VALUE", "negative repetition")
            if len(a) * b > LIMIT:
                fail("E_VALUE", "too long")
            return a * b
        fail("E_TYPE", f"cannot multiply {type_name(a)} and {type_name(b)}")
    if op == "/":
        if is_num(a) and is_num(b):
            if ta is int and tb is int:
                if b == 0:
                    fail("E_VALUE", "division by zero")
                return a // b
            return dec_div(a, b)
        if ta is Duration and is_num(b):
            if b == 0:
                fail("E_VALUE", "division by zero")
            return Duration(round_int(Decimal(a.ms) / Decimal(b)))
        if ta is Duration and tb is Duration:
            return dec_div(a.ms, b.ms)
        if ta is Size and is_num(b):
            if b == 0:
                fail("E_VALUE", "division by zero")
            return mk_size(round_int(Decimal(a.b) / Decimal(b)))
        if ta is Size and tb is Size:
            return dec_div(a.b, b.b)
        fail("E_TYPE", f"cannot divide {type_name(a)} by {type_name(b)}")
    if op == "%":
        if is_num(a) and is_num(b):
            if b == 0:
                fail("E_VALUE", "modulo by zero")
            if ta is int and tb is int:
                return a % b
            a, b = Decimal(a), Decimal(b)
            q = a // b  # truncated
            if (a % b) != 0 and ((a < 0) != (b < 0)):
                q -= 1
            return a - b * q
        fail("E_TYPE", f"cannot take {type_name(a)} modulo {type_name(b)}")
    if op in ("==", "!="):
        r = deep_eq(a, b)
        return r if op == "==" else not r
    if op in ("<", "<=", ">", ">="):
        c = compare(a, b)
        return {"<": c < 0, "<=": c <= 0, ">": c > 0, ">=": c >= 0}[op]
    if op in ("in", "not in"):
        if tb is list:
            r = any(deep_eq(a, x) for x in b)
        elif tb is dict:
            if ta is not str:
                fail("E_TYPE", "map membership needs a string")
            r = a in b
        elif tb is str:
            if ta is not str:
                fail("E_TYPE", "substring test needs a string")
            r = a in b
        else:
            fail("E_TYPE", f"cannot test membership in {type_name(b)}")
        return r if op == "in" else not r
    raise AssertionError(op)


# ------------------------------------------------------------------------------------------------- lexer
KEYWORDS = {"true", "false", "null", "if", "then", "else", "for", "in", "let", "and", "or", "not", "root", "assert",
            "delete", "schema", "where", "extends"}
PUNCT = ["...", "??", "?.", "?=", "+=", "==", "!=", "<=", ">=", "=>", "{", "}", "[", "]", "(", ")", ",", ";", ":",
         ".", "?", "=", "<", ">", "+", "-", "*", "/", "%", "|", "$"]
IDENT_START = re.compile(r"[A-Za-z_]")
IDENT_RE = re.compile(r"[A-Za-z_](?:[A-Za-z0-9_]|-(?=[A-Za-z0-9_]))*")
DEC_INT = r"(?:0|[1-9](?:_?[0-9])*)"
FRAC = r"(?:\.[0-9](?:_?[0-9])*)"
HEX_RE = re.compile(r"0x[0-9a-fA-F](?:_?[0-9a-fA-F])*")
OCT_RE = re.compile(r"0o[0-7](?:_?[0-7])*")
BIN_RE = re.compile(r"0b[01](?:_?[01])*")
NUM_RE = re.compile(DEC_INT + FRAC + r"?" + r"(?:[eE][+-]?[0-9]+)?")
COMP_RE = re.compile("(" + DEC_INT + FRAC + "?)([A-Za-z]*)")
BAD_AFTER_NUM = re.compile(r"[A-Za-z0-9_.]")


class Tok:
    __slots__ = ("kind", "val", "aux")

    def __init__(self, kind, val, aux=None):
        self.kind, self.val, self.aux = kind, val, aux

    def __repr__(self):
        return f"Tok({self.kind},{self.val!r})"


def parse_unit_number(text: str, allow_sign: bool):
    """Parse a duration or size literal (full string). Returns Duration/Size or None if invalid."""
    s = text
    neg = False
    if allow_sign and s.startswith("-"):
        neg, s = True, s[1:]
    pos = 0
    m = COMP_RE.match(s, pos)
    if not m or not m.group(1) or not m.group(2):
        return None
    if m.group(2) in SIZE_UNITS:
        if neg or m.end() != len(s):
            return None
        v = Decimal(m.group(1).replace("_", "")) * SIZE_UNITS[m.group(2)]
        if v != v.to_integral_value():
            return None
        return Size(int(v))
    total = Decimal(0)
    last = -1
    while pos < len(s):
        m = COMP_RE.match(s, pos)
        if not m or not m.group(1) or m.group(2) not in DUR_UNITS:
            return None
        idx = DUR_ORDER.index(m.group(2))
        if idx <= last:
            return None
        last = idx
        total += Decimal(m.group(1).replace("_", "")) * DUR_UNITS[m.group(2)]
        pos = m.end()
    if total != total.to_integral_value():
        return None
    return Duration(-int(total) if neg else int(total))


class Lexer:
    def __init__(self, src: str):
        self.src = src
        self.n = len(src)

    def skip_ws(self, i, interp):
        s = self.src
        while i < self.n:
            c = s[i]
            if c == "\n":
                if interp:
                    fail("E_SYNTAX", "newline inside interpolation")
                i += 1
            elif c in " \t\r":
                i += 1
            elif c == "#" or s.startswith("//", i) or s.startswith("/*", i):
                if interp:
                    fail("E_SYNTAX", "comment inside interpolation")
                if c == "#" or s[i + 1] == "/":
                    j = s.find("\n", i)
                    i = self.n if j < 0 else j
                else:
                    j = s.find("*/", i + 2)
                    if j < 0:
                        fail("E_SYNTAX", "unterminated block comment")
                    i = j + 2
            else:
                break
        return i

    def tokens(self):
        toks, i = self.lex_seq(0, interp=False)
        return toks

    def lex_seq(self, i, interp):
        """Lex tokens until EOF (interp=False) or the unmatched '}' (interp=True). Returns (tokens, index after)."""
        toks = []
        depth = 0
        s = self.src
        while True:
            i = self.skip_ws(i, interp)
            if i >= self.n:
                if interp:
                    fail("E_SYNTAX", "unterminated interpolation")
                toks.append(Tok("eof", None))
                return toks, i
            c = s[i]
            if interp and c == "}" and depth == 0:
                toks.append(Tok("eof", None))
                return toks, i + 1
            if c == '"':
                if s.startswith('"""', i):
                    tok, i = self.lex_multiline(i, interp)
                else:
                    parts, i = self.scan_string(i + 1, '"')
                    tok = Tok("str", parts)
                toks.append(tok)
                continue
            if c == "'":
                j = i + 1
                buf = []
                while True:
                    if j >= self.n or s[j] == "\n":
                        fail("E_SYNTAX", "unterminated raw string")
                    if s[j] == "'":
                        if s.startswith("''", j):
                            buf.append("'")
                            j += 2
                            continue
                        break
                    buf.append(s[j])
                    j += 1
                toks.append(Tok("str", ["".join(buf)]))
                i = j + 1
                continue
            if c.isdigit() and c.isascii():
                tok, i = self.lex_number(i)
                toks.append(tok)
                continue
            if IDENT_START.match(c):
                m = IDENT_RE.match(s, i)
                w = m.group(0)
                toks.append(Tok("kw" if w in KEYWORDS else "id", w))
                i = m.end()
                continue
            if c == "@":
                m = IDENT_RE.match(s, i + 1)
                if not m or m.group(0) not in ("import", "include"):
                    fail("E_SYNTAX", "unknown directive")
                toks.append(Tok("dir", m.group(0)))
                i = m.end()
                continue
            for p in PUNCT:
                if s.startswith(p, i):
                    if p == "{":
                        depth += 1
                    elif p == "}":
                        depth -= 1
                    toks.append(Tok("op", p))
                    i += len(p)
                    break
            else:
                fail("E_SYNTAX", f"unexpected character {c!r}")

    def lex_number(self, i):
        s = self.src
        for rx, base in ((HEX_RE, 16), (OCT_RE, 8), (BIN_RE, 2)):
            m = rx.match(s, i)
            if m:
                j = m.end()
                if j < self.n and BAD_AFTER_NUM.match(s[j]):
                    fail("E_SYNTAX", "bad numeric literal")
                return Tok("lit", int(m.group(0)[2:].replace("_", ""), base)), j
        m = NUM_RE.match(s, i)
        j = m.end()
        text = m.group(0)
        has_exp = "e" in text or "E" in text
        if not has_exp and j < self.n and s[j].isalpha() and s[j].isascii():
            m2 = re.compile(r"[A-Za-z]+").match(s, j)
            k = m2.end()
            if m2.group(0) in DUR_UNITS:
                while k < self.n and s[k].isdigit():
                    cm = COMP_RE.match(s, k)
                    if not cm.group(1):
                        break
                    k = cm.end()
            text = s[i:k]
            if k < self.n and BAD_AFTER_NUM.match(s[k]):
                fail("E_SYNTAX", "bad unit literal")
            v = parse_unit_number(text, allow_sign=False)
            if v is None:
                fail("E_SYNTAX", "bad unit literal")
            return Tok("lit", v), k
        if j < self.n and BAD_AFTER_NUM.match(s[j]):
            fail("E_SYNTAX", "bad numeric literal")
        clean = text.replace("_", "")
        if "." in clean or has_exp:
            return Tok("lit", Decimal(clean)), j
        return Tok("lit", int(clean)), j

    def lex_multiline(self, i, interp):
        s = self.src
        j = i + 3
        if j >= self.n or s[j] != "\n":
            fail("E_SYNTAX", "text after opening triple quote")
        if interp:
            fail("E_SYNTAX", "newline inside interpolation")
        j += 1
        lines = []
        while True:
            if j >= self.n:
                fail("E_SYNTAX", "unterminated multi-line string")
            e = s.find("\n", j)
            line = s[j:] if e < 0 else s[j:e]
            stripped = line.lstrip(" \t")
            if stripped.startswith('"""'):
                indent = line[: len(line) - len(stripped)]
                after = j + len(indent) + 3
                break
            lines.append(line)
            if e < 0:
                fail("E_SYNTAX", "unterminated multi-line string")
            j = e + 1
        out = []
        for ln in lines:
            if ln.strip(" \t") == "":
                out.append("")
            elif ln.startswith(indent):
                out.append(ln[len(indent):])
            else:
                fail("E_SYNTAX", "bad indentation in multi-line string")
        content = "\n".join(out)
        sub = Lexer(content)
        parts, k = sub.scan_string(0, None)
        return Tok("str", parts), after

    def scan_string(self, i, term):
        """Scan string content from i until `term` (or end of text if term is None). Returns (parts, index after)."""
        s = self.src
        parts = []
        buf = []
        while True:
            if i >= self.n:
                if term is None:
                    break
                fail("E_SYNTAX", "unterminated string")
            c = s[i]
            if term is not None and c == term:
                i += 1
                break
            if c == "\n" and term is not None:
                fail("E_SYNTAX", "newline in string")
            if c == "\\":
                if i + 1 >= self.n:
                    fail("E_SYNTAX", "bad escape")
                e = s[i + 1]
                simple = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r", "$": "$"}
                if e in simple:
                    buf.append(simple[e])
                    i += 2
                    continue
                if e == "u":
                    m = re.compile(r"\{([0-9A-Fa-f]{1,6})\}").match(s, i + 2)
                    if not m:
                        fail("E_SYNTAX", "bad unicode escape")
                    cp = int(m.group(1), 16)
                    if cp > 0x10FFFF or 0xD800 <= cp <= 0xDFFF:
                        fail("E_SYNTAX", "bad code point")
                    buf.append(chr(cp))
                    i = m.end()
                    continue
                fail("E_SYNTAX", "unknown escape")
            if c == "$" and s.startswith("${", i):
                if buf:
                    parts.append("".join(buf))
                    buf = []
                toks, i = self.lex_seq(i + 2, interp=True)
                parts.append(toks)
                continue
            buf.append(c)
            i += 1
        if buf or not parts:
            parts.append("".join(buf))
        return parts, i


# ------------------------------------------------------------------------------------------------- parser
PRIM_TYPES = {"any", "null", "bool", "int", "decimal", "number", "string", "duration", "size", "list", "map"}


class Body:
    __slots__ = ("stmts", "kind", "file")

    def __init__(self, stmts, kind, file):
        self.stmts, self.kind, self.file = stmts, kind, file


class Parser:
    def __init__(self, toks, file, where_depth=0):
        self.t = toks
        self.i = 0
        self.file = file
        self.where = where_depth

    def peek(self, k=0):
        return self.t[min(self.i + k, len(self.t) - 1)]

    def next(self):
        tok = self.t[self.i]
        if tok.kind != "eof":
            self.i += 1
        return tok

    def is_op(self, v, k=0):
        tok = self.peek(k)
        return tok.kind == "op" and tok.val == v

    def is_kw(self, v, k=0):
        tok = self.peek(k)
        return tok.kind == "kw" and tok.val == v

    def expect_op(self, v):
        if not self.is_op(v):
            fail("E_SYNTAX", f"expected {v!r}, got {self.peek()!r}")
        return self.next()

    def expect_kw(self, v):
        if not self.is_kw(v):
            fail("E_SYNTAX", f"expected {v!r}")
        return self.next()

    def plain_string(self, tok):
        if tok.kind != "str" or len(tok.val) != 1 or not isinstance(tok.val[0], str):
            fail("E_SYNTAX", "expected a plain string literal")
        return tok.val[0]

    # -------- bodies
    def parse_file(self):
        body = self.parse_body("top")
        if self.peek().kind != "eof":
            fail("E_SYNTAX", "unexpected token")
        return body

    def parse_body(self, kind):
        stmts = []
        lets = set()
        while True:
            tok = self.peek()
            if tok.kind == "eof" or (tok.kind == "op" and tok.val == "}"):
                break
            st = self.parse_stmt(kind)
            if st[0] == "let":
                if st[1] in lets:
                    fail("E_SYNTAX", "duplicate let")
                lets.add(st[1])
            stmts.append(st)
            if self.is_op(",") or self.is_op(";"):
                self.next()
                if self.is_op(",") or self.is_op(";"):
                    fail("E_SYNTAX", "double separator")
        return Body(stmts, kind, self.file)

    def parse_stmt(self, kind):
        tok = self.peek()
        if tok.kind == "kw" and tok.val == "let":
            self.next()
            name = self.next()
            if name.kind != "id":
                fail("E_SYNTAX", "let needs a name")
            self.expect_op("=")
            return ("let", name.val, self.parse_expr())
        if tok.kind == "kw" and tok.val == "assert":
            if kind == "map":
                fail("E_SYNTAX", "assert not allowed in map literal")
            self.next()
            e = self.parse_expr()
            if self.is_kw("else"):
                self.next()
                self.plain_string(self.next())
            return ("assert", e)
        if tok.kind == "kw" and tok.val == "delete":
            self.next()
            return ("delete", self.parse_path())
        if tok.kind == "kw" and tok.val == "schema":
            if kind != "top":
                fail("E_SYNTAX", "schema only at top level")
            return self.parse_schema()
        if tok.kind == "dir":
            self.next()
            if tok.val == "import":
                if kind != "top":
                    fail("E_SYNTAX", "@import only at top level")
                p = self.plain_string(self.next())
                a = self.next()
                if a.kind != "id" or a.val != "as":
                    fail("E_SYNTAX", "expected 'as'")
                alias = self.next()
                if alias.kind != "id":
                    fail("E_SYNTAX", "expected alias")
                return ("import", p, alias.val, self.file)
            if kind == "map":
                fail("E_SYNTAX", "@include not allowed in map literal")
            p = self.plain_string(self.next())
            return ("include", p, self.file)
        if tok.kind in ("id", "str"):
            path = self.parse_path()
            annot = None
            if self.is_op(":"):
                self.next()
                annot = self.parse_type()
            if self.is_op("{"):
                self.next()
                body = self.parse_body("block" if kind != "map" else "map")
                self.expect_op("}")
                return ("set", path, annot, "{", body)
            for op in ("=", "+=", "?="):
                if self.is_op(op):
                    self.next()
                    return ("set", path, annot, op, self.parse_expr())
            fail("E_SYNTAX", "expected '=', '+=', '?=' or '{'")
        fail("E_SYNTAX", f"unexpected token {tok!r}")

    def parse_path(self):
        tok = self.next()
        if tok.kind == "id":
            path = [tok.val]
        elif tok.kind == "str":
            path = [self.plain_string(tok)]
        else:
            fail("E_SYNTAX", "expected key")
        while self.is_op("."):
            self.next()
            path.append(self.member_name())
        return path

    def member_name(self):
        tok = self.next()
        if tok.kind in ("id", "kw"):
            return tok.val
        if tok.kind == "str":
            return self.plain_string(tok)
        fail("E_SYNTAX", "expected member name")

    def parse_schema(self):
        self.next()
        name = self.next()
        if name.kind != "id" or name.val in PRIM_TYPES:
            fail("E_SYNTAX", "bad schema name")
        ext = None
        if self.is_kw("extends"):
            self.next()
            a = self.next()
            if a.kind != "id":
                fail("E_SYNTAX", "bad extends")
            if self.is_op("."):
                self.next()
                b = self.next()
                if b.kind != "id":
                    fail("E_SYNTAX", "bad extends")
                ext = (a.val, b.val)
            else:
                ext = (None, a.val)
        self.expect_op("{")
        fields = []
        names = set()
        is_open = False
        while not self.is_op("}"):
            if self.is_op("..."):
                self.next()
                if is_open:
                    fail("E_SYNTAX", "duplicate ...")
                is_open = True
            else:
                tok = self.next()
                if tok.kind == "id":
                    fname = tok.val
                elif tok.kind == "str":
                    fname = self.plain_string(tok)
                else:
                    fail("E_SYNTAX", "bad field")
                optional = False
                if self.is_op("?"):
                    self.next()
                    optional = True
                self.expect_op(":")
                ftype = self.parse_type()
                default = None
                if self.is_op("="):
                    if optional:
                        fail("E_SYNTAX", "optional field with default")
                    self.next()
                    default = self.parse_expr()
                if fname in names:
                    fail("E_SYNTAX", "duplicate field")
                names.add(fname)
                fields.append((fname, optional, ftype, default))
            if self.is_op(",") or self.is_op(";"):
                self.next()
                if self.is_op(",") or self.is_op(";"):
                    fail("E_SYNTAX", "double separator")
        self.expect_op("}")
        return ("schema", name.val, ext, fields, is_open)

    # -------- types
    def parse_type(self):
        alts = [self.parse_talt()]
        while self.is_op("|"):
            self.next()
            alts.append(self.parse_talt())
        return alts[0] if len(alts) == 1 else ("union", alts)

    def parse_talt(self):
        t = self.parse_tbase()
        if self.is_op("?"):
            self.next()
            t = ("opt", t)
        if self.is_kw("where"):
            self.next()
            self.where += 1
            e = self.parse_expr()
            self.where -= 1
            t = ("where", t, e)
        return t

    def parse_tbase(self):
        tok = self.next()
        if tok.kind == "kw" and tok.val == "null":
            return ("prim", "null")
        if tok.kind == "kw" and tok.val in ("true", "false"):
            return ("lit", tok.val == "true")
        if tok.kind == "str":
            return ("lit", self.plain_string(tok))
        if tok.kind == "lit" and type(tok.val) is int:
            return ("lit", tok.val)
        if tok.kind == "op" and tok.val == "-":
            n = self.next()
            if n.kind != "lit" or type(n.val) is not int:
                fail("E_SYNTAX", "bad literal type")
            return ("lit", -n.val)
        if tok.kind == "op" and tok.val == "(":
            t = self.parse_type()
            self.expect_op(")")
            return t
        if tok.kind == "id":
            if tok.val in ("list", "map"):
                inner = None
                if self.is_op("<"):
                    self.next()
                    inner = self.parse_type()
                    self.expect_op(">")
                return ("listt" if tok.val == "list" else "mapt", inner)
            if tok.val in PRIM_TYPES:
                return ("prim", tok.val)
            if self.is_op("."):
                self.next()
                b = self.next()
                if b.kind != "id":
                    fail("E_SYNTAX", "bad type name")
                return ("named", tok.val, b.val)
            return ("named", None, tok.val)
        fail("E_SYNTAX", "bad type")

    # -------- expressions
    def parse_expr(self):
        if self.is_kw("if"):
            self.next()
            c = self.parse_expr()
            self.expect_kw("then")
            a = self.parse_expr()
            self.expect_kw("else")
            b = self.parse_expr()
            return ("if", c, a, b)
        return self.parse_coalesce()

    def parse_coalesce(self):
        a = self.parse_or()
        if self.is_op("??"):
            self.next()
            return ("coalesce", a, self.parse_coalesce())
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

    def cmp_op(self):
        tok = self.peek()
        if tok.kind == "op" and tok.val in ("==", "!=", "<", "<=", ">", ">="):
            return tok.val, 1
        if tok.kind == "kw" and tok.val == "in":
            return "in", 1
        if tok.kind == "kw" and tok.val == "not" and self.is_kw("in", 1):
            return "not in", 2
        return None, 0

    def parse_cmp(self):
        a = self.parse_add()
        op, n = self.cmp_op()
        if op:
            for _ in range(n):
                self.next()
            b = self.parse_add()
            if self.cmp_op()[0]:
                fail("E_SYNTAX", "comparison operators are non-associative")
            return ("bin", op, a, b)
        return a

    def parse_add(self):
        a = self.parse_mul()
        while self.is_op("+") or self.is_op("-"):
            op = self.next().val
            a = ("bin", op, a, self.parse_mul())
        return a

    def parse_mul(self):
        a = self.parse_unary()
        while self.is_op("*") or self.is_op("/") or self.is_op("%"):
            op = self.next().val
            a = ("bin", op, a, self.parse_unary())
        return a

    def parse_unary(self):
        if self.is_op("-"):
            self.next()
            return ("neg", self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self):
        e = self.parse_primary()
        while True:
            if self.is_op("."):
                self.next()
                e = ("member", e, self.member_name(), False)
            elif self.is_op("?."):
                self.next()
                e = ("member", e, self.member_name(), True)
            elif self.is_op("["):
                self.next()
                if self.is_op(":"):
                    lo = None
                else:
                    lo = self.parse_expr()
                    if self.is_op("]"):
                        self.next()
                        e = ("index", e, lo)
                        continue
                self.expect_op(":")
                hi = None if self.is_op("]") else self.parse_expr()
                self.expect_op("]")
                e = ("slice", e, lo, hi)
            else:
                return e

    def parse_primary(self):
        tok = self.next()
        k = tok.kind
        if k == "lit":
            return ("lit", tok.val)
        if k == "str":
            parts = []
            for p in tok.val:
                if isinstance(p, str):
                    parts.append(p)
                else:
                    sub = Parser(p, self.file, self.where)
                    if sub.peek().kind == "eof":
                        fail("E_SYNTAX", "empty interpolation")
                    e = sub.parse_expr()
                    if sub.peek().kind != "eof":
                        fail("E_SYNTAX", "bad interpolation")
                    parts.append(e)
            if len(parts) == 1 and isinstance(parts[0], str):
                return ("lit", parts[0])
            return ("str", parts)
        if k == "kw":
            v = tok.val
            if v == "true":
                return ("lit", True)
            if v == "false":
                return ("lit", False)
            if v == "null":
                return ("lit", None)
            if v == "root":
                return ("root",)
            fail("E_SYNTAX", f"unexpected keyword {v}")
        if k == "id":
            if self.is_op("("):
                self.next()
                args = []
                while not self.is_op(")"):
                    args.append(self.parse_expr())
                    if self.is_op(","):
                        self.next()
                    elif not self.is_op(")"):
                        fail("E_SYNTAX", "expected , or )")
                self.next()
                return ("call", tok.val, args)
            return ("ident", tok.val)
        if k == "op":
            v = tok.val
            if v == "$":
                if self.where <= 0:
                    fail("E_SYNTAX", "$ outside where clause")
                return ("dollar",)
            if v == "(":
                e = self.parse_expr()
                self.expect_op(")")
                return ("paren", e)
            if v == "[":
                if self.is_kw("for"):
                    clauses = self.parse_clauses()
                    self.expect_op(":")
                    val = self.parse_expr()
                    self.expect_op("]")
                    return ("listcomp", clauses, val)
                items = []
                while not self.is_op("]"):
                    items.append(self.parse_expr())
                    if self.is_op(","):
                        self.next()
                    elif not self.is_op("]"):
                        fail("E_SYNTAX", "expected , or ]")
                self.next()
                return ("list", items)
            if v == "{":
                if self.is_kw("for"):
                    clauses = self.parse_clauses()
                    self.expect_op(":")
                    ke = self.parse_expr()
                    self.expect_op("=>")
                    ve = self.parse_expr()
                    self.expect_op("}")
                    return ("mapcomp", clauses, ke, ve)
                body = self.parse_body("map")
                self.expect_op("}")
                return ("map", body)
        fail("E_SYNTAX", f"unexpected token {tok!r}")

    def parse_clauses(self):
        clauses = []
        while True:
            if self.is_kw("for"):
                self.next()
                a = self.next()
                if a.kind != "id":
                    fail("E_SYNTAX", "bad loop variable")
                b = None
                if self.is_op(","):
                    self.next()
                    bt = self.next()
                    if bt.kind != "id":
                        fail("E_SYNTAX", "bad loop variable")
                    b = bt.val
                    if b == a.val:
                        fail("E_SYNTAX", "duplicate loop variable")
                self.expect_kw("in")
                clauses.append(("for", a.val, b, self.parse_expr()))
            elif self.is_kw("if") and clauses:
                self.next()
                clauses.append(("if", self.parse_expr()))
            else:
                return clauses


def parse_source(src: str, file: str) -> Body:
    src = src.replace("\r\n", "\n")
    toks = Lexer(src).tokens()
    return Parser(toks, file).parse_file()


# ------------------------------------------------------------------------------------------------- model
class Struct:
    __slots__ = ("base", "log", "annots", "mat", "busy", "cache", "busyk", "inh")

    def __init__(self, base=None):
        self.base = base
        self.log = []
        self.annots = {}
        self.mat = None
        self.busy = False
        self.cache = {}
        self.busyk = set()
        self.inh = {}


class Def:
    __slots__ = ("kind", "expr", "frame", "prev", "val", "busy", "struct", "key")

    def __init__(self, kind, expr=None, frame=None, prev=None):
        self.kind, self.expr, self.frame, self.prev = kind, expr, frame, prev
        self.val = ABSENT
        self.busy = False


class Frame:
    __slots__ = ("kind", "lets", "struct", "parent", "doc", "vars", "value")

    def __init__(self, kind, parent, doc, lets=None, struct=None, vars=None, value=None):
        self.kind, self.parent, self.doc = kind, parent, doc
        self.lets, self.struct, self.vars, self.value = lets, struct, vars, value


class Doc:
    def __init__(self, path):
        self.path = path
        self.root = Struct()
        self.imports = {}
        self.schemas = {}
        self.asserts = []
        self.frame = None
        self.value = ABSENT
        self.busy = False


class Schema:
    def __init__(self, decl, doc):
        _, self.name, self.ext, self.fields, self.open = decl
        self.doc = doc
        self.resolved = None
        self.busy = False


def norm_path(base_file: str, p: str) -> str:
    if p.startswith("/"):
        segs = []
    else:
        segs = base_file.split("/")[:-1]
    for s in p.split("/"):
        if s in ("", "."):
            continue
        if s == "..":
            if not segs:
                fail("E_IMPORT", "path escapes root")
            segs.pop()
        else:
            segs.append(s)
    return "/".join(segs)


class Evaluator:
    def __init__(self, files: dict[str, str]):
        self.files = {k: v for k, v in files.items()}
        self.parsed = {}
        self.docs = {}
        self.stack = []
        self.slot_cache = {}
        self.slot_busy = set()

    # ---------------------------------------------------------------- phase 1
    def parse(self, path):
        if path not in self.parsed:
            self.parsed[path] = parse_source(self.files[path], path)
        return self.parsed[path]

    def load_doc(self, path) -> Doc:
        if path in self.stack:
            fail("E_IMPORT", "import cycle")
        if path in self.docs:
            return self.docs[path]
        if path not in self.files:
            fail("E_IMPORT", f"no such file {path}")
        body = self.parse(path)
        doc = Doc(path)
        self.stack.append(path)
        doc.frame = Frame("body", None, doc, lets={}, struct=doc.root)
        self.process_body(body.stmts, doc.frame, "top")
        self.stack.pop()
        self.docs[path] = doc
        return doc

    def current(self, S: Struct, k: str):
        """('set', def) | ('del', None) | ('inh', Inherited def) | ('none', None)"""
        for op in reversed(S.log):
            if op[1] == k:
                return ("set", op[2]) if op[0] == "set" else ("del", None)
        if S.base is not None:
            if k not in S.inh:
                d = Def("inh")
                d.struct, d.key = S, k
                S.inh[k] = d
            return ("inh", S.inh[k])
        return ("none", None)

    def open_struct(self, S: Struct, k: str) -> Struct:
        st, d = self.current(S, k)
        if st == "set" and isinstance(d, Struct):
            return d
        new = Struct(base=d if st in ("set", "inh") else None)
        S.log.append(("set", k, new))
        return new

    def make_sugar_struct(self, body, frame):
        S = Struct()
        f = Frame("body", frame, frame.doc, lets={}, struct=S)
        self.process_body(body.stmts, f, "map")
        return S

    def process_body(self, stmts, frame: Frame, kind: str):
        doc = frame.doc
        for st in stmts:
            tag = st[0]
            if tag == "let":
                if st[1] in frame.lets:
                    fail("E_SYNTAX", "duplicate let")
                frame.lets[st[1]] = Def("let", st[2], frame)
            elif tag == "assert":
                doc.asserts.append((st[1], frame))
            elif tag == "schema":
                if kind != "top":
                    fail("E_SYNTAX", "schema not at top level")
                if st[1] in doc.schemas:
                    fail("E_SYNTAX", "duplicate schema")
                doc.schemas[st[1]] = Schema(st, doc)
            elif tag == "import":
                if kind != "top":
                    fail("E_SYNTAX", "@import not at top level")
                _, p, alias, file = st
                if alias in doc.imports:
                    fail("E_SYNTAX", "duplicate import alias")
                target = norm_path(file, p)
                if target not in self.files:
                    fail("E_IMPORT", f"no such file {target}")
                doc.imports[alias] = self.load_doc(target)
            elif tag == "include":
                _, p, file = st
                target = norm_path(file, p)
                if target not in self.files:
                    fail("E_IMPORT", f"no such file {target}")
                if target in self.stack:
                    fail("E_IMPORT", "include cycle")
                body = self.parse(target)
                self.stack.append(target)
                self.process_body(body.stmts, frame, kind)
                self.stack.pop()
            elif tag == "delete":
                path = st[1]
                S, f = frame.struct, frame
                for k in path[:-1]:
                    S = self.open_struct(S, k)
                    f = Frame("body", f, doc, lets={}, struct=S)
                S.log.append(("del", path[-1], None))
                S.annots.pop(path[-1], None)
            elif tag == "set":
                _, path, annot, op, rhs = st
                S, f = frame.struct, frame
                for k in path[:-1]:
                    S = self.open_struct(S, k)
                    f = Frame("body", f, doc, lets={}, struct=S)
                k = path[-1]
                if op == "{":
                    sub = self.open_struct(S, k)
                    if annot is not None:
                        S.annots.setdefault(k, []).append((annot, f))
                    nf = Frame("body", f, doc, lets={}, struct=sub)
                    self.process_body(rhs.stmts, nf, "block" if kind != "map" else "map")
                    continue
                cur, cd = self.current(S, k)
                if op == "=":
                    d = self.make_sugar_struct(rhs[1], f) if rhs[0] == "map" else Def("expr", rhs, f)
                    S.log.append(("set", k, d))
                elif op == "+=":
                    if cur in ("set", "inh"):
                        S.log.append(("set", k, Def("append", rhs, f, prev=cd)))
                    else:
                        S.log.append(("set", k, Def("expr", rhs, f)))
                else:  # ?=
                    if cur == "inh":
                        S.log.append(("set", k, Def("default", rhs, f, prev=cd)))
                    elif cur in ("none", "del"):
                        d = self.make_sugar_struct(rhs[1], f) if rhs[0] == "map" else Def("expr", rhs, f)
                        S.log.append(("set", k, d))
                if annot is not None:
                    S.annots.setdefault(k, []).append((annot, f))
            else:
                raise AssertionError(tag)

    # ---------------------------------------------------------------- phase 2: definitions and slots
    def static_has(self, S: Struct, k: str) -> bool:
        st, d = self.current(S, k)
        return st == "set"

    def def_value(self, d):
        """Value of a definition; may return ABSENT (only for inherited)."""
        if isinstance(d, Struct):
            return self.materialize(d)
        if d.val is not ABSENT:
            return d.val
        if d.kind == "inh":
            bv = self.base_value(d.struct)
            return bv.get(d.key, ABSENT)
        if d.busy:
            fail("E_CYCLE", "cycle")
        d.busy = True
        if d.kind in ("expr", "let"):
            v = self.eval(d.expr, d.frame)
        elif d.kind == "append":
            pv = self.def_value(d.prev)
            ev = self.eval(d.expr, d.frame)
            v = ev if pv is ABSENT else binop("+", pv, ev)
        elif d.kind == "default":
            pv = self.def_value(d.prev)
            v = self.eval(d.expr, d.frame) if pv is ABSENT else pv
        else:
            raise AssertionError(d.kind)
        d.busy = False
        d.val = v
        return v

    def base_value(self, S: Struct) -> dict:
        if S.base is None:
            return {}
        bv = self.def_value(S.base)
        if bv is ABSENT:
            return {}
        if not is_map(bv):
            fail("E_TYPE", "cannot apply keys to a non-map value")
        return bv

    def slot_value(self, S: Struct, k: str):
        if k in S.cache:
            return S.cache[k]
        if k in S.busyk:
            fail("E_CYCLE", "cycle")
        S.busyk.add(k)
        st, d = self.current(S, k)
        assert st == "set"
        v = self.def_value(d)
        for (t, f) in S.annots.get(k, []):
            v = self.check_top(t, v, f)
        S.busyk.discard(k)
        S.cache[k] = v
        return v

    def final_entries(self, S: Struct):
        od = {}
        if S.base is not None:
            for k, v in self.base_value(S).items():
                od[k] = ("val", v)
        for op in S.log:
            if op[0] == "set":
                od[op[1]] = ("slot", None)
            else:
                od.pop(op[1], None)
        return od

    def materialize(self, S: Struct) -> dict:
        if S.mat is not None:
            return S.mat
        if S.busy:
            fail("E_CYCLE", "cycle")
        S.busy = True
        out = {}
        for k, (kind, v) in self.final_entries(S).items():
            out[k] = v if kind == "val" else self.slot_value(S, k)
        S.busy = False
        S.mat = out
        return out

    def walk(self, S: Struct) -> str:
        parts = []
        for k, (kind, v) in self.final_entries(S).items():
            if k.startswith("_"):
                continue
            if kind == "val":
                txt = export(v)
            else:
                st, d = self.current(S, k)
                if isinstance(d, Struct) and not S.annots.get(k):
                    txt = self.walk(d)
                else:
                    txt = export(self.slot_value(S, k))
            parts.append(json_str(k) + ":" + txt)
        return "{" + ",".join(parts) + "}"

    def import_value(self, doc: Doc):
        if doc.value is not ABSENT:
            return doc.value
        if doc.busy:
            fail("E_CYCLE", "cycle through import")
        doc.busy = True
        v = self.materialize(doc.root)
        self.run_asserts(doc)
        doc.busy = False
        doc.value = v
        return v

    def run_asserts(self, doc: Doc):
        for e, f in doc.asserts:
            r = self.eval(e, f)
            if type(r) is not bool:
                fail("E_TYPE", "assert needs a bool")
            if not r:
                fail("E_ASSERT", "assertion failed")

    # ---------------------------------------------------------------- references
    def lookup(self, name, frame: Frame):
        f = frame
        while f is not None:  # comprehension variables shadow every other name (spec 5.2, 6.10)
            if f.kind == "comp" and name in f.vars:
                return ("val", f.vars[name])
            f = f.parent
        f = frame
        while f is not None:
            if f.kind == "body":
                if name in f.lets:
                    return ("val", self.def_value(f.lets[name]))
                if self.static_has(f.struct, name):
                    return ("slot", f.struct, name)
            f = f.parent
        doc = frame.doc
        if name in doc.imports:
            return ("val", self.import_value(doc.imports[name]))
        fail("E_NAME", f"unknown name {name}")

    def as_struct(self, r):
        if r[0] == "struct":
            return r[1]
        if r[0] == "slot":
            S, k = r[1], r[2]
            st, d = self.current(S, k)
            if isinstance(d, Struct) and not S.annots.get(k):
                return d
        return None

    def force(self, r):
        if r[0] == "val":
            return r[1]
        if r[0] == "slot":
            return self.slot_value(r[1], r[2])
        return self.materialize(r[1])

    def struct_member(self, S: Struct, k: str, optional: bool):
        st, d = self.current(S, k)
        if st == "set":
            return ("slot", S, k)
        if st == "inh":
            bv = self.base_value(S)
            if k in bv:
                return ("val", bv[k])
        if optional:
            return ("val", None)
        fail("E_KEY", f"no key {k}")

    def eval_ref(self, e, frame):
        tag = e[0]
        if tag == "ident":
            return self.lookup(e[1], frame)
        if tag == "root":
            return ("struct", frame.doc.root)
        if tag == "member":
            r = self.eval_ref(e[1], frame)
            S = self.as_struct(r)
            if S is not None:
                return self.struct_member(S, e[2], e[3])
            return ("val", self.member(self.force(r), e[2], e[3]))
        if tag == "index":
            r = self.eval_ref(e[1], frame)
            S = self.as_struct(r)
            if S is not None:
                iv = self.eval(e[2], frame)
                if type(iv) is not str:
                    fail("E_TYPE", "map index must be a string")
                return self.struct_member(S, iv, False)
            obj = self.force(r)
            iv = self.eval(e[2], frame)
            return ("val", self.index(obj, iv))
        return ("val", self.eval(e, frame))

    def member(self, obj, k, optional):
        if optional and obj is None:
            return None
        if not is_map(obj):
            fail("E_TYPE", f"cannot access .{k} on {type_name(obj)}")
        if k in obj:
            return obj[k]
        if optional:
            return None
        fail("E_KEY", f"no key {k}")

    def index(self, obj, iv):
        t = type(obj)
        if t in (list, str):
            if type(iv) is not int:
                fail("E_TYPE", "index must be an int")
            n = len(obj)
            j = iv + n if iv < 0 else iv
            if not 0 <= j < n:
                fail("E_INDEX", "index out of range")
            return obj[j]
        if t is dict:
            if type(iv) is not str:
                fail("E_TYPE", "map index must be a string")
            if iv not in obj:
                fail("E_KEY", f"no key {iv}")
            return obj[iv]
        fail("E_TYPE", f"cannot index {type_name(obj)}")

    # ---------------------------------------------------------------- expressions
    def eval(self, e, frame):
        tag = e[0]
        if tag == "lit":
            return e[1]
        if tag in ("ident", "root", "member", "index"):
            return self.force(self.eval_ref(e, frame))
        if tag == "paren":
            return self.eval(e[1], frame)
        if tag == "str":
            out = []
            for p in e[1]:
                if isinstance(p, str):
                    out.append(p)
                else:
                    v = self.eval(p, frame)
                    if type(v) in (list, dict):
                        fail("E_TYPE", "cannot interpolate a list or map")
                    out.append(to_string(v))
            return "".join(out)
        if tag == "bin":
            a = self.eval(e[2], frame)
            b = self.eval(e[3], frame)
            return binop(e[1], a, b)
        if tag == "neg":
            v = self.eval(e[1], frame)
            if is_num(v):
                return -v
            if type(v) is Duration:
                return Duration(-v.ms)
            if type(v) is Size:
                return mk_size(-v.b)
            fail("E_TYPE", "cannot negate")
        if tag == "not":
            v = self.eval(e[1], frame)
            if type(v) is not bool:
                fail("E_TYPE", "not needs a bool")
            return not v
        if tag in ("and", "or"):
            a = self.eval(e[1], frame)
            if type(a) is not bool:
                fail("E_TYPE", f"{tag} needs bools")
            if (tag == "and" and not a) or (tag == "or" and a):
                return a
            b = self.eval(e[2], frame)
            if type(b) is not bool:
                fail("E_TYPE", f"{tag} needs bools")
            return b
        if tag == "coalesce":
            a = self.eval(e[1], frame)
            return self.eval(e[2], frame) if a is None else a
        if tag == "if":
            c = self.eval(e[1], frame)
            if type(c) is not bool:
                fail("E_TYPE", "if needs a bool")
            return self.eval(e[2] if c else e[3], frame)
        if tag == "slice":
            obj = self.eval(e[1], frame)
            lo = None if e[2] is None else self.eval(e[2], frame)
            hi = None if e[3] is None else self.eval(e[3], frame)
            if type(obj) not in (list, str):
                fail("E_TYPE", "cannot slice")
            for b in (lo, hi):
                if b is not None and type(b) is not int:
                    fail("E_TYPE", "slice bounds must be ints")
            return obj[lo:hi]
        if tag == "list":
            return [self.eval(x, frame) for x in e[1]]
        if tag == "map":
            S = self.make_sugar_struct(e[1], frame)
            return self.materialize(S)
        if tag == "listcomp":
            out = []
            self.run_clauses(e[1], 0, frame, lambda f: out.append(self.eval(e[2], f)))
            return out
        if tag == "mapcomp":
            out = {}

            def emit(f):
                k = self.eval(e[2], f)
                if type(k) is not str:
                    fail("E_TYPE", "map comprehension key must be a string")
                v = self.eval(e[3], f)
                if k in out:
                    fail("E_VALUE", "duplicate key in map comprehension")
                out[k] = v
            self.run_clauses(e[1], 0, frame, emit)
            return out
        if tag == "call":
            if e[1] not in BUILTINS:
                fail("E_NAME", f"unknown function {e[1]}")
            args = [self.eval(a, frame) for a in e[2]]
            return call_builtin(self, e[1], args)
        if tag == "dollar":
            f = frame
            while f.kind != "dollar":
                f = f.parent
            return f.value
        raise AssertionError(tag)

    def run_clauses(self, clauses, i, frame, emit):
        if i == len(clauses):
            emit(frame)
            return
        c = clauses[i]
        if c[0] == "if":
            v = self.eval(c[1], frame)
            if type(v) is not bool:
                fail("E_TYPE", "comprehension filter needs a bool")
            if v:
                self.run_clauses(clauses, i + 1, frame, emit)
            return
        _, a, b, src = c
        coll = self.eval(src, frame)
        if type(coll) is list:
            pairs = list(enumerate(coll))
            for idx, x in pairs:
                vars_ = {a: x} if b is None else {a: idx, b: x}
                self.run_clauses(clauses, i + 1, Frame("comp", frame, frame.doc, vars=vars_), emit)
        elif type(coll) is dict:
            for k, x in list(coll.items()):
                vars_ = {a: k} if b is None else {a: k, b: x}
                self.run_clauses(clauses, i + 1, Frame("comp", frame, frame.doc, vars=vars_), emit)
        else:
            fail("E_TYPE", f"cannot iterate over {type_name(coll)}")

    # ---------------------------------------------------------------- schemas
    def check_top(self, t, v, frame):
        try:
            return self.conform(t, v, frame)
        except Mismatch:
            fail("E_SCHEMA", "value does not conform")

    def resolve_schema(self, alias, name, doc: Doc) -> Schema:
        if alias is not None:
            if alias not in doc.imports:
                fail("E_NAME", f"unknown import alias {alias}")
            doc = doc.imports[alias]
        if name not in doc.schemas:
            fail("E_NAME", f"unknown type {name}")
        return doc.schemas[name]

    def schema_fields(self, sc: Schema):
        if sc.resolved is not None:
            return sc.resolved
        if sc.busy:
            fail("E_CYCLE", "schema extends cycle")
        sc.busy = True
        fields = {}
        is_open = sc.open
        if sc.ext is not None:
            parent = self.resolve_schema(sc.ext[0], sc.ext[1], sc.doc)
            pf, po = self.schema_fields(parent)
            for f in pf:
                fields[f[0]] = f
            is_open = is_open or po
        for f in sc.fields:
            fields[f[0]] = (f[0], f[1], f[2], f[3], sc.doc)
        sc.busy = False
        sc.resolved = (list(fields.values()), is_open)
        return sc.resolved

    def conform(self, t, v, frame):
        tag = t[0]
        if tag == "prim":
            n = t[1]
            ok = {"any": True, "null": v is None, "bool": type(v) is bool, "int": type(v) is int,
                  "decimal": type(v) is Decimal, "number": is_num(v), "string": type(v) is str,
                  "duration": type(v) is Duration, "size": type(v) is Size}[n]
            if not ok:
                raise Mismatch()
            return v
        if tag == "listt":
            if type(v) is not list:
                raise Mismatch()
            return v if t[1] is None else [self.conform(t[1], x, frame) for x in v]
        if tag == "mapt":
            if type(v) is not dict:
                raise Mismatch()
            return v if t[1] is None else {k: self.conform(t[1], x, frame) for k, x in v.items()}
        if tag == "lit":
            if type(v) is not type(t[1]) or v != t[1]:
                raise Mismatch()
            return v
        if tag == "union":
            for alt in t[1]:
                try:
                    return self.conform(alt, v, frame)
                except Mismatch:
                    continue
            raise Mismatch()
        if tag == "opt":
            if v is None:
                return None
            return self.conform(t[1], v, frame)
        if tag == "where":
            r = self.conform(t[1], v, frame)
            if t[1][0] == "opt" and v is None:
                return r
            b = self.eval(t[2], Frame("dollar", frame, frame.doc, value=r))
            if type(b) is not bool:
                fail("E_TYPE", "where clause must be a bool")
            if not b:
                raise Mismatch()
            return r
        if tag == "named":
            sc = self.resolve_schema(t[1], t[2], frame.doc)
            return self.conform_schema(sc, v)
        raise AssertionError(tag)

    def conform_schema(self, sc: Schema, v):
        fields, is_open = self.schema_fields(sc)
        if type(v) is not dict:
            raise Mismatch()
        out = dict(v)
        names = set()
        for (name, optional, ftype, default, fdoc) in fields:
            names.add(name)
            sframe = fdoc.frame
            if name in v:
                out[name] = self.conform(ftype, v[name], sframe)
            elif default is not None:
                dv = self.eval(default, sframe)
                out[name] = self.conform(ftype, dv, sframe)
            elif optional:
                continue
            else:
                raise Mismatch()
        if not is_open:
            for k in v:
                if k not in names and not k.startswith("_"):
                    raise Mismatch()
        return out


# ------------------------------------------------------------------------------------------------- builtins
B64_RE = re.compile(r"(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?")
FMT_SPEC = re.compile(r"(?:(.)?([<>^]))?([0-9]+)?(?:\.([0-9]+))?", re.S)


def need(cond, code="E_TYPE", msg="bad argument"):
    if not cond:
        fail(code, msg)


def _str(x):
    need(type(x) is str, "E_TYPE", "expected a string")
    return x


def _int(x):
    need(type(x) is int, "E_TYPE", "expected an int")
    return x


def _list(x):
    need(type(x) is list, "E_TYPE", "expected a list")
    return x


def _map(x):
    need(type(x) is dict, "E_TYPE", "expected a map")
    return x


def ascii_case(s, upper):
    if upper:
        return "".join(chr(ord(c) - 32) if "a" <= c <= "z" else c for c in s)
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in s)


def b_format(fmt, *args):
    _str(fmt)
    out = []
    i, n = 0, len(fmt)
    auto, mode = 0, None
    while i < n:
        c = fmt[i]
        if c == "{":
            if fmt.startswith("{{", i):
                out.append("{")
                i += 2
                continue
            j = fmt.find("}", i)
            if j < 0:
                fail("E_VALUE", "unterminated field")
            field = fmt[i + 1:j]
            if ":" in field:
                idx, spec = field.split(":", 1)
            else:
                idx, spec = field, ""
            if idx == "":
                if mode == "manual":
                    fail("E_VALUE", "mixed numbering")
                mode = "auto"
                k = auto
                auto += 1
            elif re.fullmatch(r"[0-9]+", idx):
                if mode == "auto":
                    fail("E_VALUE", "mixed numbering")
                mode = "manual"
                k = int(idx)
            else:
                fail("E_VALUE", "bad field")
            if k >= len(args):
                fail("E_VALUE", "missing argument")
            m = FMT_SPEC.fullmatch(spec)
            if not m:
                fail("E_VALUE", "bad format spec")
            fill, align, width, prec = m.group(1), m.group(2), m.group(3), m.group(4)
            v = args[k]
            if prec is not None:
                need(is_num(v), "E_TYPE", "precision needs a number")
                q = Decimal(v).quantize(Decimal(1).scaleb(-int(prec)), rounding=ROUND_HALF_EVEN)
                text = format(q, "f")
                if q == 0 and text.startswith("-"):
                    text = text[1:]
            else:
                if type(v) in (list, dict):
                    fail("E_TYPE", "cannot format list/map")
                text = to_string(v)
            w = int(width) if width is not None else 0
            if len(text) < w:
                pad = w - len(text)
                fc = fill if fill is not None else " "
                al = align or (">" if is_num(v) else "<")
                if al == "<":
                    text = text + fc * pad
                elif al == ">":
                    text = fc * pad + text
                else:
                    text = fc * (pad // 2) + text + fc * (pad - pad // 2)
            out.append(text)
            i = j + 1
        elif c == "}":
            if fmt.startswith("}}", i):
                out.append("}")
                i += 2
                continue
            fail("E_VALUE", "single }")
        else:
            out.append(c)
            i += 1
    return "".join(out)


def b_matches(s, pat):
    _str(s)
    _str(pat)
    rx = []
    i = 0
    while i < len(pat):
        c = pat[i]
        if c == "*":
            rx.append(".*")
        elif c == "?":
            rx.append(".")
        elif c == "\\":
            if i + 1 >= len(pat):
                fail("E_VALUE", "trailing backslash")
            i += 1
            rx.append(re.escape(pat[i]))
        else:
            rx.append(re.escape(c))
        i += 1
    return re.fullmatch("".join(rx), s, re.S) is not None


def b_minmax(args, want):
    if len(args) == 1:
        items = _list(args[0])
        if not items:
            fail("E_VALUE", "empty list")
    else:
        items = list(args)
    best = items[0]
    for x in items[1:]:
        c = compare(x, best)
        if (want < 0 and c < 0) or (want > 0 and c > 0):
            best = x
    if len(items) == 1:
        if order_class(best) is None:
            fail("E_TYPE", "not comparable")
    return best


def b_sum(xs):
    _list(xs)
    if not xs:
        return 0
    if all(is_num(x) for x in xs):
        if all(type(x) is int for x in xs):
            return sum(xs)
        return sum((Decimal(x) for x in xs), Decimal(0))
    if all(type(x) is Duration for x in xs):
        return Duration(sum(x.ms for x in xs))
    if all(type(x) is Size for x in xs):
        return Size(sum(x.b for x in xs))
    fail("E_TYPE", "sum needs numbers, durations or sizes")


def b_sort(xs):
    _list(xs)
    classes = {order_class(x) for x in xs}
    if None in classes or len(classes) > 1:
        fail("E_TYPE", "sort needs mutually comparable values")
    return sorted(xs, key=order_key)


def b_unique(xs):
    _list(xs)
    out = []
    for x in xs:
        if not any(deep_eq(x, y) for y in out):
            out.append(x)
    return out


def deep_merge(a, b):
    out = dict(a)
    for k, v in b.items():
        if k in out and is_map(out[k]) and is_map(v):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def b_merge(*ms):
    for m in ms:
        _map(m)
    out = ms[0]
    for m in ms[1:]:
        out = deep_merge(out, m)
    return dict(out)


def b_round(x, d=0):
    need(is_num(x))
    _int(d)
    if type(x) is int and d >= 0:
        return x
    q = Decimal(x).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_EVEN)
    if d <= 0:
        return int(q)
    return q


def b_int(x):
    t = type(x)
    if t is int:
        return x
    if t is Decimal:
        return int(x)
    if t is str:
        if not re.fullmatch(r"[+-]?[0-9]+", x):
            fail("E_VALUE", "bad int")
        return int(x)
    if t is Duration:
        return x.ms
    if t is Size:
        return x.b
    fail("E_TYPE", "cannot convert to int")


def b_decimal(x):
    t = type(x)
    if t is int:
        return Decimal(x)
    if t is Decimal:
        return x
    if t is str:
        if not re.fullmatch(r"[+-]?[0-9]+(\.[0-9]+)?", x):
            fail("E_VALUE", "bad decimal")
        return Decimal(x)
    fail("E_TYPE", "cannot convert to decimal")


def b_string(x):
    if type(x) in (list, dict):
        fail("E_TYPE", "cannot convert to string")
    return to_string(x)


def b_bool(x):
    if type(x) is bool:
        return x
    if type(x) is str:
        if x == "true":
            return True
        if x == "false":
            return False
        fail("E_VALUE", "bad bool")
    fail("E_TYPE", "cannot convert to bool")


def b_duration(x):
    t = type(x)
    if t is Duration:
        return x
    if t is int:
        return Duration(x)
    if t is str:
        v = parse_unit_number(x, allow_sign=True)
        if type(v) is not Duration:
            fail("E_VALUE", "bad duration")
        return v
    fail("E_TYPE", "cannot convert to duration")


def b_size(x):
    t = type(x)
    if t is Size:
        return x
    if t is int:
        return mk_size(x)
    if t is str:
        v = parse_unit_number(x, allow_sign=False)
        if type(v) is not Size:
            fail("E_VALUE", "bad size")
        return v
    fail("E_TYPE", "cannot convert to size")


def _reject_const(_):
    raise ValueError("constant")


def b_from_json(s):
    _str(s)

    def hook(pairs):
        d = {}
        for k, v in pairs:
            d[k] = v
        return d
    try:
        v = json.loads(s, parse_float=Decimal, parse_constant=_reject_const, object_pairs_hook=hook)
    except (ValueError, RecursionError):
        fail("E_VALUE", "invalid JSON")

    def chk(x):
        if type(x) is str:
            if any(0xD800 <= ord(c) <= 0xDFFF for c in x):
                fail("E_VALUE", "lone surrogate")
        elif type(x) is list:
            for y in x:
                chk(y)
        elif type(x) is dict:
            for k, y in x.items():
                chk(k)
                chk(y)
    chk(v)
    return v


def b_b64dec(s):
    _str(s)
    if not B64_RE.fullmatch(s):
        fail("E_VALUE", "invalid base64")
    try:
        return base64.b64decode(s).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        fail("E_VALUE", "invalid base64 payload")


def b_get(c, k, default):
    if type(c) is dict:
        _str(k)
        return c[k] if k in c else default
    if type(c) is list:
        _int(k)
        j = k + len(c) if k < 0 else k
        return c[j] if 0 <= j < len(c) else default
    fail("E_TYPE", "get needs a map or list")


def b_index_of(x, item):
    if type(x) is str:
        _str(item)
        return x.find(item)
    if type(x) is list:
        for i, y in enumerate(x):
            if deep_eq(item, y):
                return i
        return -1
    fail("E_TYPE", "index_of needs a string or list")


def b_pad(s, width, fill=" ", left=True):
    _str(s)
    _int(width)
    _str(fill)
    if len(fill) != 1:
        fail("E_VALUE", "fill must be one character")
    if len(s) >= width:
        return s
    return fill * (width - len(s)) + s if left else s + fill * (width - len(s))


def b_range(*a):
    for x in a:
        _int(x)
    if len(a) == 1:
        r = range(a[0])
    elif len(a) == 2:
        r = range(a[0], a[1])
    else:
        if a[2] == 0:
            fail("E_VALUE", "zero step")
        r = range(a[0], a[1], a[2])
    if len(r) > LIMIT:
        fail("E_VALUE", "range too long")
    return list(r)


def b_len(x):
    if type(x) in (str, list, dict):
        return len(x)
    fail("E_TYPE", "len needs a string, list or map")


def b_abs(x):
    if is_num(x):
        return abs(x)
    if type(x) is Duration:
        return Duration(abs(x.ms))
    fail("E_TYPE", "abs needs a number or duration")


def b_floorceil(x, mode):
    if type(x) is int:
        return x
    if type(x) is Decimal:
        return int(x.to_integral_value(rounding=mode))
    fail("E_TYPE", "needs a number")


def b_anyall(xs, is_all):
    _list(xs)
    for x in xs:
        need(type(x) is bool, "E_TYPE", "needs bools")
    return all(xs) if is_all else any(xs)


def b_split(s, sep):
    _str(s)
    _str(sep)
    if sep == "":
        fail("E_VALUE", "empty separator")
    return s.split(sep)


def b_join(xs, sep):
    _list(xs)
    _str(sep)
    for x in xs:
        _str(x)
    return sep.join(xs)


def b_replace(s, old, new):
    _str(s)
    _str(old)
    _str(new)
    if old == "":
        fail("E_VALUE", "empty pattern")
    return s.replace(old, new)


def b_pick(m, ks, keep):
    _map(m)
    _list(ks)
    for k in ks:
        _str(k)
    return {k: v for k, v in m.items() if (k in ks) == keep}


def b_flatten(xs):
    _list(xs)
    out = []
    for x in xs:
        if type(x) is list:
            out.extend(x)
        else:
            out.append(x)
    return out


def b_zip(a, b):
    _list(a)
    _list(b)
    return [[x, y] for x, y in zip(a, b)]


def b_reverse(x):
    if type(x) is list:
        return x[::-1]
    if type(x) is str:
        return x[::-1]
    fail("E_TYPE", "reverse needs a list or string")


BUILTINS = {
    "len": (1, 1, b_len),
    "upper": (1, 1, lambda s: ascii_case(_str(s), True)),
    "lower": (1, 1, lambda s: ascii_case(_str(s), False)),
    "trim": (1, 1, lambda s: _str(s).strip(" \t\n\r")),
    "trim_prefix": (2, 2, lambda s, p: _str(s)[len(p):] if _str(s).startswith(_str(p)) else s),
    "trim_suffix": (2, 2, lambda s, p: _str(s)[: len(s) - len(p)] if (_str(s).endswith(_str(p)) and p) else s),
    "split": (2, 2, b_split),
    "join": (2, 2, b_join),
    "replace": (3, 3, b_replace),
    "starts_with": (2, 2, lambda s, p: _str(s).startswith(_str(p))),
    "ends_with": (2, 2, lambda s, p: _str(s).endswith(_str(p))),
    "index_of": (2, 2, b_index_of),
    "pad_left": (2, 3, lambda s, w, f=" ": b_pad(s, w, f, True)),
    "pad_right": (2, 3, lambda s, w, f=" ": b_pad(s, w, f, False)),
    "format": (1, 1 << 30, b_format),
    "matches": (2, 2, b_matches),
    "chars": (1, 1, lambda s: list(_str(s))),
    "base64_encode": (1, 1, lambda s: base64.b64encode(_str(s).encode("utf-8")).decode("ascii")),
    "base64_decode": (1, 1, b_b64dec),
    "keys": (1, 1, lambda m: list(_map(m).keys())),
    "values": (1, 1, lambda m: list(_map(m).values())),
    "items": (1, 1, lambda m: [[k, v] for k, v in _map(m).items()]),
    "has": (2, 2, lambda m, k: _str(k) in _map(m)),
    "get": (3, 3, b_get),
    "merge": (1, 1 << 30, b_merge),
    "pick": (2, 2, lambda m, ks: b_pick(m, ks, True)),
    "omit": (2, 2, lambda m, ks: b_pick(m, ks, False)),
    "sort": (1, 1, b_sort),
    "reverse": (1, 1, b_reverse),
    "unique": (1, 1, b_unique),
    "flatten": (1, 1, b_flatten),
    "zip": (2, 2, b_zip),
    "range": (1, 3, b_range),
    "min": (1, 1 << 30, lambda *a: b_minmax(a, -1)),
    "max": (1, 1 << 30, lambda *a: b_minmax(a, 1)),
    "sum": (1, 1, b_sum),
    "any": (1, 1, lambda xs: b_anyall(xs, False)),
    "all": (1, 1, lambda xs: b_anyall(xs, True)),
    "abs": (1, 1, b_abs),
    "floor": (1, 1, lambda x: b_floorceil(x, ROUND_FLOOR)),
    "ceil": (1, 1, lambda x: b_floorceil(x, ROUND_CEILING)),
    "round": (1, 2, b_round),
    "int": (1, 1, b_int),
    "decimal": (1, 1, b_decimal),
    "string": (1, 1, b_string),
    "bool": (1, 1, b_bool),
    "duration": (1, 1, b_duration),
    "size": (1, 1, b_size),
    "type_of": (1, 1, type_name),
    "to_json": (1, 1, export),
    "from_json": (1, 1, b_from_json),
}


def call_builtin(ev, name, args):
    if name not in BUILTINS:
        fail("E_NAME", f"unknown function {name}")
    lo, hi, fn = BUILTINS[name]
    if not lo <= len(args) <= hi:
        fail("E_TYPE", f"{name} takes {lo}..{hi} arguments")
    return fn(*args)


# ------------------------------------------------------------------------------------------------- entry point
def evaluate(files: dict[str, str], entry: str) -> str:
    import sys
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 20000))
    try:
        with localcontext() as ctx:
            ctx.prec = 2000
            ctx.Emax = 999999
            ctx.Emin = -999999
            ev = Evaluator(files)
            if entry not in files:
                fail("E_IMPORT", "no entry file")
            doc = ev.load_doc(entry)
            out = ev.walk(doc.root)
            ev.run_asserts(doc)
            return out
    finally:
        sys.setrecursionlimit(old)


def run_case(files, entry) -> str:
    """Canonical case outcome: the JSON text, or 'error:CODE'."""
    try:
        return evaluate(files, entry)
    except StrataError as e:
        return "error:" + e.code
