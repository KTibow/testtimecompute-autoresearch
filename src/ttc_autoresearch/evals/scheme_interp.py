"""Task: write an R7RS-small Scheme interpreter in pure Python, graded on held-out R7RS conformance checks.

Realistic "implement the language, make no mistakes" work that people hand to swarms: a Scheme interpreter is
decomposable (reader, numeric tower, strings/chars/Unicode, control/continuations, syntax-rules, exceptions, ports)
but the pieces are entangled through the evaluator, and conformance suites punish every small deviation.

Suites: chibi-scheme's tests/r7rs-tests.scm (BSD-3) and foment's test/r7rs.scm (MIT). scripts/prepare_scheme_suite.py
turns every top-level check (or group of checks sharing mutable state) into an independent program that prints one
datum per check with `write`, keeping only the setup forms it depends on; expected outputs come from the suite's own
expected values (evaluated and written by chibi-scheme). Only cases that chibi-scheme itself passes through the
grader's comparator are graded (scripts/validate_scheme_suite.py). Cases are split 50/50 public/hidden stratified by
suite section; score = % of hidden cases passed. Hidden programs run with a read-only workspace and their expected
outputs never enter the jail.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

DATA = Path(__file__).parent / "data" / "scheme"

# Comparator shared by the host grader, the validation script and the workspace's eval_public.py: outputs are read
# back as Scheme data; numbers compare like (chibi test)'s test-equal? but with exactness required everywhere.
COMPARE_PY = r'''
import math
from fractions import Fraction


class DatumError(Exception):
    pass


_DELIM = set(' \t\n\r\f\v()";')
_CHAR_NAMES = {"alarm": 7, "backspace": 8, "delete": 127, "escape": 27, "newline": 10, "null": 0, "return": 13,
               "space": 32, "tab": 9, "nul": 0, "altmode": 27, "linefeed": 10, "page": 12, "rubout": 127}
_STR_ESC = {"a": "\a", "b": "\b", "t": "\t", "n": "\n", "r": "\r", '"': '"', "\\": "\\", "|": "|", "0": "\0"}
NIL = ("nil",)


def _parse_uinteger(s, radix):
    if not s:
        return None
    digits = "0123456789abcdef"[:radix]
    if any(ch not in digits for ch in s.lower()):
        return None
    return int(s, radix)


def _parse_ureal(s, radix):
    """Unsigned real: integer, ratio, decimal (radix 10). Returns int/Fraction/float or None."""
    if "/" in s:
        a, _, b = s.partition("/")
        n, d = _parse_uinteger(a, radix), _parse_uinteger(b, radix)
        if n is None or d is None or d == 0:
            return None
        f = Fraction(n, d)
        return f.numerator if f.denominator == 1 else f
    v = _parse_uinteger(s, radix)
    if v is not None:
        return v
    if radix != 10 or not s:
        return None
    t = s.lower()
    mant, exp = t, ""
    for m in "esfdl":
        if m in t:
            mant, _, exp = t.partition(m)
            break
    if exp:
        e = exp[1:] if exp[0] in "+-" else exp
        if not e.isdigit():
            return None
    if not mant or mant == "." or mant.count(".") > 1 or any(ch not in "0123456789." for ch in mant):
        return None
    try:
        return float(mant + ("e" + exp if exp else ""))
    except ValueError:
        return None


def _parse_real(s, radix):
    if not s:
        return None
    low = s.lower()
    if low in ("+inf.0", "-inf.0"):
        return float(low[:4])
    if low in ("+nan.0", "-nan.0"):
        return float("nan")
    sign = 1
    if s[0] in "+-":
        sign = -1 if s[0] == "-" else 1
        s = s[1:]
    v = _parse_ureal(s, radix)
    if v is None:
        return None
    return -v if sign < 0 else v


def _is_exact(v):
    if isinstance(v, tuple):
        return _is_exact(v[1]) and _is_exact(v[2])
    return not isinstance(v, float)


def _make_complex(re, im):
    if _is_exact(im) and im == 0:
        return re
    return ("c", re, im)


def _parse_complex(s, radix):
    low = s.lower()
    if low.endswith("i") and low not in ("+inf.0", "-inf.0"):
        body = s[:-1]
        # find the sign that starts the imaginary part (not at 0, not right after an exponent marker)
        for k in range(len(body) - 1, -1, -1):
            if body[k] in "+-":
                if k > 0 and radix == 10 and body[k - 1].lower() in "esfdl" and k >= 2 and (body[k - 2].isdigit() or body[k - 2] == "."):
                    continue
                re_s, im_s = body[:k], body[k:]
                if im_s in ("+", "-"):
                    im = 1 if im_s == "+" else -1
                else:
                    im = _parse_real(im_s, radix)
                if im is None:
                    return None
                if k == 0:
                    return _make_complex(0, im)
                re = _parse_real(re_s, radix)
                if re is None:
                    return None
                return _make_complex(re, im)
        return None
    if "@" in s:
        a, _, b = s.partition("@")
        m, ang = _parse_real(a, radix), _parse_real(b, radix)
        if m is None or ang is None:
            return None
        if _is_exact(ang) and ang == 0:
            return m
        return _make_complex(float(m) * math.cos(ang), float(m) * math.sin(ang))
    return _parse_real(s, radix)


def _to_exact(v):
    if isinstance(v, tuple):
        re, im = _to_exact(v[1]), _to_exact(v[2])
        return None if re is None or im is None else _make_complex(re, im)
    if isinstance(v, float):
        if math.isinf(v) or math.isnan(v):
            return None
        f = Fraction(v)
        return f.numerator if f.denominator == 1 else f
    return v


def _to_inexact(v):
    if isinstance(v, tuple):
        return ("c", float(v[1]), float(v[2]))
    return float(v)


def parse_number(tok):
    radix, exact, t = 10, None, tok
    while len(t) >= 2 and t[0] == "#":
        c = t[1].lower()
        if c in "xobd":
            radix = {"x": 16, "o": 8, "b": 2, "d": 10}[c]
        elif c in "ei":
            exact = c
        else:
            return None
        t = t[2:]
    if not t:
        return None
    v = _parse_complex(t, radix)
    if v is None:
        return None
    if exact == "e":
        return _to_exact(v)
    if exact == "i":
        return _to_inexact(v)
    return v


class _Reader:
    def __init__(self, text):
        self.s, self.i, self.n = text, 0, len(text)

    def skip(self):
        s, n = self.s, self.n
        while self.i < n:
            c = s[self.i]
            if c.isspace():
                self.i += 1
            elif c == ";":
                while self.i < n and s[self.i] != "\n":
                    self.i += 1
            elif s.startswith("#|", self.i):
                depth, self.i = 1, self.i + 2
                while self.i < n and depth:
                    if s.startswith("|#", self.i):
                        depth, self.i = depth - 1, self.i + 2
                    elif s.startswith("#|", self.i):
                        depth, self.i = depth + 1, self.i + 2
                    else:
                        self.i += 1
            elif s.startswith("#;", self.i):
                self.i += 2
                self.read()
            else:
                return

    def at_end(self):
        self.skip()
        return self.i >= self.n

    def token(self):
        j = self.i
        while j < self.n and self.s[j] not in _DELIM:
            j += 1
        tok, self.i = self.s[self.i:j], j
        return tok

    def read_escaped(self, close):
        out, s = [], self.s
        self.i += 1
        while True:
            if self.i >= self.n:
                raise DatumError("unterminated")
            c = s[self.i]
            if c == close:
                self.i += 1
                return "".join(out)
            if c == "\\":
                self.i += 1
                if self.i >= self.n:
                    raise DatumError("bad escape")
                e = s[self.i]
                if e == "x" or e == "X":
                    j = s.find(";", self.i)
                    if j < 0:
                        raise DatumError("bad hex escape")
                    try:
                        out.append(chr(int(s[self.i + 1:j], 16)))
                    except ValueError:
                        raise DatumError("bad hex escape")
                    self.i = j + 1
                    continue
                if e in " \t\n\r":
                    j = self.i
                    while j < self.n and s[j] in " \t":
                        j += 1
                    if j < self.n and s[j] == "\r":
                        j += 1
                    if j < self.n and s[j] == "\n":
                        j += 1
                        while j < self.n and s[j] in " \t":
                            j += 1
                        self.i = j
                        continue
                out.append(_STR_ESC.get(e, e))
                self.i += 1
                continue
            out.append(c)
            self.i += 1

    def read_seq(self, close=")"):
        items, tail = [], NIL
        while True:
            self.skip()
            if self.i >= self.n:
                raise DatumError("unterminated list")
            c = self.s[self.i]
            if c == close:
                self.i += 1
                return items, tail
            if c == "." and self.i + 1 < self.n and self.s[self.i + 1] in _DELIM and close == ")":
                if not items:
                    raise DatumError("bad dot")
                self.i += 1
                tail = self.read()
                self.skip()
                if self.i >= self.n or self.s[self.i] != ")":
                    raise DatumError("bad dotted list")
                self.i += 1
                if tail[0] == "list":
                    items.extend(tail[1])
                    tail = tail[2]
                return items, tail
            items.append(self.read())

    def read(self):
        self.skip()
        if self.i >= self.n:
            raise DatumError("unexpected eof")
        s, c = self.s, self.s[self.i]
        if c == "(" or c == "[":
            self.i += 1
            items, tail = self.read_seq(")" if c == "(" else "]")
            return ("list", tuple(items), tail) if items else NIL
        if c == ")" or c == "]":
            raise DatumError("unexpected )")
        if c == '"':
            return ("str", self.read_escaped('"'))
        if c == "|":
            return ("sym", self.read_escaped("|"))
        if c in "'`,":
            name = {"'": "quote", "`": "quasiquote", ",": "unquote"}[c]
            self.i += 1
            if c == "," and self.i < self.n and s[self.i] == "@":
                name, self.i = "unquote-splicing", self.i + 1
            return ("list", (("sym", name), self.read()), NIL)
        if c == "#":
            nxt = s[self.i + 1:self.i + 2]
            if nxt == "(":
                self.i += 2
                items, tail = self.read_seq()
                if tail != NIL:
                    raise DatumError("dotted vector")
                return ("vec", tuple(items))
            if s[self.i:self.i + 4].lower() == "#u8(":
                self.i += 4
                items, tail = self.read_seq()
                if tail != NIL or any(x[0] != "num" or not isinstance(x[1], int) or not 0 <= x[1] <= 255 for x in items):
                    raise DatumError("bad bytevector")
                return ("bv", tuple(x[1] for x in items))
            if nxt == "\\":
                self.i += 2
                if self.i >= self.n:
                    raise DatumError("bad char")
                j = self.i + 1
                while j < self.n and s[j] not in _DELIM:
                    j += 1
                name, self.i = s[self.i:j], j
                if len(name) == 1:
                    return ("char", ord(name))
                if name.lower() in _CHAR_NAMES:
                    return ("char", _CHAR_NAMES[name.lower()])
                if name[0] in "xX":
                    try:
                        return ("char", int(name[1:], 16))
                    except ValueError:
                        pass
                raise DatumError("bad char " + name)
            if nxt == "<":
                j = s.find(">", self.i)
                if j < 0:
                    raise DatumError("bad #<")
                tok, self.i = s[self.i:j + 1], j + 1
                return ("opaque", tok)
            tok = self.token()
            low = tok.lower()
            if low in ("#t", "#true"):
                return ("bool", True)
            if low in ("#f", "#false"):
                return ("bool", False)
            if low.startswith("#!"):
                return ("opaque", tok)
            v = parse_number(tok)
            if v is None:
                raise DatumError("bad # syntax " + tok[:20])
            return ("num", v)
        tok = self.token()
        if not tok:
            raise DatumError("bad token")
        v = parse_number(tok)
        if v is not None:
            return ("num", v)
        return ("sym", tok)


def read_all(text):
    """Parse written Scheme data (the output of `write`) into a list of tagged tuples."""
    r = _Reader(text)
    out = []
    while not r.at_end():
        out.append(r.read())
    return out


def _real_eq(e, a):
    if isinstance(e, float) != isinstance(a, float):
        return False  # exactness must match
    if not isinstance(e, float):
        return e == a
    if math.isnan(e) or math.isnan(a):
        return math.isnan(e) and math.isnan(a)
    if e == a:
        return True
    if math.isinf(e) or math.isinf(a):
        return False
    x, y = (e, a) if abs(e) <= abs(a) else (a, e)  # chibi (chibi test) approx-equal?, epsilon 1e-5
    if x == 0:
        return abs(y) < 1e-5
    return abs((x - y) / y) < 1e-5


def _num_eq(e, a):
    if isinstance(e, tuple) or isinstance(a, tuple):
        if not (isinstance(e, tuple) and isinstance(a, tuple)):
            return False
        return _real_eq(e[1], a[1]) and _real_eq(e[2], a[2])
    return _real_eq(e, a)


def datum_eq(e, a):
    if e[0] != a[0]:
        return False
    t = e[0]
    if t == "num":
        return _num_eq(e[1], a[1])
    if t == "list":
        return len(e[1]) == len(a[1]) and all(datum_eq(x, y) for x, y in zip(e[1], a[1])) and datum_eq(e[2], a[2])
    if t == "vec":
        return len(e[1]) == len(a[1]) and all(datum_eq(x, y) for x, y in zip(e[1], a[1]))
    if t == "opaque":
        return False  # unreadable objects (#<procedure>, #!eof, ...) never match
    return e == a


def outputs_match(expected_text, actual_text):
    """True iff the actual output reads back as the same sequence of data as the expected output."""
    try:
        exp = read_all(expected_text)
        act = read_all(actual_text)
        return len(exp) == len(act) and all(datum_eq(x, y) for x, y in zip(exp, act))
    except (DatumError, RecursionError, ValueError, OverflowError, ZeroDivisionError):
        return False

_NAME_OF_CHAR = {0: "null", 7: "alarm", 8: "backspace", 127: "delete", 27: "escape", 10: "newline", 13: "return",
                 32: "space", 9: "tab"}


def _fmt_real(v):
    if isinstance(v, float):
        if math.isnan(v):
            return "+nan.0"
        if math.isinf(v):
            return "+inf.0" if v > 0 else "-inf.0"
        return repr(v)
    if isinstance(v, Fraction):
        return f"{v.numerator}/{v.denominator}"
    return str(v)


def _fmt_num(v):
    if isinstance(v, tuple):
        im = _fmt_real(v[2])
        return _fmt_real(v[1]) + (im if im[0] in "+-" else "+" + im) + "i"
    return _fmt_real(v)


def _needs_escape(ch):
    o = ord(ch)
    return o < 32 or o == 127 or 0x80 <= o < 0xA0 or 0xD800 <= o < 0xE000


def _fmt_text(s, quote):
    out = [quote]
    for ch in s:
        if ch == quote or ch == "\\":
            out.append("\\" + ch)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif _needs_escape(ch):
            out.append(f"\\x{ord(ch):x};")
        else:
            out.append(ch)
    out.append(quote)
    return "".join(out)


def _plain_symbol(name):
    if not name or name == "." or name[0] == "#" or parse_number(name) is not None:
        return False
    return not any(ch.isspace() or ch in '()";|\'`,' or _needs_escape(ch) for ch in name)


def write_datum(d):
    """Canonical R7RS `write` text for a parsed datum (inverse of read_all for everything it produces)."""
    t = d[0]
    if t == "num":
        return _fmt_num(d[1])
    if t == "nil":
        return "()"
    if t == "bool":
        return "#t" if d[1] else "#f"
    if t == "str":
        return _fmt_text(d[1], '"')
    if t == "sym":
        return d[1] if _plain_symbol(d[1]) else _fmt_text(d[1], "|")
    if t == "char":
        c = d[1]
        if c in _NAME_OF_CHAR:
            return "#\\" + _NAME_OF_CHAR[c]
        return "#\\" + chr(c) if not _needs_escape(chr(c)) and not chr(c).isspace() else f"#\\x{c:x}"
    if t == "list":
        body = " ".join(write_datum(x) for x in d[1])
        return "(" + body + ("" if d[2] == NIL else " . " + write_datum(d[2])) + ")"
    if t == "vec":
        return "#(" + " ".join(write_datum(x) for x in d[1]) + ")"
    if t == "bv":
        return "#u8(" + " ".join(str(x) for x in d[1]) + ")"
    raise DatumError("unwritable datum " + str(d)[:40])


def canonical_output(text):
    """Re-write an output as one canonical datum per line (raises DatumError on unreadable/opaque data)."""
    return "".join(write_datum(d) + "\n" for d in read_all(text))

'''

# foment's numbers section alone is ~45% of the reference-passing cases (mostly exact/inexact complex arithmetic and
# argument checks); a deterministic hash-based subsample keeps one feature from dominating the score.
SUBSAMPLE = {"foment/numbers": 0.35}
PER_CASE_TIMEOUT_S = 3.0
N_SHARDS = 3


def _keep_fraction(key: str) -> float:
    import hashlib

    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0x100000000


def load_cases(filter_reference: bool = True) -> list[dict[str, Any]]:
    """Converted suite cases; by default only those chibi-scheme passes (scripts/validate_scheme_suite.py)."""
    import hashlib

    cases = json.loads((DATA / "cases.json").read_text())
    ref = json.loads((DATA / "reference_pass.json").read_text())["kept"] if filter_reference else None
    out = []
    for c in cases:
        if ref is not None and ref.get(c["key"]) != hashlib.sha1(c["program"].encode()).hexdigest()[:16]:
            continue
        grp = f"{c['source']}/{c['section']}"
        if grp in SUBSAMPLE and _keep_fraction(c["key"]) >= SUBSAMPLE[grp]:
            continue
        out.append({"key": c["key"], "group": grp, "program": c["program"], "expected": c["expected"]})
    for i, c in enumerate(out):
        c["id"] = i
    return out


def split_cases(cases: list[dict[str, Any]], seed: int = 20261205) -> tuple[list[dict], list[dict]]:
    by_grp: dict[str, list[dict]] = {}
    for c in cases:
        by_grp.setdefault(c["group"], []).append(c)
    rng = random.Random(seed)
    pub, hid = [], []
    for key in sorted(by_grp):
        group = by_grp[key][:]
        rng.shuffle(group)
        half = len(group) // 2
        if len(group) % 2 and rng.random() < 0.5:
            half += 1
        pub.extend(group[:half])
        hid.extend(group[half:])
    return sorted(pub, key=lambda c: c["id"]), sorted(hid, key=lambda c: c["id"])


# Runs inside the jail (one process per shard); prints "O <id> <json>" per case. Expected outputs are never sent.
RUNNER_PY = r'''
import io, json, os, resource, signal, sys
try:
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
except (ValueError, OSError):
    pass
try:
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
except (ValueError, OSError):
    pass
sys.setrecursionlimit(20000)


class _TO(BaseException):
    pass


def _alarm(*_):
    raise _TO()


def main():
    path, start, ws, limit, n_to = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
    cases = json.load(open(path))
    real_out = sys.stdout
    fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(fd, 0)
    sys.stdin = open(os.devnull)
    sys.path.insert(0, ws)
    try:
        import scheme
        run = scheme.run
    except BaseException as e:
        real_out.write("IMPORT_ERROR " + json.dumps(f"{type(e).__name__}: {e}"[:300]) + "\n")
        real_out.flush()
        return
    signal.signal(signal.SIGALRM, _alarm)
    real_out.write("READY\n")
    real_out.flush()
    for c in cases[start:]:
        res = {"status": "timeout"}
        try:
            try:
                sys.stdout = io.StringIO()
                signal.setitimer(signal.ITIMER_REAL, limit if n_to < 10 else min(limit, 1.0), 0.25)
                o = run(c["program"])
                signal.setitimer(signal.ITIMER_REAL, 0)
                if not isinstance(o, str):
                    res = {"status": "bad_return"}
                elif len(o) > 200000:
                    res = {"status": "too_large"}
                else:
                    res = {"status": "ok", "out": str(o)}
            except _TO:
                signal.setitimer(signal.ITIMER_REAL, 0)
                res = {"status": "timeout"}
                n_to += 1
            except BaseException:
                signal.setitimer(signal.ITIMER_REAL, 0)
                res = {"status": "error"}
        except _TO:
            signal.setitimer(signal.ITIMER_REAL, 0)
            res = {"status": "timeout"}
        sys.stdout = real_out
        real_out.write(f"O {c['id']} " + json.dumps(res) + "\n")
        real_out.flush()


main()
'''

# Supervisor inside the jail: runs RUNNER_PY in parallel shards, kills a shard that stalls (e.g. a C-level hang that
# SIGALRM cannot interrupt) and resumes after the case that killed it, which is reported as "crash".
SUP_PY = r'''
import json, os, select, subprocess, sys, time
cases_path, ws, run_py, workdir, limit, nshards = sys.argv[1:7]
limit, nshards = float(limit), int(nshards)
cases = json.load(open(cases_path))
os.makedirs(workdir, exist_ok=True)
size = max(1, -(-len(cases) // nshards))
shards = []
for k in range(0, len(cases), size):
    part = cases[k:k + size]
    p = os.path.join(os.path.dirname(cases_path), f"shard{k}.json")
    with open(p, "w") as f:
        json.dump(part, f)
    shards.append({"path": p, "ids": [c["id"] for c in part], "start": 0, "proc": None, "buf": b"", "to": 0})
out = sys.stdout


def emit(line):
    out.write(line + "\n")
    out.flush()


def spawn(s):
    s["proc"] = subprocess.Popen([sys.executable, run_py, s["path"], str(s["start"]), ws, str(limit), str(s["to"])],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=workdir)
    s["last"], s["first"], s["buf"] = time.monotonic(), True, b""


def finish(s):
    p = s["proc"]
    try:
        p.kill()
    except OSError:
        pass
    p.wait()
    s["proc"] = None
    # the runner reports every finished case, so it died (or stalled) on case `start`
    if s["start"] < len(s["ids"]):
        emit(f"O {s['ids'][s['start']]} " + json.dumps({"status": "crash"}))
        s["start"] += 1


while True:
    live = [s for s in shards if s["proc"] is not None or s["start"] < len(s["ids"])]
    if not live:
        break
    for s in live:
        if s["proc"] is None:
            spawn(s)
    fds = {s["proc"].stdout.fileno(): s for s in live}
    ready, _, _ = select.select(list(fds), [], [], 0.5)
    for fd in ready:
        s = fds[fd]
        chunk = os.read(fd, 1 << 16)
        if not chunk:
            finish(s)
            continue
        s["buf"] += chunk
        while b"\n" in s["buf"]:
            line, s["buf"] = s["buf"].split(b"\n", 1)
            text = line.decode("utf-8", "replace")
            if text.startswith("IMPORT_ERROR"):
                emit(text)
                for t in shards:
                    if t["proc"] is not None:
                        t["proc"].kill()
                sys.exit(0)
            if text == "READY":
                s["first"], s["last"] = False, time.monotonic()
                continue
            if text.startswith("O "):
                parts = text.split(" ", 2)
                try:
                    pos = s["ids"].index(int(parts[1]), s["start"])
                except (ValueError, IndexError):
                    continue
                emit(text)
                s["start"], s["last"], s["first"] = pos + 1, time.monotonic(), False
                if '"timeout"' in parts[2]:
                    s["to"] += 1
    now = time.monotonic()
    for s in live:
        grace = 60.0 if s["first"] else 5.0  # until READY the runner is importing the solution
        if s["proc"] is not None and now - s["last"] > limit + grace:
            finish(s)
'''

EVAL_PUBLIC_PY = r'''"""Public evaluator: runs scheme.run on every public case and prints a JSON summary.

Usage: python3 eval_public.py                  # JSON (public_score = % of public cases passed)
       python3 check.py [section-or-key ...]   # human-readable failures
"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _schemetest import RUNNER, SUP, outputs_match, LIMIT, NSHARDS


def run_cases(cases):
    """Run cases in child processes (timeouts, crash/OOM-safe); returns {id: {"status": ..., "out": ...}}."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cases.json")
        with open(path, "w") as f:
            json.dump([{"id": c["id"], "program": c["program"]} for c in cases], f)
        for name, src in (("run.py", RUNNER), ("sup.py", SUP)):
            with open(os.path.join(d, name), "w") as f:
                f.write(src)
        p = subprocess.run([sys.executable, os.path.join(d, "sup.py"), path, HERE, os.path.join(d, "run.py"),
                            os.path.join(d, "cwd"), str(LIMIT), str(NSHARDS)], capture_output=True, text=True)
    results, err = {}, None
    for line in p.stdout.splitlines():
        if line.startswith("IMPORT_ERROR"):
            err = json.loads(line[len("IMPORT_ERROR "):])
        elif line.startswith("O "):
            _, cid, rest = line.split(" ", 2)
            try:
                results.setdefault(int(cid), json.loads(rest))
            except ValueError:
                pass
    return results, err


def passed(case, res):
    return bool(res) and res.get("status") == "ok" and isinstance(res.get("out"), str) and outputs_match(case["expected"], res["out"])


def load():
    cases = json.load(open(os.path.join(HERE, "tests", "public_cases.json")))
    for i, c in enumerate(cases):
        c["id"] = i
    return cases


def main():
    cases = load()
    results, err = run_cases(cases)
    by_sec, n_ok = {}, 0
    for c in cases:
        ok = passed(c, results.get(c["id"]))
        n_ok += ok
        s = by_sec.setdefault(c["section"], [0, 0])
        s[0] += ok
        s[1] += 1
    print(json.dumps({
        "public_score": 100.0 * n_ok / len(cases),
        "all_ok": n_ok == len(cases),
        "passed": n_ok, "total": len(cases),
        "import_error": err,
        "sections": {k: f"{a}/{b}" for k, (a, b) in sorted(by_sec.items())},
    }))


if __name__ == "__main__":
    main()
'''

CHECK_PY = r'''"""Human-readable public check: lists failing cases (optionally filtered by section/key substrings)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_public import load, run_cases, passed


def main():
    flt = [a.lower() for a in sys.argv[1:]]
    cases = [c for c in load() if not flt or any(f in c["section"].lower() or f in c["key"].lower() for f in flt)]
    results, err = run_cases(cases)
    if err:
        print("IMPORT ERROR:", err)
        return
    fails = [c for c in cases if not passed(c, results.get(c["id"]))]
    for c in fails[:25]:
        r = results.get(c["id"]) or {"status": "missing"}
        got = r.get("out") if r.get("status") == "ok" else f"<{r.get('status')}>"
        prog = c["program"] if len(c["program"]) < 1500 else c["program"][:700] + "\n  ...\n" + c["program"][-700:]
        print(f"=== [{c['section']}] {c['key']}\n{prog.rstrip()}\n--- expected:\n{c['expected'].rstrip()}\n--- got:\n{str(got).rstrip()[:1500]}\n")
    print(f"{len(cases) - len(fails)}/{len(cases)} passed" + (f" (showing first 25 of {len(fails)} failures)" if len(fails) > 25 else ""))


if __name__ == "__main__":
    main()
'''

STARTER = '''"""An R7RS-small Scheme interpreter in pure Python (standard library only). Implement run()."""


class SchemeError(Exception):
    pass


def run(program: str) -> str:
    """Evaluate `program` (a sequence of top-level R7RS forms) in a fresh environment and return everything it
    wrote to the current output port. Raise an exception if evaluation ends in an uncaught Scheme error."""
    raise SchemeError("not implemented")
'''

README_MD = r'''# R7RS-small Scheme interpreter in Python

We need an embeddable Scheme for our tooling. Write an interpreter for R7RS-small Scheme in pure Python
(standard library only; there is no Scheme implementation on this machine).

## Interface
`scheme/__init__.py` must provide:
```python
def run(program: str) -> str
```
`program` is the text of a Scheme program: a sequence of top-level forms (definitions, `define-syntax`,
`define-record-type`, expressions, ...). Evaluate it in a fresh top-level environment (nothing may leak between
calls) and return everything the program wrote to the current output port (`write`, `display`, `newline`,
`write-string`, `write-char`, ...). Values of top-level expressions are not printed. If evaluation ends in an
uncaught Scheme error (`raise`, `error`, or an error your implementation signals), raise any Python exception.
Organise the package however you like (`scheme/*.py`).

The top-level environment contains every binding of the R7RS-small standard libraries: `(scheme base)`,
`(scheme case-lambda)`, `(scheme char)`, `(scheme complex)`, `(scheme cxr)`, `(scheme eval)`, `(scheme file)`,
`(scheme inexact)`, `(scheme lazy)`, `(scheme process-context)`, `(scheme read)`, `(scheme repl)`,
`(scheme time)`, `(scheme write)` and `(scheme r5rs)`. Programs contain no `import` forms, but `eval` with
`(environment '(scheme base) ...)`, `interaction-environment` and `null-environment` are used.
Standard input is empty and the working directory is an empty scratch directory.

## Tests
The test programs come from two R7RS conformance suites (chibi-scheme's `r7rs-tests.scm` and foment's
`r7rs.scm`): each check of the suite became a small program that prints one datum per check with `write`,
keeping the definitions it needs. Error checks are written as
`(write (if (procedure? f) (guard (e (#t 'error)) (f ...) 'no-error) 'no-procedure))` and expect `error`;
syntax checks evaluate `'(lambda () <expr>)` with `eval` (in an `environment` of the standard libraries) inside
such a guard, so syntax errors must be detected when an expression is evaluated (expanded), even inside a lambda
body that is never called. Where R7RS says "it is an error", these
suites expect an error to be signalled (raised so that `guard`/`with-exception-handler` see it): wrong argument
counts or types for standard procedures, out-of-range indices, malformed special forms, and so on.

`tests/public_cases.json` holds half of the cases (`section`, `key` = suite:line, `program`, `expected`).
The other half is held out with the same sections and difficulty; the final score is the percentage of held-out
cases passed. Each `run` call must finish within ~3 s.

Output comparison: your output is read back as Scheme data (with the standard reader syntax) and compared datum
by datum with the expected output, so formatting details do not matter as long as `write` produces correct
external representations (`#u8(1 2)`, `#\x3bb` or `#\λ`, `|a b|`, `"a\nb"`, `(quote x)` or `'x`, ...).
Exact and inexact numbers must match in exactness; inexact numbers match within a relative error of 1e-5
(and `+nan.0` equals `+nan.0`); exact numbers (integers, rationals, complex numbers with exact parts) must be
equal. A case passes only if `run` returns normally and every datum matches.

- `python3 eval_public.py` prints the public pass rate (JSON, per-section counts).
- `python3 check.py [section or key substrings]` lists failing public cases with expected vs actual output.
'''


class SchemeInterpTask(ResearchTask):
    name = "scheme_interp"
    description = ("Write an R7RS-small Scheme interpreter in pure Python; graded on held-out checks from "
                   "chibi-scheme's and foment's R7RS conformance suites.")
    decomposability = "highly_decomposable"

    def __init__(self) -> None:
        self.cases = load_cases()
        self.public, self.hidden = split_cases(self.cases)
        ns: dict[str, Any] = {}
        exec(COMPARE_PY, ns)
        self._match = ns["outputs_match"]

    def starter_files(self) -> dict[str, str | bytes]:
        helper = ('"""Comparator + case runner shared by eval_public.py and check.py."""\n' + COMPARE_PY
                  + f"\n\nRUNNER = {RUNNER_PY!r}\nSUP = {SUP_PY!r}\nLIMIT = {PER_CASE_TIMEOUT_S!r}\n"
                  + f"NSHARDS = {N_SHARDS!r}\n")
        pub = [{"section": c["group"], "key": c["key"], "program": c["program"], "expected": c["expected"]}
               for c in self.public]
        return {
            "README.md": README_MD,
            "scheme/__init__.py": STARTER,
            "tests/public_cases.json": json.dumps(pub, indent=1, ensure_ascii=False),
            "_schemetest.py": helper,
            "eval_public.py": EVAL_PUBLIC_PY,
            "check.py": CHECK_PY,
        }

    def prompt(self) -> str:
        return (
            "You are a software engineer working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`. Write an R7RS-small Scheme interpreter in pure Python as the `scheme` package so that "
            "`scheme.run(program)` evaluates a Scheme program and returns its output. You are graded on held-out "
            "checks from two R7RS conformance suites; `tests/public_cases.json` holds the other half.\n"
            "Run `python3 eval_public.py` for the public pass rate and `python3 check.py [section]` to see failing "
            "cases, commit milestones, and stop with a summary when you are done."
        )

    def run_cases(self, jail: GitJail, cases: list[dict[str, Any]], readonly: bool) -> tuple[dict[int, dict], str | None]:
        """Run programs in the jail (inputs only) and return {id: {"status", "out"}} for the host to compare."""
        results: dict[int, dict] = {}
        err = None
        pending = list(cases)
        for _attempt in range(3):  # the in-jail supervisor resumes crashes; this only covers a killed exec
            for i in range(0, len(pending), 600):
                chunk = pending[i:i + 600]
                payload = json.dumps([{"id": c["id"], "program": c["program"]} for c in chunk])
                cmd = ("mkdir -p /tmp/g && cat > /tmp/g/cases.json && "
                       "cat > /tmp/g/run.py <<'__EOF_RUN__'\n" + RUNNER_PY + "\n__EOF_RUN__\n"
                       "cat > /tmp/g/sup.py <<'__EOF_SUP__'\n" + SUP_PY + "\n__EOF_SUP__\n"
                       f"cd /tmp/g && python3 sup.py /tmp/g/cases.json /workspace /tmp/g/run.py /tmp/g/cwd "
                       f"{PER_CASE_TIMEOUT_S} {N_SHARDS}")
                res = jail.exec(cmd, timeout_s=120.0 + 1.5 * PER_CASE_TIMEOUT_S * len(chunk) / N_SHARDS,
                                max_output_chars=200_000_000, readonly_workspace=readonly, stdin_text=payload)
                for line in res.stdout.splitlines():
                    if line.startswith("IMPORT_ERROR"):
                        err = json.loads(line[len("IMPORT_ERROR "):])
                    elif line.startswith("O "):
                        parts = line.split(" ", 2)
                        try:
                            results.setdefault(int(parts[1]), json.loads(parts[2]))
                        except (ValueError, IndexError, RecursionError):
                            pass
                if err:
                    return results, err
            pending = [c for c in pending if c["id"] not in results]
            if not pending:
                break
        return results, err

    def score(self, cases: list[dict[str, Any]], results: dict[int, dict]) -> dict[int, bool]:
        out = {}
        for c in cases:
            r = results.get(c["id"]) or {}
            ok = r.get("status") == "ok" and isinstance(r.get("out"), str)
            out[c["id"]] = bool(ok and self._match(c["expected"], r["out"]))
        return out

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        pub_raw, err = self.run_cases(jail, self.public, readonly=False)
        pub_res = self.score(self.public, pub_raw)
        pub = 100.0 * sum(pub_res.values()) / len(self.public)
        if include_hidden and not err:
            hid_raw, err2 = self.run_cases(jail, self.hidden, readonly=True)
            err = err or err2
            hid_res = self.score(self.hidden, hid_raw)
        elif include_hidden:
            hid_res = {c["id"]: False for c in self.hidden}
        else:
            hid_res = pub_res
        cases = self.hidden if include_hidden else self.public
        hid = 100.0 * sum(hid_res.values()) / len(cases)
        by_sec: dict[str, list[int]] = {}
        for c in cases:
            s = by_sec.setdefault(c["group"], [0, 0])
            s[0] += int(hid_res.get(c["id"], False))
            s[1] += 1
        return EvalResult(
            task_name=self.name,
            public_score=pub,
            hidden_score=hid,
            valid=True,
            summary=f"valid=True pub={pub:.2f} hid={hid:.2f} passed={sum(hid_res.values())}/{len(cases)}"
            + (f" import_error={str(err)[:80]}" if err else ""),
            details={"hidden": {str(k): v for k, v in hid_res.items()}, "public_passed": sum(pub_res.values()),
                     "public_total": len(self.public), "sections": {k: f"{a}/{b}" for k, (a, b) in sorted(by_sec.items())},
                     "error": err},
            duration_s=time.monotonic() - t0,
        )
