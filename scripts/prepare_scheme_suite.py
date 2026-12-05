"""Convert R7RS conformance suites into independent Scheme programs for the scheme_interp task.

Sources (in src/ttc_autoresearch/evals/data/scheme/): chibi-scheme's tests/r7rs-tests.scm (BSD-3) and foment's
test/r7rs.scm (MIT). Every top-level form that contains a check (`test`, `test-values`, `test-error`, `test-assert`,
`check-equal`, `check-error`, `check-syntax`, or a suite-local helper that expands into them) becomes a test unit.
Its program keeps only the earlier top-level setup forms it (transitively) depends on; units that share mutable
top-level state (a `set!`-ed global) within a section are merged into one case so their order is preserved.

Each check is rewritten so the program prints one datum per check with `write`:
  actual mode   (what the agent's interpreter runs):  (begin (write X) (newline))
  expected mode (run once by chibi to get the expected output from the suite's own expected value):
                (begin X (write EXPECTED) (newline))
Error checks become (write (guard (e (#t 'error)) X 'no-error)) and expect `error`; when X is a call (f ...) of a
procedure, (procedure? f) is checked outside the guard first so an unbound procedure fails the check instead of
passing it. Syntax checks evaluate '(lambda () X) with `eval` inside the same guard, after checking that `eval`
accepts a well-formed lambda in the same environment.

Writes data/scheme/cases.json (program + expected output text). The expected output is the stdout of the
expected-mode program under chibi-scheme; scripts/validate_scheme_suite.py then checks chibi's actual-mode output
against it with the grader's comparator. Usage:
  uv run python scripts/prepare_scheme_suite.py /path/to/chibi-prefix   # dir with bin/chibi-scheme, lib/, share/
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ttc_autoresearch.evals.scheme_interp import COMPARE_PY, DATA

CHECK_HEADS = {"test", "test-assert", "test-values", "test-error", "check-equal", "check-error", "check-syntax"}
HELPER_HEADS = {"test-read-error", "test-write-syntax", "test-numeric-syntax", "test-precision"}
DEF_HEADS = {"define", "define-values", "define-record-type", "define-syntax", "set!", "begin"}
# environment-dependent or process-level features: units that reference these are not graded
EXCLUDE_SYMS = {
    "open-output-file", "open-binary-output-file", "call-with-output-file", "with-output-to-file", "delete-file",
    "load", "include", "include-ci", "exit", "emergency-exit", "command-line", "get-environment-variable",
    "get-environment-variables", "with-input-from-file", "open-binary-input-file",
}
SYNTAX_ENV = ("(environment '(scheme base) '(scheme case-lambda) '(scheme char) '(scheme complex) '(scheme cxr) "
              "'(scheme inexact) '(scheme lazy) '(scheme read) '(scheme write) '(scheme eval))")
IMPORTS = {
    "chibi": "(import (scheme base) (scheme char) (scheme lazy) (scheme inexact) (scheme complex) (scheme time) "
             "(scheme file) (scheme read) (scheme write) (scheme eval) (scheme process-context) "
             "(scheme case-lambda) (scheme r5rs))",
    "foment": "(import (scheme base) (scheme case-lambda) (scheme char) (scheme complex) (scheme eval) (scheme file) "
              "(scheme inexact) (scheme lazy) (scheme load) (scheme process-context) (scheme read) (scheme repl) "
              "(scheme time) (scheme write))",
}
SOURCES = [("chibi", "chibi-r7rs-tests.scm"), ("foment", "foment-r7rs.scm")]


# ---------------------------------------------------------------- source reader with spans

class Node:
    __slots__ = ("kind", "start", "end", "children", "text", "fold")

    def __init__(self, kind, start, end, children=None, text=None, fold=False):
        self.kind, self.start, self.end = kind, start, end
        self.children, self.text, self.fold = children or [], text, fold

    def head(self):
        if self.kind == "list" and self.children and self.children[0].kind == "atom":
            return self.children[0].text
        return None


DELIM = set(" \t\n\r\f\v()[]\";")


class SrcReader:
    def __init__(self, text):
        self.s, self.i, self.n, self.fold = text, 0, len(text), False

    def skip(self):
        s = self.s
        while self.i < self.n:
            c = s[self.i]
            if c.isspace():
                self.i += 1
            elif c == ";":
                while self.i < self.n and s[self.i] != "\n":
                    self.i += 1
            elif s.startswith("#|", self.i):
                depth, self.i = 1, self.i + 2
                while depth:
                    if s.startswith("|#", self.i):
                        depth, self.i = depth - 1, self.i + 2
                    elif s.startswith("#|", self.i):
                        depth, self.i = depth + 1, self.i + 2
                    else:
                        self.i += 1
            elif s.startswith("#;", self.i):
                self.i += 2
                self.read()
            elif s.startswith("#!fold-case", self.i):
                self.fold, self.i = True, self.i + len("#!fold-case")
            elif s.startswith("#!no-fold-case", self.i):
                self.fold, self.i = False, self.i + len("#!no-fold-case")
            else:
                return

    def delimited(self, close):
        s = self.s
        self.i += 1
        while s[self.i] != close:
            self.i += 2 if s[self.i] == "\\" else 1
        self.i += 1

    def read(self):
        self.skip()
        s, st = self.s, self.i
        c = s[st]
        if c in "([":
            self.i += 1
            kids = []
            while True:
                self.skip()
                if s[self.i] in ")]":
                    self.i += 1
                    return Node("list", st, self.i, kids)
                kids.append(self.read())
        if s.startswith("#(", st) or s[st:st + 4].lower() == "#u8(":
            self.i = st + (2 if s[st + 1] == "(" else 4)
            kids = []
            while True:
                self.skip()
                if s[self.i] == ")":
                    self.i += 1
                    return Node("vec", st, self.i, kids)
                kids.append(self.read())
        if c == '"':
            self.delimited('"')
            return Node("str", st, self.i)
        if c == "|":
            self.delimited("|")
            return Node("atom", st, self.i, text=s[st + 1:self.i - 1], fold=self.fold)
        if c in "'`,":
            self.i += 2 if s.startswith(",@", st) else 1
            kid = self.read()
            return Node("prefix", st, kid.end, [kid], text=c)
        if s.startswith("#\\", st):
            self.i = st + 3
            while self.i < self.n and s[self.i] not in DELIM:
                self.i += 1
            return Node("char", st, self.i)
        m = re.compile(r"#\d+=").match(s, st)
        if m:
            self.i = m.end()
            kid = self.read()
            return Node("prefix", st, kid.end, [kid])
        while self.i < self.n and s[self.i] not in DELIM:
            self.i += 1
        if self.i == st:
            raise SyntaxError(f"unexpected {c!r} at {st}")
        tok = s[st:self.i]
        return Node("atom", st, self.i, text=tok.lower() if self.fold else tok, fold=self.fold)

    def read_all(self):
        out = []
        while True:
            self.skip()
            if self.i >= self.n:
                return out
            fold = self.fold
            node = self.read()
            node.fold = fold
            out.append(node)


NUM_RE = re.compile(r"^([+-]?[0-9.]|#[eixobd]|[+-](inf|nan)\.0|[+-]i$)", re.I)


def symbols(node, acc=None):
    acc = set() if acc is None else acc
    stack = [node]
    while stack:
        n = stack.pop()
        if n.kind == "atom" and not NUM_RE.match(n.text) and n.text not in (".", "#t", "#f", "#true", "#false"):
            acc.add(n.text)
        stack.extend(n.children)
    return acc


def _formals(node):
    return symbols(node) if node.kind in ("atom", "list") else set()


def _body_free(forms):
    """Free symbols of a body, with internal definitions bound throughout the body."""
    bound = set()
    for f in forms:
        if f.head() in ("define", "define-syntax", "define-values", "define-record-type"):
            bound |= provides(f, set()) if f.head() != "define-record-type" else symbols(f)
    out = set()
    for f in forms:
        h = f.head()
        if h == "define" and len(f.children) > 2 and f.children[1].kind == "list":
            out |= _body_free(f.children[2:]) - _formals(f.children[1])
        elif h in ("define", "define-syntax") and len(f.children) > 2:
            out |= _body_free(f.children[2:])
        elif h == "define-values" and len(f.children) > 2:
            out |= _body_free(f.children[2:])
        else:
            out |= free_symbols(f)
    return out - bound


def free_symbols(node):
    """Rough free-variable analysis (lambda/let-family/do/case-lambda/guard scopes, quoted data skipped)."""
    if node.kind == "atom":
        return symbols(node)
    if node.kind == "prefix":
        return set() if node.text == "'" else free_symbols(node.children[0])
    if node.kind != "list":
        return set().union(*(free_symbols(k) for k in node.children)) if node.children else set()
    h, kids = node.head(), node.children
    try:
        if h == "quote":
            return set()
        if h in ("check-equal", "check-error"):  # first argument is an unevaluated datum
            return set().union(*(free_symbols(k) for k in kids[2:]))
        if h == "check-syntax":  # the expression is evaluated by `eval` in a fresh standard environment
            return set()
        if h == "lambda" and len(kids) > 2:
            return _body_free(kids[2:]) - _formals(kids[1])
        if h in ("let", "let*", "letrec", "letrec*", "let-values", "let*-values") and len(kids) > 2:
            name, bi = None, 1
            if kids[1].kind == "atom":
                name, bi = kids[1].text, 2
            names, inits = set(), set()
            for b in kids[bi].children:
                if b.kind == "list" and b.children:
                    names |= _formals(b.children[0])
                    for e in b.children[1:]:
                        inits |= free_symbols(e)
            body = _body_free(kids[bi + 1:]) - names - ({name} if name else set())
            if h in ("letrec", "letrec*", "let*", "let*-values"):
                inits -= names
            return body | inits
        if h == "do" and len(kids) > 2:
            names, rest = set(), set()
            for b in kids[1].children:
                if b.kind == "list" and b.children:
                    names |= _formals(b.children[0])
                    for e in b.children[1:]:
                        rest |= free_symbols(e)
            for k in kids[2:]:
                rest |= free_symbols(k)
            return rest - names
        if h == "case-lambda":
            out = set()
            for cl in kids[1:]:
                if cl.kind == "list" and cl.children:
                    out |= _body_free(cl.children[1:]) - _formals(cl.children[0])
            return out
        if h == "guard" and len(kids) > 1 and kids[1].kind == "list" and kids[1].children:
            var = _formals(kids[1].children[0])
            clauses = set().union(*(free_symbols(c) for c in kids[1].children[1:])) if len(kids[1].children) > 1 else set()
            return (clauses - var) | _body_free(kids[2:])
    except (IndexError, AttributeError):
        pass
    out = set()
    for k in kids:
        out |= free_symbols(k)
    return out


STATEFUL_SKIP = {"lambda", "case-lambda", "quote", "make-parameter", "syntax-rules"}


def stateful_names(node):
    """Names a setup form gives state that later checks may observe or mutate."""
    out = set_targets(node)
    h, kids = node.head(), node.children
    if h == "define" and len(kids) > 2 and kids[1].kind == "atom":
        v = kids[2]
        if v.kind == "list" and v.head() not in STATEFUL_SKIP:
            out.add(kids[1].text)
    if h == "begin":
        for k in kids[1:]:
            out |= stateful_names(k)
    return out


def contains_check(node):
    stack = [node]
    while stack:
        n = stack.pop()
        if n.head() in CHECK_HEADS:
            return True
        stack.extend(n.children)
    return False


def provides(node, std_ids):
    h = node.head()
    kids = node.children
    if h == "define" and len(kids) > 1:
        t = kids[1]
        while t.kind == "list" and t.children:
            t = t.children[0]
        return {t.text} if t.kind == "atom" else set()
    if h in ("define-syntax", "set!") and len(kids) > 1 and kids[1].kind == "atom":
        return {kids[1].text}
    if h == "define-values" and len(kids) > 1:
        return symbols(kids[1])
    if h == "define-record-type":
        out = set()
        for k in kids[1:]:
            out |= symbols(k)
        return out
    if h == "begin":
        out = set()
        for k in kids[1:]:
            out |= provides(k, std_ids)
        return out
    return symbols(node) - std_ids


def set_targets(node):
    out, stack = set(), [node]
    while stack:
        n = stack.pop()
        if n.head() == "set!" and len(n.children) > 1 and n.children[1].kind == "atom":
            out.add(n.children[1].text)
        stack.extend(n.children)
    return out


# ---------------------------------------------------------------- rewriting

SYNTAX_KEYWORDS = set("""quote quasiquote unquote unquote-splicing lambda if set! include include-ci cond case and or
when unless cond-expand let let* letrec letrec* let-values let*-values define define-values define-syntax let-syntax
letrec-syntax syntax-rules syntax-error define-record-type begin do delay delay-force parameterize guard case-lambda
import define-library else => ... _""".split())
USER_MACROS: set[str] = set()  # define-syntax names of the source being converted (set by make_cases)

def render(src, node, mode, stats):
    """Source text of `node` with every check call rewritten for `mode` ('A' actual / 'E' expected)."""
    h = node.head()
    if h in CHECK_HEADS:
        args = [render(src, k, mode, stats) for k in node.children[1:]]
        stats["checks"] += 1
        if h in ("test", "check-equal"):
            exp, x = args[-2], args[-1]
            if h == "check-equal":
                exp = f"(quote {exp})"
            return f"(begin (write {x}) (newline))" if mode == "A" else f"(begin {x} (write {exp}) (newline))"
        if h == "test-assert":
            x = args[-1]
            return f"(begin (write (if {x} #t #f)) (newline))" if mode == "A" else f"(begin {x} (write #t) (newline))"
        if h == "test-values":
            exp, x = args[-2], args[-1]
            if mode == "A":
                return f"(call-with-values (lambda () {x}) (lambda vals (write vals) (newline)))"
            return (f"(begin (call-with-values (lambda () {x}) list) "
                    f"(call-with-values (lambda () {exp}) (lambda vals (write vals) (newline))))")
        if h in ("test-error", "check-error", "check-syntax"):
            stats["errors"] += 1
            x = args[-1]
            if mode == "E":
                return "(begin (write 'error) (newline))"
            if h == "check-syntax":
                # eval must work on a well-formed lambda before the malformed one is expected to be rejected
                return (f"(begin (write (let ((env {SYNTAX_ENV})) (if (procedure? (eval '(lambda () 1) env)) "
                        f"(guard (e (#t 'error)) (eval '(lambda () {x}) env) 'no-error) 'broken-eval))) (newline))")
            target = node.children[-1]
            f = target.children[0].text if target.kind == "list" and target.children and target.children[0].kind == "atom" else None
            if f and f not in SYNTAX_KEYWORDS and f not in USER_MACROS:
                # the procedure under test must exist: an unbound name is an uncaught error, not a passed check
                return f"(begin (write (if (procedure? {f}) (guard (e (#t 'error)) {x} 'no-error) 'no-procedure)) (newline))"
            return f"(begin (write (guard (e (#t 'error)) {x} 'no-error)) (newline))"
    if not node.children:
        return src[node.start:node.end]
    parts, pos = [], node.start
    for k in node.children:
        parts.append(src[pos:k.start])
        parts.append(render(src, k, mode, stats))
        pos = k.end
    parts.append(src[pos:node.end])
    return "".join(parts)


def form_text(src, node, mode, stats):
    t = render(src, node, mode, stats)
    return f"#!fold-case\n{t}\n#!no-fold-case" if node.fold else t


# ---------------------------------------------------------------- suite -> cases

def section_map(source, text):
    """[(offset, section)] from test-begin forms (chibi) or ';; ---- name ----' headers (foment)."""
    if source == "foment":
        out = [(0, "identifiers")]
        for m in re.finditer(r"^;; ---- (.+?) ----", text, re.M):
            out.append((m.start(), m.group(1)))
        for m in re.finditer(r"^;; Additional test cases from Seth Alves", text, re.M):
            out.append((m.start(), "additional"))
        return sorted(out)
    return []


def build_units(source, text, std_ids):
    forms = SrcReader(text).read_all()
    secs = section_map(source, text)
    items = []  # (index, kind, node, section)
    stack = ["general"]
    for idx, f in enumerate(forms):
        h = f.head()
        if h == "test-begin":
            stack.append(text[f.children[1].start + 1:f.children[1].end - 1])
            continue
        if h == "test-end":
            if len(stack) > 1:
                stack.pop()
            continue
        if h == "import":
            continue
        if h == "cond-expand" and ("check-equal" in symbols(f) or "chibi" in symbols(f)):
            continue
        if h == "define-syntax" and len(f.children) > 1 and f.children[1].text in ("check-equal", "check-syntax", "check-error"):
            continue
        if source == "foment":
            sec = [s for off, s in secs if off <= f.start][-1]
        else:
            sec = stack[-1]
        is_unit = (h not in DEF_HEADS or h == "begin") and (contains_check(f) or h in HELPER_HEADS)
        items.append((idx, "unit" if is_unit else "setup", f, sec))
    return items


def closure(seed_syms, setup, limit_idx, std_ids):
    """Indices of setup forms (before limit_idx) that the seed symbols transitively depend on."""
    need, chosen = set(seed_syms), set()
    changed = True
    while changed:
        changed = False
        for idx, node, prov, refs in setup:
            if idx >= limit_idx or idx in chosen:
                continue
            if prov & need:
                chosen.add(idx)
                need |= refs
                changed = True
    return chosen, need


def make_cases(source, text, std_ids):
    items = build_units(source, text, std_ids)
    USER_MACROS.clear()
    for f in SrcReader(text).read_all():
        stack = [f]
        while stack:
            n = stack.pop()
            if n.head() in ("define-syntax", "let-syntax", "letrec-syntax") and len(n.children) > 1:
                if n.children[1].kind == "atom":
                    USER_MACROS.add(n.children[1].text)
                else:
                    USER_MACROS.update(b.children[0].text for b in n.children[1].children
                                       if b.kind == "list" and b.children and b.children[0].kind == "atom")
            stack.extend(n.children)
    setup = [(idx, node, provides(node, std_ids), _body_free([node]) | set_targets(node))
             for idx, kind, node, sec in items if kind == "setup"]
    defined = set().union(*(p for _, _, p, _ in setup)) if setup else set()
    mutable = set()
    for _, node, _, _ in setup:
        mutable |= stateful_names(node)
    mutable &= defined
    units = [(idx, node, sec) for idx, kind, node, sec in items if kind == "unit"]
    # union-find units of the same section that share a mutable top-level variable
    parent = list(range(len(units)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    owner: dict[tuple[str, str], int] = {}
    for u, (idx, node, sec) in enumerate(units):
        _, need = closure(free_symbols(node), setup, idx, std_ids)
        for name in sorted(need & mutable):
            key = (sec, name)
            if key in owner:
                parent[find(u)] = find(owner[key])
            else:
                owner[key] = u
    groups: dict[int, list[int]] = {}
    for u in range(len(units)):
        groups.setdefault(find(u), []).append(u)
    node_by_idx = {idx: node for idx, kind, node, sec in items}
    cases = []
    for members in groups.values():
        us = [units[u] for u in sorted(members)]
        last = max(idx for idx, _, _ in us)
        seed = set()
        for _, node, _ in us:
            seed |= free_symbols(node)
        chosen, need = closure(seed, setup, last, std_ids)
        order = sorted(chosen | {idx for idx, _, _ in us})
        if need & EXCLUDE_SYMS:
            continue
        stats = {"checks": 0, "errors": 0}
        prog_a = "\n".join(form_text(text, node_by_idx[i], "A", stats) for i in order)
        n_checks, n_err = stats["checks"], stats["errors"]
        prog_e = "\n".join(form_text(text, node_by_idx[i], "E", stats) for i in order)
        first = us[0][1]
        cases.append({
            "source": source, "section": us[0][2], "line": text.count("\n", 0, first.start) + 1,
            "program": prog_a + "\n", "expected_program": prog_e + "\n",
            "n_units": len(us), "n_checks_total": n_checks, "error_checks": n_err,
        })
    return cases


# ---------------------------------------------------------------- chibi

def chibi_runner(prefix: Path):
    env = dict(os.environ, LD_LIBRARY_PATH=str(prefix / "lib"),
               CHIBI_MODULE_PATH=f"{prefix / 'share/chibi'}:{prefix / 'lib/chibi'}")
    img = prefix / "r7.img"
    if not img.exists():
        mods = ["scheme.base", "scheme.char", "scheme.lazy", "scheme.inexact", "scheme.complex", "scheme.time",
                "scheme.file", "scheme.read", "scheme.write", "scheme.eval", "scheme.process-context",
                "scheme.case-lambda", "scheme.r5rs", "scheme.cxr", "scheme.repl", "scheme.load"]
        subprocess.run([str(prefix / "bin/chibi-scheme")] + [f"-m{m}" for m in mods] + ["-d", str(img)],
                       env=env, check=True, capture_output=True)

    def run(source: str, program: str, timeout: float = 20.0) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "prog.scm"
            p.write_text(IMPORTS[source] + "\n" + program)
            try:
                r = subprocess.run([str(prefix / "bin/chibi-scheme"), "-i", str(img), str(p)], cwd=d, env=env,
                                   stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return 124, ""
            return r.returncode, r.stdout.decode("utf-8", errors="replace")
    return run, env


def std_identifiers(prefix: Path, env) -> set[str]:
    libs = ["(scheme base)", "(scheme case-lambda)", "(scheme char)", "(scheme complex)", "(scheme cxr)",
            "(scheme eval)", "(scheme file)", "(scheme inexact)", "(scheme lazy)", "(scheme load)",
            "(scheme process-context)", "(scheme read)", "(scheme repl)", "(scheme time)", "(scheme write)",
            "(scheme r5rs)"]
    prog = ("(import (scheme base) (scheme write) (chibi modules))\n(for-each (lambda (lib) (for-each (lambda (s) "
            "(write s) (newline)) (module-exports (find-module lib)))) '(" + " ".join(libs) + "))")
    with tempfile.NamedTemporaryFile("w", suffix=".scm") as f:
        f.write(prog)
        f.flush()
        out = subprocess.run([str(prefix / "bin/chibi-scheme"), f.name], env=env, capture_output=True, text=True,
                             check=True).stdout
    return set(out.split()) | {"else", "=>", "...", "_", "unquote", "unquote-splicing"}


def main() -> None:
    prefix = Path(sys.argv[1]).resolve()
    run, env = chibi_runner(prefix)
    std_ids = std_identifiers(prefix, env)
    cases, seen = [], set()
    for source, fname in SOURCES:
        text = (DATA / fname).read_text()
        for c in make_cases(source, text, std_ids):
            if c["program"] in seen:
                continue
            seen.add(c["program"])
            cases.append(c)

    def expect(c):
        rc, out = run(c["source"], c["expected_program"])
        return out if rc == 0 else None

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        exps = list(ex.map(expect, cases))
    ns: dict = {}
    exec(COMPARE_PY, ns)
    out, unreadable = [], 0
    for c, e in zip(cases, exps):
        if e is None:
            continue
        try:  # canonical `write` text of the expected data; opaque objects (#<procedure>, eof...) are dropped
            canon = ns["canonical_output"](e)
        except Exception:
            unreadable += 1
            continue
        c = {k: v for k, v in c.items() if k != "expected_program"}
        c["expected"] = canon
        c["key"] = f"{c['source']}:{c['line']}"
        out.append(c)
    keys = [c["key"] for c in out]
    assert len(keys) == len(set(keys)), "duplicate case keys"
    (DATA / "cases.json").write_text(json.dumps(out, indent=0, ensure_ascii=False))
    print(f"{len(cases)} cases converted; {len(out)} with an expected output from chibi "
          f"({len(cases) - len(out) - unreadable} expected-mode programs failed, {unreadable} unreadable outputs)")


if __name__ == "__main__":
    main()
