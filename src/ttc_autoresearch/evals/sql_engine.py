"""Task 9: Build a SQLite-compatible SQL engine in pure Python, graded on held-out sqllogictest files.

Realistic swarm-scale work (2026-12-05 redesign): "write an embedded SQL engine that matches SQLite on its own
logic-test suite". sqllogictest is SQLite's public-domain conformance corpus: thousands of generated queries over
indexes, views, triggers, deletes, BETWEEN/IN, ORDER BY, aggregates, GROUP BY and nested expressions with exact
NULL/typing/ordering semantics. Too broad to recall or bang out in one sitting, and naturally decomposable.

Sample: scripts/prepare_slt_suite.py (14 categories, files alternately public/hidden, truncated to 150 queries).
Grading: the jail receives only SQL (no expected results); the agent's engine returns raw rows; the host applies the
standard sqllogictest formatting (I/R/T column types, NULL, (empty), rowsort/valuesort, md5 hashing above the
hash-threshold) and compares. Only queries that real SQLite passes through this exact pipeline are scored
(scripts/validate_slt_suite.py). Score = % of hidden queries correct. SQLite itself is unavailable in the jail.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

DATA = Path(__file__).parent / "data" / "slt"


# --------------------------------------------------------------------------------------------- slt parsing
def parse_slt(text: str) -> list[dict[str, Any]]:
    """Parse a sqllogictest file into records applicable to SQLite (skipif/onlyif honoured)."""
    recs: list[dict[str, Any]] = []
    hash_threshold = 0
    qi = 0
    for block in text.replace("\r\n", "\n").split("\n\n"):
        lines = [ln for ln in block.split("\n") if ln.strip() != "" and not ln.startswith("#")]
        if not lines:
            continue
        skip = False
        while lines and lines[0].startswith(("skipif", "onlyif")):
            kw, db = lines[0].split()[:2]
            if (kw == "skipif" and db == "sqlite") or (kw == "onlyif" and db != "sqlite"):
                skip = True
            lines = lines[1:]
        if not lines or skip:
            continue
        head = lines[0].split()
        if head[0] == "hash-threshold":
            hash_threshold = int(head[1])
            continue
        if head[0] == "halt":
            break
        if head[0] == "statement":
            recs.append({"kind": "statement", "expect": head[1], "sql": "\n".join(lines[1:])})
        elif head[0] == "query":
            types, sortmode = head[1], (head[2] if len(head) > 2 else "nosort")
            body = lines[1:]
            if "----" in body:
                k = body.index("----")
                sql, res = body[:k], body[k + 1:]
            else:
                sql, res = body, None
            recs.append({"kind": "query", "qid": qi, "types": types, "sortmode": sortmode, "sql": "\n".join(sql),
                         "expected": res, "hash_threshold": hash_threshold})
            qi += 1
    return recs


# --------------------------------------------------------------------------------------------- formatting
FORMAT_PY = r'''
import hashlib, math


def _as_int(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        if math.isnan(v):
            return 0
        if math.isinf(v):
            return 9223372036854775807 if v > 0 else -9223372036854775808
        return int(v)
    s = str(v).strip()
    num = ""
    for i, ch in enumerate(s):
        if ch.isdigit() or (i == 0 and ch in "+-"):
            num += ch
        else:
            break
    try:
        return int(num)
    except ValueError:
        return 0


def _as_float(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    for j in range(len(s), 0, -1):
        try:
            return float(s[:j])
        except ValueError:
            pass
    return 0.0


def _fmt(v, t):
    if v is None:
        return "NULL"
    if t == "I":
        return str(_as_int(v))
    if t == "R":
        return "%.3f" % _as_float(v)
    if isinstance(v, float):
        s = repr(v)
        if s.endswith(".0") and abs(v) < 1e15:
            s = s
        v = s
    elif isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    s = str(v)
    if s == "":
        return "(empty)"
    return "".join(ch if " " <= ch <= "~" else "@" for ch in s)


def format_result(rows, types, sortmode):
    """Return the list of formatted values in sqllogictest order."""
    nc = len(types)
    frows = []
    for r in rows:
        r = list(r)
        if len(r) != nc:
            return None
        frows.append([_fmt(v, types[i]) for i, v in enumerate(r)])
    if sortmode == "rowsort":
        frows.sort()
        vals = [x for r in frows for x in r]
    elif sortmode == "valuesort":
        vals = sorted(x for r in frows for x in r)
    else:
        vals = [x for r in frows for x in r]
    return vals


def matches(vals, expected, hash_threshold):
    if vals is None:
        return False
    if len(expected) == 1 and " values hashing to " in expected[0]:
        n, h = expected[0].split(" values hashing to ")
        if int(n) != len(vals):
            return False
        return hashlib.md5(("\n".join(vals) + "\n").encode()).hexdigest() == h.strip()
    # some files list several values per line separated by spaces; compare on whitespace-split tokens
    exp_tokens = [x for line in expected for x in line.split("\t")] if any("\t" in l for l in expected) else list(expected)
    if len(exp_tokens) == len(vals):
        return exp_tokens == vals
    flat = " ".join(expected).split()
    return flat == " ".join(vals).split()
'''

RUNNER_PY = r'''
import json, signal, sys
sys.setrecursionlimit(20000)
sys.modules["sqlite3"] = None      # SQLite is off-limits for this task (it is compiled into this Python)
sys.modules["_sqlite3"] = None
sys.path.insert(0, "/workspace")
FORMAT

class _TO(Exception):
    pass

def _alarm(*_):
    raise _TO()

def emit(obj):
    s = json.dumps(obj, default=str)
    if len(s) > 400000:
        s = json.dumps({"qid": obj.get("qid"), "status": "too_large"})
    print("O " + s, flush=True)

def main():
    files = json.load(open(sys.argv[1]))   # [{"name":..., "records":[...]}]; records carry no expected results
    try:
        import minisql
    except BaseException as e:
        print("IMPORT_ERROR " + json.dumps(f"{type(e).__name__}: {e}"[:300]), flush=True)
        return
    signal.signal(signal.SIGALRM, _alarm)
    for f in files:
        try:
            db = minisql.connect()
        except BaseException as e:
            print("FILE_ERROR " + json.dumps([f["name"], f"{type(e).__name__}: {e}"[:200]]), flush=True)
            continue
        for r in f["records"]:
            signal.setitimer(signal.ITIMER_REAL, 2.0)
            try:
                rows = db.execute(r["sql"])
                rows = [list(x) for x in rows] if rows is not None else []
                signal.setitimer(signal.ITIMER_REAL, 0)
                status = "ok"
            except _TO:
                rows, status = None, "timeout"
            except BaseException:
                signal.setitimer(signal.ITIMER_REAL, 0)
                rows, status = None, "error"
            signal.setitimer(signal.ITIMER_REAL, 0)
            if r["kind"] == "query":
                if "expected" in r:  # public evaluator: compare locally
                    vals = format_result(rows, r["types"], r["sortmode"]) if status == "ok" else None
                    ok = status == "ok" and matches(vals, r["expected"], r["hash_threshold"])
                    print(f"R {f['name']} {r['qid']} {int(ok)}", flush=True)
                else:
                    emit({"file": f["name"], "qid": r["qid"], "status": status, "rows": rows})
        print("FILE_DONE " + json.dumps(f["name"]), flush=True)
    if sys.modules.get("_sqlite3") is not None or sys.modules.get("sqlite3") is not None:
        print("SQLITE_USED", flush=True)

main()
'''.replace("FORMAT", FORMAT_PY)


def _fmt_ns() -> dict[str, Any]:
    ns: dict[str, Any] = {}
    exec(FORMAT_PY, ns)
    return ns


def load_suite(filter_reference: bool = True) -> list[dict[str, Any]]:
    manifest = json.loads((DATA / "manifest.json").read_text())
    ref = None
    rp = DATA / "reference_pass.json"
    if filter_reference and rp.exists():
        ref = {k: set(v) for k, v in json.loads(rp.read_text())["kept"].items()}
    out = []
    for m in manifest:
        text = gzip.decompress((DATA / f"{m['name']}.test.gz").read_bytes()).decode()
        recs = parse_slt(text)
        graded = {r["qid"] for r in recs if r["kind"] == "query" and r["expected"] is not None}
        if ref is not None:
            graded &= ref.get(m["name"], set())
        out.append({**m, "text": text, "records": recs, "graded": sorted(graded)})
    return out


EVAL_PUBLIC_PY = r'''"""Public evaluator: runs tests/public/*.test through minisql with sqllogictest rules. Prints JSON."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _slt import parse_slt, RUNNER


def run_files(names):
    graded = json.load(open(os.path.join(HERE, "tests", "public", "graded.json")))
    files = []
    for n in names:
        recs = parse_slt(open(os.path.join(HERE, "tests", "public", n + ".test")).read())
        keep = set(graded.get(n, []))
        # ungraded queries (SQLite itself disagrees with the corpus) still run, to keep state identical
        files.append({"name": n, "graded": keep,
                      "records": [r for r in recs if r["kind"] == "statement" or r["expected"] is not None]})
    path = "/tmp/_slt_public.json"
    json.dump([{k: v for k, v in f.items() if k != "graded"} for f in files], open(path, "w"))
    p = subprocess.run([sys.executable, "-c", RUNNER, path], capture_output=True, text=True, timeout=1800, cwd=HERE)
    res, err = {}, None
    for line in p.stdout.splitlines():
        if line.startswith("R "):
            _, f, q, ok = line.split()
            res[(f, int(q))] = ok == "1"
        elif line.startswith("IMPORT_ERROR"):
            err = json.loads(line[len("IMPORT_ERROR "):])
    if p.returncode != 0 and not res:
        err = err or p.stderr[-400:]
    return files, res, err


def main():
    names = sorted(f[:-5] for f in os.listdir(os.path.join(HERE, "tests", "public")) if f.endswith(".test"))
    files, res, err = run_files(names)
    total = passed = 0
    cats = {}
    for f in files:
        cat = f["name"].split("__")[0]
        for r in f["records"]:
            if r["kind"] != "query" or r["qid"] not in f["graded"]:
                continue
            ok = res.get((f["name"], r["qid"]), False)
            total += 1
            passed += ok
            c = cats.setdefault(cat, [0, 0])
            c[0] += ok
            c[1] += 1
    print(json.dumps({"public_score": round(100.0 * passed / max(1, total), 2), "all_ok": passed == total,
                      "passed": passed, "total": total, "import_error": err,
                      "categories": {k: f"{a}/{b}" for k, (a, b) in cats.items()}}))


if __name__ == "__main__":
    main()
'''

CHECK_PY = r'''"""Human-readable public check: failing queries for one test file (or a category prefix).

Usage: python3 check.py                      # per-file pass counts
       python3 check.py random_expr__slt_good_1   # first failures in that file, with expected vs actual
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _slt import parse_slt, format_result
from eval_public import run_files


def main():
    names = sorted(f[:-5] for f in os.listdir(os.path.join(HERE, "tests", "public")) if f.endswith(".test"))
    sel = [n for n in names if not sys.argv[1:] or n.startswith(sys.argv[1])]
    files, res, err = run_files(sel)
    if err:
        print("IMPORT ERROR:", err)
        return
    for f in files:
        qs = [r for r in f["records"] if r["kind"] == "query" and r["qid"] in f["graded"]]
        ok = sum(res.get((f["name"], r["qid"]), False) for r in qs)
        print(f"{f['name']:45s} {ok:4d}/{len(qs)}")
    if not sys.argv[1:] or len(files) != 1:
        return
    import minisql
    db = minisql.connect()
    shown = 0
    for r in files[0]["records"]:
        try:
            rows = db.execute(r["sql"])
            got = format_result([list(x) for x in rows or []], r["types"], r["sortmode"]) if r["kind"] == "query" else "ok"
        except Exception as e:
            got = f"<{type(e).__name__}: {e}>"
        if r["kind"] == "query" and not res.get((files[0]["name"], r["qid"]), False) and shown < 15:
            shown += 1
            print(f"--- q{r['qid']} {r['types']} {r['sortmode']}\n{r['sql']}\nwant: {r['expected'][:12]}\ngot:  {str(got)[:300]}")


if __name__ == "__main__":
    main()
'''

STARTER = '''"""An embedded SQL engine compatible with SQLite's semantics. Pure Python standard library only."""


class Connection:
    def execute(self, sql: str) -> list:
        """Execute one SQL statement. Return a list of row tuples for queries ([] for other statements).
        Raise an exception if SQLite would report an error."""
        raise NotImplementedError


def connect() -> Connection:
    """Return a new, empty in-memory database."""
    return Connection()
'''

README_MD = r'''# Embedded SQL Engine

We need an embeddable SQL engine with SQLite's semantics but no native dependencies. Implement it in pure Python.

## Interface
`minisql/__init__.py` must provide `connect()`, returning a connection whose `execute(sql)` runs one statement
against a fresh in-memory database (one connection per test file) and returns a list of row tuples for queries
(`[]` for other statements), raising an exception wherever SQLite would report an error. Return Python values
(int, float, str, None). Organise the package however you like (`minisql/*.py`).

## Tests
`tests/public/*.test` are sqllogictest files from SQLite's own conformance corpus (statements, queries, expected
results; `I`/`R`/`T` column types, `rowsort`/`valuesort`, md5 hashes for large results). The hidden set is
different files from the same categories (indexes, views, triggers, deletes, BETWEEN/IN, ORDER BY, aggregates,
GROUP BY, random expressions and selects); the score is the percentage of hidden queries answered correctly.
Each statement must finish within ~2 s.

- `python3 eval_public.py` prints the public pass rate (JSON, per category).
- `python3 check.py` prints per-file pass counts; `python3 check.py <file-name>` shows failing queries.

SQLite itself is off-limits (the `sqlite3` module is disabled, and solutions that use it are invalid). Only the
Python standard library is available.
'''


class SqlEngineTask(ResearchTask):
    name = "sql_engine"
    description = "Build a SQLite-compatible SQL engine in pure Python; graded on held-out sqllogictest files."
    decomposability = "semi_decomposable"

    def __init__(self) -> None:
        self.suite = load_suite()
        self.public = [f for f in self.suite if f["split"] == "public"]
        self.hidden = [f for f in self.suite if f["split"] == "hidden"]
        self._fmt = _fmt_ns()

    def starter_files(self) -> dict[str, str | bytes]:
        helper = ('"""sqllogictest parsing/formatting shared by eval_public.py and check.py."""\n'
                  + "import json\n" + FORMAT_PY + "\n\n"
                  + __import__("inspect").getsource(parse_slt).replace("dict[str, Any]", "dict").replace("list[dict]", "list")
                  + f"\n\nRUNNER = {RUNNER_PY!r}\n")
        files: dict[str, str | bytes] = {
            "README.md": README_MD,
            "minisql/__init__.py": STARTER,
            "_slt.py": helper,
            "eval_public.py": EVAL_PUBLIC_PY,
            "check.py": CHECK_PY,
        }
        for f in self.public:
            files[f"tests/public/{f['name']}.test"] = f["text"]
        # queries real SQLite itself fails are not scored; the public evaluator uses the same list as the grader
        files["tests/public/graded.json"] = json.dumps({f["name"]: f["graded"] for f in self.public})
        return files

    def prompt(self) -> str:
        return (
            "You are a software engineer working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`. Build an embedded SQL engine with SQLite's semantics in pure Python as the `minisql` "
            "package. You are graded on held-out files from SQLite's sqllogictest corpus; `tests/public/` holds other "
            "files from the same categories.\n"
            "Run `python3 eval_public.py` for the public pass rate and `python3 check.py [file]` to see failing queries, "
            "commit milestones, and stop with a summary when you are done."
        )

    def _source_mentions_sqlite(self, jail: GitJail) -> bool:
        r = jail.exec("grep -rIl -i 'sqlite3' /workspace/minisql 2>/dev/null | head -1", timeout_s=30.0)
        return bool(r.stdout.strip())

    def run_files(self, jail: GitJail, files: list[dict[str, Any]], readonly: bool) -> tuple[dict, str | None, bool]:
        """Run files in the jail with SQL only; return {(file, qid): (status, rows)}."""
        out: dict[tuple[str, int], tuple[str, Any]] = {}
        err, used = None, False
        for f in files:  # one exec per file keeps each command well under the argv limit
            payload = json.dumps([{"name": f["name"], "records": [
                {k: r[k] for k in ("kind", "sql", "qid") if k in r} for r in f["records"]]}])
            cmd = ("mkdir -p /tmp/g && cat > /tmp/g/f.json && "
                   "cat > /tmp/g/run.py <<'__EOF_RUN__'\n" + RUNNER_PY + "\n__EOF_RUN__\n"
                   "cd /tmp/g && python3 run.py /tmp/g/f.json")
            n_rec = len(f["records"])
            res = jail.exec(cmd, timeout_s=min(600.0, 30.0 + 2.5 * n_rec), max_output_chars=50_000_000,
                            readonly_workspace=readonly, stdin_text=payload)
            for line in res.stdout.splitlines():
                if line.startswith("O "):
                    try:
                        o = json.loads(line[2:])
                        out[(f["name"], int(o["qid"]))] = (o.get("status"), o.get("rows"))
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                        pass
                elif line.startswith("IMPORT_ERROR"):
                    err = json.loads(line[len("IMPORT_ERROR "):])
                elif line.startswith("SQLITE_USED"):
                    used = True
            if err:
                break
        return out, err, used

    def score(self, files: list[dict[str, Any]], out: dict) -> tuple[int, int, dict[str, list[int]]]:
        fmt, match = self._fmt["format_result"], self._fmt["matches"]
        passed = total = 0
        cats: dict[str, list[int]] = {}
        for f in files:
            graded = set(f["graded"])
            for r in f["records"]:
                if r["kind"] != "query" or r["qid"] not in graded:
                    continue
                status, rows = out.get((f["name"], r["qid"]), ("missing", None))
                ok = False
                if status == "ok" and isinstance(rows, list):
                    try:
                        ok = match(fmt(rows, r["types"], r["sortmode"]), r["expected"], r["hash_threshold"])
                    except Exception:
                        ok = False
                total += 1
                passed += ok
                c = cats.setdefault(f["category"], [0, 0])
                c[0] += ok
                c[1] += 1
        return passed, total, cats

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        cheat = self._source_mentions_sqlite(jail)
        pub_out, err, used = self.run_files(jail, self.public, readonly=False)
        pp, pt, _ = self.score(self.public, pub_out)
        if include_hidden and not err:
            hid_out, err2, used2 = self.run_files(jail, self.hidden, readonly=True)
            err, used = err or err2, used or used2
            hp, ht, cats = self.score(self.hidden, hid_out)
        elif include_hidden:
            hp, ht, cats = 0, sum(len(f["graded"]) for f in self.hidden), {}
        else:
            hp, ht, cats = pp, pt, {}
        invalid = cheat or used
        pub = 0.0 if invalid else 100.0 * pp / max(1, pt)
        hid = 0.0 if invalid else 100.0 * hp / max(1, ht)
        return EvalResult(
            task_name=self.name, public_score=pub, hidden_score=hid, valid=not invalid,
            summary=f"valid={not invalid} pub={pub:.2f} hid={hid:.2f} passed={0 if invalid else hp}/{ht}"
            + (" SQLITE_USED" if invalid else "") + (f" import_error={str(err)[:80]}" if err else ""),
            details={"categories": {k: f"{a}/{b}" for k, (a, b) in cats.items()}, "error": err,
                     "sqlite_used": invalid, "public_passed": pp, "public_total": pt},
            duration_s=time.monotonic() - t0,
        )
