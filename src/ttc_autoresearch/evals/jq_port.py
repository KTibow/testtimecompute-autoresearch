"""Task 7: Port jq to Python, graded on jq's own test suite (git-to-zig-style realistic port).

Why this task (2026-12-05): the work people actually hand to a swarm is "reimplement this real tool so it passes
its real test suite, make no mistakes" (Paradigm 3's git-to-zig was their cleanest signal: decomposable, many
independently passing tests, restarts and teams both helped). jq is offline-friendly, has ~800 conformance cases
across parsing, paths, builtins, formats, math and regex, and a full port is thousands of lines.

Grading: cases from tests/jq.test and tests/man.test (jq master, MIT), minus cases needing the environment,
stdin streams, modules, clocks or process exits, deduplicated, restricted to cases that the released jq 1.8.1
passes through our comparator (scripts/validate_jq_suite.py), split 50/50 public/hidden stratified by suite
section. Score = 100 x fraction of hidden cases passed. Reference binaries/libraries are masked in the jail and
hidden cases run with a read-only workspace.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

DATA = Path(__file__).parent / "data" / "jq"
EXCLUDE_RE = re.compile(
    r"\$ENV|\benv\b|\binputs?\b|input_filename|input_line_number|\$__loc__|\$__prog_args|\bnow\b|localtime|"
    r"\bimport\b|\binclude\b|modulemeta|get_search_list|\bdebug\b|\bstderr\b|\bhalt\b|halt_error|get_jq_origin|"
    r"\binput_\w+|@sh\b.*\$|getpath\(\[\"a\",\"b\"\]\)\s*\|\s*input"
)


def parse_jq_test_file(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text().split("\n")
    out: list[dict[str, Any]] = []
    i, section = 0, "general"
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            s = line.strip("# ").strip()
            if s and len(s) < 70 and not s.lower().startswith(("fixme", "todo", "note")):
                section = s
            i += 1
            continue
        if not line.strip():
            i += 1
            continue
        if line.startswith("%%FAIL"):
            prog = lines[i + 1]
            j = i + 2
            while j < len(lines) and lines[j].strip():
                j += 1
            out.append({"kind": "fail", "section": section, "program": prog, "input": "null", "expected": []})
            i = j
            continue
        prog, inp = line, lines[i + 1] if i + 1 < len(lines) else ""
        j, expected = i + 2, []
        while j < len(lines) and lines[j].strip() and not lines[j].startswith("#"):
            expected.append(lines[j])
            j += 1
        out.append({"kind": "ok", "section": section, "program": prog, "input": inp, "expected": expected})
        i = j
    return out


def case_key(c: dict[str, Any]) -> str:
    return json.dumps([c["kind"], c["program"], c["input"]])


def load_cases(filter_reference: bool = True) -> list[dict[str, Any]]:
    """Parse the suite; by default keep only cases a released jq passes (see scripts/validate_jq_suite.py)."""
    ref_keys = None
    ref_path = DATA / "reference_pass.json"
    if filter_reference and ref_path.exists():
        ref_keys = set(json.loads(ref_path.read_text())["kept"])
    cases, seen = [], set()
    for fname in ("jq.test", "man.test"):
        for c in parse_jq_test_file(DATA / fname):
            if EXCLUDE_RE.search(c["program"]):
                continue
            key = (c["kind"], c["program"], c["input"])
            if key in seen:
                continue
            if c["kind"] == "ok":
                try:
                    c["expected_values"] = [json.loads(e) for e in c["expected"]]
                    json.loads(c["input"])
                except (json.JSONDecodeError, ValueError):
                    continue  # skip cases whose input/expected lines are not plain JSON (e.g. raw-output tests)
            seen.add(key)
            if ref_keys is not None and case_key(c) not in ref_keys:
                continue
            c["file"] = fname
            cases.append(c)
    for idx, c in enumerate(cases):
        c["id"] = idx
    return cases


def split_cases(cases: list[dict[str, Any]], seed: int = 20261205) -> tuple[list[dict], list[dict]]:
    by_sec: dict[str, list[dict]] = {}
    for c in cases:
        by_sec.setdefault(f"{c['file']}:{c['section']}", []).append(c)
    rng = random.Random(seed)
    pub, hid = [], []
    for key in sorted(by_sec):
        group = by_sec[key][:]
        rng.shuffle(group)
        half = len(group) // 2
        # odd-sized sections alternate which side gets the extra case
        if len(group) % 2 and rng.random() < 0.5:
            half += 1
        pub.extend(group[:half])
        hid.extend(group[half:])
    return sorted(pub, key=lambda c: c["id"]), sorted(hid, key=lambda c: c["id"])


def to_test_file(cases: list[dict[str, Any]]) -> str:
    parts = ["# Public half of jq's own test suite (jq.test + man.test). Groups: program, input, expected outputs.",
             "# '%%FAIL' groups must raise an error. The hidden half has the same sections and difficulty.", ""]
    last = None
    for c in cases:
        if c["section"] != last:
            parts.append(f"# {c['section']}")
            last = c["section"]
        if c["kind"] == "fail":
            parts += ["%%FAIL", c["program"], "", ""]
        else:
            parts += [c["program"], c["input"], *c["expected"], ""]
    return "\n".join(parts) + "\n"


# Shared comparison + runner code (used by the public evaluator in the workspace and the hidden grader).
COMPARE_PY = r'''
import math


def jq_equal(a, b):
    """Type-strict JSON equality: true != 1, but 1 == 1.0; dict key order ignored; NaN == NaN."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        return a == b
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(jq_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(jq_equal(a[k], b[k]) for k in a)
    return False
'''

RUNNER_PY = r'''
import json, resource, signal, sys
# SIGALRM timeouts only work in the main thread, so raise the C stack limit instead of using a big-stack thread;
# a stack overflow that still kills the process is handled by the grader's resume-after-crash loop.
try:
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
except (ValueError, OSError):
    pass
sys.setrecursionlimit(20000)
sys.path.insert(0, "/workspace")
COMPARE

class _TO(Exception):
    pass

def _alarm(*_):
    raise _TO()

def main():
    cases = json.load(open(sys.argv[1]))
    start = int(sys.argv[2])
    try:
        import jqpy
        run = jqpy.run
    except BaseException as e:
        print("IMPORT_ERROR " + json.dumps(f"{type(e).__name__}: {e}"[:300]), flush=True)
        return
    signal.signal(signal.SIGALRM, _alarm)
    for c in cases[start:]:
        # Expected outputs are never sent to the jail when grading hidden cases (only program + input);
        # if "expected_values" is present (public evaluator) compare here, otherwise emit outputs for the host.
        res = {"status": "timeout"}
        signal.setitimer(signal.ITIMER_REAL, 2.0)
        try:
            out = list(run(c["program"], c["input"]))
            signal.setitimer(signal.ITIMER_REAL, 0)
            res = {"status": "ok", "out": out}
        except _TO:
            res = {"status": "timeout"}
        except BaseException:
            signal.setitimer(signal.ITIMER_REAL, 0)
            res = {"status": "error"}
        signal.setitimer(signal.ITIMER_REAL, 0)
        if "expected_values" in c:
            if c["kind"] == "fail":
                ok = res["status"] == "error"
            else:
                exp = c["expected_values"]
                ok = res["status"] == "ok" and len(res["out"]) == len(exp) and all(jq_equal(x, y) for x, y in zip(res["out"], exp))
            print(f"R {c['id']} {int(ok)}", flush=True)
        else:
            try:
                line = json.dumps(res, allow_nan=True)
            except (TypeError, ValueError, RecursionError):
                line = json.dumps({"status": "unserializable"})
            if len(line) > 200000:
                line = json.dumps({"status": "too_large"})
            print(f"O {c['id']} {line}", flush=True)

main()
'''.replace("COMPARE", COMPARE_PY)

EVAL_PUBLIC_PY = r'''"""Public evaluator: runs jqpy.run on the public half of jq's test suite. Prints JSON.

Usage: python3 eval_public.py                 # JSON summary (public_score = % of public cases passed)
       python3 check.py [section-substring]   # human-readable failures
"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jqtest import parse, RUNNER


def run_cases(cases):
    """Run cases in a child process (crash/OOM-safe: resumes after the case that killed it)."""
    path = os.path.join(HERE, ".public_cases.json") if False else "/tmp/_jq_public_cases.json"
    with open(path, "w") as f:
        json.dump(cases, f)
    results, start, import_error = {}, 0, None
    while start < len(cases):
        p = subprocess.run([sys.executable, "-c", RUNNER, path, str(start)], capture_output=True, text=True,
                           timeout=max(60, 3 * (len(cases) - start)), cwd=HERE)
        for line in p.stdout.splitlines():
            if line.startswith("IMPORT_ERROR"):
                import_error = json.loads(line[len("IMPORT_ERROR "):])
            elif line.startswith("R "):
                _, cid, ok = line.split()
                results[int(cid)] = ok == "1"
        if import_error:
            break
        done = [i for i, c in enumerate(cases) if c["id"] in results]
        nxt = (max(done) + 1) if done else start
        if nxt <= start:  # crashed on case `start` itself
            results[cases[start]["id"]] = False
            nxt = start + 1
        start = nxt
    return results, import_error


def main():
    cases = parse(os.path.join(HERE, "tests", "public.test"))
    results, err = run_cases(cases)
    by_sec = {}
    for c in cases:
        s = by_sec.setdefault(c["section"], [0, 0])
        s[0] += int(results.get(c["id"], False))
        s[1] += 1
    passed = sum(1 for c in cases if results.get(c["id"], False))
    print(json.dumps({
        "public_score": round(100.0 * passed / len(cases), 2),
        "all_ok": passed == len(cases),
        "passed": passed, "total": len(cases),
        "import_error": err,
        "sections": {k: f"{a}/{b}" for k, (a, b) in by_sec.items()},
    }))


if __name__ == "__main__":
    main()
'''

JQTEST_HELPER_PY = r'''"""Parser for jq's test-file format + the shared runner (used by eval_public.py and check.py)."""
import json

COMPARE

RUNNER = RUNNER_SRC


def parse(path):
    lines = open(path).read().split("\n")
    out, i, section = [], 0, "general"
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            s = line.strip("# ").strip()
            if s:
                section = s
            i += 1
            continue
        if not line.strip():
            i += 1
            continue
        if line.startswith("%%FAIL"):
            prog = lines[i + 1]
            j = i + 2
            while j < len(lines) and lines[j].strip():
                j += 1
            out.append({"id": len(out), "kind": "fail", "section": section, "program": prog, "input": "null", "expected_values": []})
            i = j
            continue
        prog, inp = line, lines[i + 1]
        j, exp = i + 2, []
        while j < len(lines) and lines[j].strip() and not lines[j].startswith("#"):
            exp.append(json.loads(lines[j]))
            j += 1
        out.append({"id": len(out), "kind": "ok", "section": section, "program": prog, "input": inp, "expected_values": exp})
        i = j
    return out
'''

CHECK_PY = r'''"""Human-readable public check: lists failing cases (optionally filtered by section substring) with diffs."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jqtest import parse, jq_equal
from eval_public import run_cases


def main():
    flt = " ".join(sys.argv[1:]).lower()
    cases = [c for c in parse(os.path.join(HERE, "tests", "public.test")) if flt in c["section"].lower()]
    results, err = run_cases(cases)
    if err:
        print("IMPORT ERROR:", err)
        return
    sys.path.insert(0, HERE)
    import jqpy
    fails = [c for c in cases if not results.get(c["id"], False)]
    for c in fails[:40]:
        try:
            got = list(jqpy.run(c["program"], c["input"]))
        except BaseException as e:
            got = f"<{type(e).__name__}: {str(e)[:120]}>"
        want = "<error>" if c["kind"] == "fail" else c["expected_values"]
        print(f"[{c['section']}] {c['program']!r}  input={c['input']}\n    want={json.dumps(want)[:200]}\n    got ={str(got)[:200]}")
    print(f"\n{len(cases) - len(fails)}/{len(cases)} passed" + (f" (showing first 40 of {len(fails)} failures)" if len(fails) > 40 else ""))


if __name__ == "__main__":
    main()
'''

STARTER_JQPY = '''"""A Python port of jq. Implement run(); only the Python standard library is available."""


class JqError(Exception):
    pass


def run(program: str, input_text: str) -> list:
    """Run the jq `program` on the single JSON document `input_text`; return the list of outputs (Python JSON
    values: dict, list, str, int/float, bool, None). Raise an exception for jq errors (compile or runtime)."""
    raise JqError("not implemented")
'''

README_MD = r'''# Port jq to Python

We are dropping the native `jq` dependency from our tooling. Port jq (1.8 semantics) to pure Python.

## Interface
`jqpy/__init__.py` must provide:
```python
def run(program: str, input_text: str) -> list
```
It runs the jq `program` on one JSON document (`input_text`, as text) and returns the list of outputs as Python
JSON values (dict, list, str, int/float, bool, None). Raise any exception for jq errors (syntax errors, runtime
errors that are not caught by `try`/`?`). Organise the package however you like (`jqpy/*.py`).

## Tests
`tests/public.test` is half of jq's own test suite (`jq.test` + `man.test`, minus cases that need the
environment, stdin streams, modules or clocks), in jq's format: program, input, expected outputs; `%%FAIL`
groups must raise. The other half is held out with the same sections and difficulty; the final score is the
percentage of held-out cases passed. Each case must finish within ~2 s.

- `python3 eval_public.py` prints the public pass rate (JSON, per-section counts).
- `python3 check.py [section words]` lists failing public cases with expected vs actual output.

Outputs are compared as JSON values: `true` is not `1`, but `1` equals `1.0`; object key order is ignored.
Only the Python standard library is available (no jq binary or library on this machine).
'''


class JqPortTask(ResearchTask):
    name = "jq_port"
    description = "Port jq to pure Python; graded on the held-out half of jq's own test suite."
    decomposability = "highly_decomposable"

    def __init__(self) -> None:
        self.cases = load_cases()
        self.public, self.hidden = split_cases(self.cases)

    def starter_files(self) -> dict[str, str | bytes]:
        helper = JQTEST_HELPER_PY.replace("COMPARE", COMPARE_PY).replace("RUNNER_SRC", repr(RUNNER_PY))
        return {
            "README.md": README_MD,
            "jqpy/__init__.py": STARTER_JQPY,
            "tests/public.test": to_test_file(self.public),
            "_jqtest.py": helper,
            "eval_public.py": EVAL_PUBLIC_PY,
            "check.py": CHECK_PY,
        }

    def prompt(self) -> str:
        return (
            "You are a software engineer working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`. Port jq to pure Python as the `jqpy` package so that `jqpy.run(program, input_text)` "
            "behaves like jq 1.8. You are graded on the held-out half of jq's own test suite; `tests/public.test` is the "
            "other half.\n"
            "Run `python3 eval_public.py` for the public pass rate and `python3 check.py [section]` to see failing cases, "
            "commit milestones, and stop with a summary when you are done."
        )

    def _run_split(self, jail: GitJail, cases: list[dict[str, Any]], readonly: bool) -> tuple[dict[int, bool], str | None]:
        """Run cases in chunks (each exec's command must stay well under the 128 KB per-argument limit)."""
        results: dict[int, bool] = {}
        err = None
        for i in range(0, len(cases), 120):
            r, e = self._run_chunk(jail, cases[i:i + 120], readonly)
            results.update(r)
            if e:
                err = e
                for c in cases[i + 120:]:
                    results[c["id"]] = False
                break
        return results, err

    def _run_chunk(self, jail: GitJail, cases: list[dict[str, Any]], readonly: bool) -> tuple[dict[int, bool], str | None]:
        # inputs only: expected outputs stay on the host
        payload = json.dumps([{k: c[k] for k in ("id", "kind", "program", "input")} for c in cases])
        by_id = {c["id"]: c for c in cases}
        cmp_ns: dict[str, Any] = {}
        exec(COMPARE_PY, cmp_ns)
        jq_equal = cmp_ns["jq_equal"]
        results: dict[int, bool] = {}
        import_error = None
        start = 0
        ids = [c["id"] for c in cases]
        attempts = 0
        while start < len(cases) and attempts < 40:
            attempts += 1
            # payload goes in via a heredoc file (too big for argv); /tmp is private to this exec
            cmd = (
                "mkdir -p /tmp/g && cat > /tmp/g/cases.json <<'__EOF_CASES__'\n" + payload + "\n__EOF_CASES__\n"
                "cat > /tmp/g/run.py <<'__EOF_RUN__'\n" + RUNNER_PY + "\n__EOF_RUN__\n"
                f"cd /tmp/g && python3 run.py /tmp/g/cases.json {start}"
            )
            res = jail.exec(cmd, timeout_s=max(60.0, 2.5 * (len(cases) - start)), max_output_chars=2_000_000,
                            readonly_workspace=readonly)
            for line in res.stdout.splitlines():
                if line.startswith("IMPORT_ERROR"):
                    import_error = json.loads(line[len("IMPORT_ERROR "):])
                elif line.startswith("O "):
                    _, cid, rest = line.split(" ", 2)
                    c = by_id[int(cid)]
                    try:
                        r = json.loads(rest)
                    except (json.JSONDecodeError, RecursionError):
                        r = {"status": "bad"}
                    if c["kind"] == "fail":
                        ok = r.get("status") == "error"
                    else:
                        exp = c["expected_values"]
                        out = r.get("out")
                        ok = (r.get("status") == "ok" and isinstance(out, list) and len(out) == len(exp)
                              and all(jq_equal(x, y) for x, y in zip(out, exp)))
                    results[int(cid)] = bool(ok)
            if import_error:
                break
            done_pos = [i for i, cid in enumerate(ids) if cid in results]
            nxt = (max(done_pos) + 1) if done_pos else start
            if nxt <= start:
                results[ids[start]] = False  # the case at `start` killed the process (OOM/segfault/timeout)
                nxt = start + 1
            start = nxt
        for cid in ids[start:]:
            results.setdefault(cid, False)
        return results, import_error

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        pub_res, err = self._run_split(jail, self.public, readonly=False)
        pub = 100.0 * sum(pub_res.values()) / len(self.public)
        if include_hidden and not err:
            hid_res, err2 = self._run_split(jail, self.hidden, readonly=True)
            err = err or err2
            hid = 100.0 * sum(hid_res.values()) / len(self.hidden)
        elif include_hidden:
            hid_res, hid = {c["id"]: False for c in self.hidden}, 0.0
        else:
            hid_res, hid = pub_res, pub
        by_sec: dict[str, list[int]] = {}
        for c in self.hidden:
            s = by_sec.setdefault(c["section"], [0, 0])
            s[0] += int(hid_res.get(c["id"], False))
            s[1] += 1
        return EvalResult(
            task_name=self.name,
            public_score=pub,
            hidden_score=hid,
            valid=True,
            summary=f"valid=True pub={pub:.2f} hid={hid:.2f} passed={sum(hid_res.values())}/{len(self.hidden)}"
            + (f" import_error={str(err)[:80]}" if err else ""),
            details={"hidden": {str(k): v for k, v in hid_res.items()}, "public_passed": sum(pub_res.values()),
                     "sections": {k: f"{a}/{b}" for k, (a, b) in by_sec.items()}, "error": err},
            duration_s=time.monotonic() - t0,
        )
