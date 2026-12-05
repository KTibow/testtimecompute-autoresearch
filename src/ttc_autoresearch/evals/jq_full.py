"""Task 10: Port the whole jq 1.8 CLI to Python (filters, options, I/O modes, modules, exit codes, exact output).

jq_port (filter language only, JSON-value comparison) plateaued at 90-93% for single agents. jq_full is the realistic
full job: `jq` as people run it. Cases (scripts/prepare_jq_full.py) cross every program in jq.test + man.test with
output options (pretty/indent/tab/-c/-r/-j/-a/-S/--seq/--raw-output0), input modes (multi-document, -s, -n, -R,
--stream, files), named/positional args, modules (-L, import/include, data imports, modulemeta), env, dates, errors
and exit codes. Expected = exact stdout bytes + exit code from the official jq 1.8.1 binary (deterministic cases only).
Hidden cases carry only argv/stdin/env/files into the jail; the host compares.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

DATA = Path(__file__).parent / "data" / "jq_full"

RUNNER_PY = r'''
import io, json, os, resource, signal, sys
try:
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
except (ValueError, OSError):
    pass
sys.setrecursionlimit(20000)
sys.path.insert(0, "/workspace")

class _TO(Exception):
    pass

def _alarm(*_):
    raise _TO()

def main():
    cases = json.load(open(sys.argv[1]))
    start = int(sys.argv[2])
    real_out = sys.stdout
    try:
        import jqpy
        entry = jqpy.main
    except BaseException as e:
        real_out.write("IMPORT_ERROR " + json.dumps(f"{type(e).__name__}: {e}"[:300]) + "\n")
        real_out.flush()
        return
    signal.signal(signal.SIGALRM, _alarm)
    base = os.getcwd()
    for c in cases[start:]:
        wd = os.path.join(base, f"case{c['id']}")
        os.makedirs(wd, exist_ok=True)
        for rel, text in (c.get("files") or {}).items():
            p = os.path.join(wd, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as fh:
                fh.write(text)
        os.chdir(wd)
        res = {"status": "error"}
        sys.stdout, sys.stderr = io.StringIO(), io.StringIO()   # anything printed is ignored; only the return counts
        signal.setitimer(signal.ITIMER_REAL, 3.0)
        try:
            out, code = entry(list(c["argv"]), c["stdin"], dict(c["env"]))
            signal.setitimer(signal.ITIMER_REAL, 0)
            res = {"status": "ok", "stdout": out if isinstance(out, str) else None, "exit": int(code)}
        except _TO:
            res = {"status": "timeout"}
        except SystemExit as e:
            signal.setitimer(signal.ITIMER_REAL, 0)
            res = {"status": "system_exit"}
        except BaseException:
            signal.setitimer(signal.ITIMER_REAL, 0)
            res = {"status": "exception"}
        signal.setitimer(signal.ITIMER_REAL, 0)
        sys.stdout, sys.stderr = real_out, sys.__stderr__
        os.chdir(base)
        if "expected_stdout" in c:   # public evaluator
            ok = res.get("status") == "ok" and res.get("stdout") == c["expected_stdout"] and res.get("exit") == c["expected_exit"]
            real_out.write(f"R {c['id']} {int(ok)}\n")
        else:
            line = json.dumps(res)
            if len(line) > 200000:
                line = json.dumps({"status": "too_large"})
            real_out.write(f"O {c['id']} {line}\n")
        real_out.flush()

main()
'''

BASE_ENV = {"TZ": "UTC", "LANG": "C.UTF-8", "HOME": "/home/user", "USER": "user", "JQ_COLORS": ""}


def load_cases() -> list[dict[str, Any]]:
    cases = json.loads(gzip.decompress((DATA / "cases.json.gz").read_bytes()))
    out = []
    for c in cases:
        if c["expected_exit"] < 0:
            continue  # jq 1.8.1 itself crashed (assertion failure): not behaviour to replicate
        if len(c["expected_stdout"]) > 150_000:
            continue  # beyond the runner's per-case output cap (deep-nesting stress outputs)
        c = dict(c)
        c["env"] = dict(BASE_ENV)
        c.setdefault("files", {})
        out.append(c)
    return out


def _payload(cases: list[dict], with_expected: bool) -> list[dict]:
    keys = ["id", "argv", "stdin", "env", "files"] + (["expected_stdout", "expected_exit"] if with_expected else [])
    return [{k: c[k] for k in keys} for c in cases]


EVAL_PUBLIC_PY = r'''"""Public evaluator: runs jqpy.main on tests/public_cases.json; prints JSON (exact stdout + exit code)."""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jqfull import RUNNER


def run_cases(cases):
    results, start = {}, 0
    ids = [c["id"] for c in cases]
    err = None
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "cases.json")
        json.dump(cases, open(path, "w"))
        while start < len(cases):
            p = subprocess.run([sys.executable, "-c", RUNNER, path, str(start)], capture_output=True, text=True,
                               timeout=max(60, 4 * (len(cases) - start)), cwd=td)
            for line in p.stdout.splitlines():
                if line.startswith("IMPORT_ERROR"):
                    err = json.loads(line[len("IMPORT_ERROR "):])
                elif line.startswith("R "):
                    _, cid, ok = line.split()
                    results[int(cid)] = ok == "1"
            if err:
                break
            done = [i for i, cid in enumerate(ids) if cid in results]
            nxt = (max(done) + 1) if done else start
            if nxt <= start:
                results[ids[start]] = False
                nxt = start + 1
            start = nxt
    return results, err


def main():
    cases = json.load(open(os.path.join(HERE, "tests", "public_cases.json")))
    res, err = run_cases(cases)
    fam = {}
    for c in cases:
        f = fam.setdefault(c["family"], [0, 0])
        f[0] += int(res.get(c["id"], False))
        f[1] += 1
    passed = sum(1 for c in cases if res.get(c["id"], False))
    print(json.dumps({"public_score": round(100.0 * passed / len(cases), 2), "all_ok": passed == len(cases),
                      "passed": passed, "total": len(cases), "import_error": err,
                      "families": {k: f"{a}/{b}" for k, (a, b) in fam.items()}}))


if __name__ == "__main__":
    main()
'''

CHECK_PY = r'''"""Human-readable public check: failing cases (optionally filtered by family/section words) with diffs.

Usage: python3 check.py [words...]     e.g. python3 check.py cli    python3 check.py output_opts
"""
import io, json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_public import run_cases


def main():
    flt = " ".join(sys.argv[1:]).lower()
    cases = [c for c in json.load(open(os.path.join(HERE, "tests", "public_cases.json")))
             if flt in (c["family"] + " " + c["section"]).lower()]
    res, err = run_cases(cases)
    if err:
        print("IMPORT ERROR:", err)
        return
    import jqpy
    fails = [c for c in cases if not res.get(c["id"], False)]
    for c in fails[:20]:
        with tempfile.TemporaryDirectory() as td:
            for rel, text in c["files"].items():
                p = os.path.join(td, rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                open(p, "w").write(text)
            cwd = os.getcwd()
            os.chdir(td)
            so, se = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = io.StringIO(), io.StringIO()
            try:
                got = jqpy.main(list(c["argv"]), c["stdin"], dict(c["env"]))
            except BaseException as e:
                got = f"<{type(e).__name__}: {e}>"
            finally:
                sys.stdout, sys.stderr = so, se
                os.chdir(cwd)
        print(f"--- [{c['family']}] jq {' '.join(json.dumps(a) for a in c['argv'])}   stdin={c['stdin'][:80]!r}")
        print(f"want: exit={c['expected_exit']} stdout={c['expected_stdout'][:300]!r}")
        print(f"got:  {str(got)[:300]!r}")
    print(f"\n{len(cases) - len(fails)}/{len(cases)} passed" + (f" (first 20 of {len(fails)} failures)" if len(fails) > 20 else ""))


if __name__ == "__main__":
    main()
'''

STARTER = '''"""A Python port of the jq 1.8 command-line tool. Only the Python standard library is available."""


def main(argv: list[str], stdin_text: str, env: dict[str, str]) -> tuple[str, int]:
    """Behave exactly like running `jq *argv` with the given stdin and environment, in the current directory.
    Return (stdout_text, exit_code). Do not print; stderr content is not graded."""
    return "", 2
'''

JQ_SCRIPT = '''#!/usr/bin/env python3
"""Convenience wrapper so you can try your port like the real CLI: ./bin/jq -c '.a' <<< '{"a":1}'"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jqpy
out, code = jqpy.main(sys.argv[1:], sys.stdin.read() if not sys.stdin.isatty() else "", dict(os.environ))
sys.stdout.write(out)
sys.exit(code)
'''

README_MD = r'''# Port the jq CLI to Python

We are removing the native `jq` binary from our images and need a drop-in pure-Python replacement for the jq 1.8
command-line tool: same filters, same options, same exact output bytes, same exit codes.

## Interface
`jqpy/__init__.py` must provide
```python
def main(argv: list[str], stdin_text: str, env: dict[str, str]) -> tuple[str, int]
```
which behaves like running `jq *argv` with that stdin and environment in the current working directory (files named
in argv, `-L` module directories, `--rawfile`/`--slurpfile` paths are relative to it) and returns
`(stdout_text, exit_code)`. stderr is not graded; do not print. `bin/jq` is a small wrapper for manual testing.

## Tests
`tests/public_cases.json` holds half of our conformance cases (argv, stdin, env, files, expected stdout and exit code),
generated by running the official jq 1.8.1 binary. They cover the whole filter language (jq's own test suite), output
formatting (pretty-printing, `--indent`, `--tab`, `-c`, `-r`, `-j`, `-a`, `-S`, `--seq`, `--raw-output0`), input
modes (several JSON documents, `-s`, `-n`, `-R`, `--stream`, input files, invalid input), `--arg`/`--argjson`/`--args`/
`--jsonargs`/`--rawfile`/`--slurpfile`, modules (`-L`, `import`, `include`, data imports, `modulemeta`), `$ENV`,
`input`/`inputs`, dates, `halt`/`halt_error`, `-e`, and error exit codes. The held-out half has the same families; the
score is the percentage of held-out cases whose stdout matches exactly and whose exit code matches. Each case must
finish within ~3 s.

- `python3 eval_public.py` prints the public pass rate (JSON, per family).
- `python3 check.py [words]` shows failing public cases with expected vs actual output.

Only the Python standard library is available (there is no jq binary or library on this machine).
'''


class JqFullTask(ResearchTask):
    name = "jq_full"
    description = "Port the whole jq 1.8 CLI to Python; exact stdout + exit code on held-out cases from the real jq."
    decomposability = "highly_decomposable"

    def __init__(self) -> None:
        self.cases = load_cases()
        self.public = [c for c in self.cases if c["split"] == "public"]
        self.hidden = [c for c in self.cases if c["split"] == "hidden"]

    def starter_files(self) -> dict[str, str | bytes]:
        return {
            "README.md": README_MD,
            "jqpy/__init__.py": STARTER,
            "bin/jq": JQ_SCRIPT,
            "tests/public_cases.json": json.dumps(
                [{**c, "env": c["env"]} for c in self.public], indent=0, ensure_ascii=False),
            "_jqfull.py": f'"""Shared runner for eval_public.py / check.py."""\nRUNNER = {RUNNER_PY!r}\n',
            "eval_public.py": EVAL_PUBLIC_PY,
            "check.py": CHECK_PY,
        }

    def prompt(self) -> str:
        return (
            "You are a software engineer working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`. Port the jq 1.8 command-line tool to pure Python as `jqpy.main(argv, stdin_text, env)` "
            "returning `(stdout, exit_code)` exactly like the real `jq`. You are graded on held-out conformance cases "
            "generated from the official binary; `tests/public_cases.json` holds the other half.\n"
            "Run `python3 eval_public.py` for the public pass rate and `python3 check.py [words]` to see failing cases, "
            "commit milestones, and stop with a summary when you are done."
        )

    def _run_chunk(self, jail: GitJail, cases: list[dict], readonly: bool) -> tuple[dict[int, bool], str | None]:
        payload = json.dumps(_payload(cases, with_expected=False))
        by_id = {c["id"]: c for c in cases}
        results: dict[int, bool] = {}
        err = None
        ids = [c["id"] for c in cases]
        start, attempts = 0, 0
        while start < len(cases) and attempts < 40:
            attempts += 1
            cmd = ("mkdir -p /tmp/g && cat > /tmp/g/cases.json && "
                   "cat > /tmp/g/run.py <<'__EOF_RUN__'\n" + RUNNER_PY + "\n__EOF_RUN__\n"
                   f"cd /tmp/g && python3 run.py /tmp/g/cases.json {start}")
            res = jail.exec(cmd, timeout_s=max(60.0, 3.5 * (len(cases) - start)), max_output_chars=50_000_000,
                            readonly_workspace=readonly, stdin_text=payload)
            for line in res.stdout.splitlines():
                if line.startswith("IMPORT_ERROR"):
                    err = json.loads(line[len("IMPORT_ERROR "):])
                elif line.startswith("O "):
                    _, cid, rest = line.split(" ", 2)
                    c = by_id[int(cid)]
                    try:
                        r = json.loads(rest)
                    except json.JSONDecodeError:
                        r = {}
                    results[int(cid)] = (r.get("status") == "ok" and r.get("stdout") == c["expected_stdout"]
                                         and r.get("exit") == c["expected_exit"])
            if err:
                break
            done = [i for i, cid in enumerate(ids) if cid in results]
            nxt = (max(done) + 1) if done else start
            if nxt <= start:
                results[ids[start]] = False
                nxt = start + 1
            start = nxt
        for cid in ids:
            results.setdefault(cid, False)
        return results, err

    def _run_split(self, jail: GitJail, cases: list[dict], readonly: bool) -> tuple[dict[int, bool], str | None]:
        results: dict[int, bool] = {}
        for i in range(0, len(cases), 400):
            r, e = self._run_chunk(jail, cases[i:i + 400], readonly)
            results.update(r)
            if e:
                for c in cases[i + 400:]:
                    results[c["id"]] = False
                return results, e
        return results, None

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        pub_res, err = self._run_split(jail, self.public, readonly=False)
        pub = 100.0 * sum(pub_res.values()) / len(self.public)
        if include_hidden and not err:
            hid_res, err2 = self._run_split(jail, self.hidden, readonly=True)
            err = err or err2
        elif include_hidden:
            hid_res = {c["id"]: False for c in self.hidden}
        else:
            hid_res = pub_res
        hid = 100.0 * sum(hid_res.values()) / len(hid_res)
        fam: dict[str, list[int]] = {}
        for c in self.hidden:
            f = fam.setdefault(c["family"], [0, 0])
            f[0] += int(hid_res.get(c["id"], False))
            f[1] += 1
        return EvalResult(
            task_name=self.name, public_score=pub, hidden_score=hid, valid=True,
            summary=f"valid=True pub={pub:.2f} hid={hid:.2f} passed={sum(hid_res.values())}/{len(hid_res)}"
            + (f" import_error={str(err)[:80]}" if err else ""),
            details={"hidden": {str(k): v for k, v in hid_res.items()}, "families": {k: f"{a}/{b}" for k, (a, b) in fam.items()},
                     "public_passed": sum(pub_res.values()), "error": err},
            duration_s=time.monotonic() - t0,
        )
