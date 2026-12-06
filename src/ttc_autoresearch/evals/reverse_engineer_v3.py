"""Task 5c: reverse_engineer v3 -- v2 items and seeds, standard harness interface, one file per function.

Why v3 (2026-12-05): the multi-agent harness hard-wires `python3 eval_public.py` (system prompt, subagent reports,
board artifact verification, restarts) and adopts subagent work by whole-file copy. v2 had neither eval_public.py
nor per-function files, so swarm artifacts would all verify as 0.0 and adopting one subagent's solution.py would
erase another's. v3 fixes both; items, seeds and scoring are identical to v2.
"""

from __future__ import annotations

from ttc_autoresearch.evals.reverse_engineer_v2 import ITEMS2, ReverseEngineerV2Task

EVAL_PUBLIC_PY = r'''"""Public evaluator: chance-corrected score of solutions/*.py on the logged traces. Prints JSON.

Per function: accuracy = exact-match rate on the logged traces; trivial = best rate of always returning the
most common logged output or returning the input unchanged; credit = max(0, (accuracy - trivial) / (1 - trivial)).
public_score = 100 * mean credit. The official grader applies the same formula to 400 fresh hidden inputs.
"""
import importlib.util, json, os, signal, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "solutions"))


class _TO(Exception):
    pass


def _alarm(*_):
    raise _TO()


def norm(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (list, tuple)):
        return [norm(x) for x in v]
    if hasattr(v, "item"):
        return norm(v.item())
    if hasattr(v, "tolist"):
        return norm(v.tolist())
    return v


def load(name):
    try:
        sp = importlib.util.spec_from_file_location(f"sol_{name}", os.path.join(ROOT, "solutions", f"{name}.py"))
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        return getattr(m, name, None), None
    except BaseException as e:
        return None, f"{type(e).__name__}: {e}"


def evaluate(name):
    rows = json.load(open(os.path.join(ROOT, "traces", f"{name}.json")))
    counts = {}
    for _, o in rows:
        k = json.dumps(o)
        counts[k] = counts.get(k, 0) + 1
    mode = max(counts, key=counts.get)
    trivial = max(sum(json.dumps(o) == mode for _, o in rows), sum(o == x for x, o in rows)) / len(rows)
    fn, err = load(name)
    ok, first_bad = 0, None
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, 2.0)
    try:
        for xs, want in rows:
            try:
                got = norm(fn(list(xs))) if fn else None
            except _TO:
                raise
            except Exception as e:
                err = err or f"{type(e).__name__}: {e}"
                got = None
            if got == want:
                ok += 1
            elif first_bad is None:
                first_bad = (xs, want, got)
        signal.setitimer(signal.ITIMER_REAL, 0)
    except _TO:
        ok, err = 0, "timeout (> 2 s for the logged calls)"
    acc = ok / len(rows)
    credit = max(0.0, (acc - trivial) / (1.0 - trivial))
    return {"name": name, "accuracy": round(acc, 4), "trivial": round(trivial, 4), "credit": round(credit, 4),
            "first_mismatch": first_bad, "error": err}


def names():
    return sorted(f[:-5] for f in os.listdir(os.path.join(ROOT, "traces")) if f.endswith(".json"))


def main():
    res = [evaluate(n) for n in names()]
    print(json.dumps({
        "public_score": round(100 * sum(r["credit"] for r in res) / len(res), 2),
        "all_ok": all(r["accuracy"] == 1.0 for r in res),
        "solved": sum(1 for r in res if r["accuracy"] == 1.0),
        "items": {r["name"]: r["credit"] for r in res},
    }))


if __name__ == "__main__":
    main()
'''

CHECK3_PY = r'''"""Human-readable checker: per-function exact-match rate and credit on the logged traces.

Usage: python3 check.py            # all functions + public score
       python3 check.py g03 g11    # details (first mismatch) for selected functions
"""
import sys
from eval_public import evaluate, names


def main():
    only = sys.argv[1:]
    res = [evaluate(n) for n in (only or names())]
    for r in res:
        line = f"{r['name']}: match {100*r['accuracy']:5.1f}%  credit {r['credit']:.3f}"
        if r["first_mismatch"] and (only or r["accuracy"] > 0):
            xs, want, got = r["first_mismatch"]
            line += f"   first mismatch: in={xs} want={want} got={got}"
        if r["error"] and (only or r["accuracy"] == 0):
            line += f"   ({r['error'][:120]})"
        print(line)
    if not only:
        print(f"PUBLIC SCORE: {100 * sum(r['credit'] for r in res) / len(res):.2f}   "
              f"(exactly matched: {sum(1 for r in res if r['accuracy'] == 1.0)}/{len(res)})")


if __name__ == "__main__":
    main()
'''

README3_MD = r'''# Legacy Function Recovery

We are retiring an old service. Its source code is lost, but production logging captured input/output traces
for {N} of its internal functions (`{FIRST}` .. `{LAST}`). Each function takes a list of small non-negative
integers and returns either an integer or a list of integers. The functions are deterministic and pure.

`traces/<name>.json` holds 120 logged calls per function as `[[input_list, output], ...]`.

## Your job
Re-implement each function in its own file: `solutions/<name>.py` must define `def <name>(xs): ...`.
(Files may import shared helpers you put in `solutions/`.)

## Scoring
- Each function is graded on **400 fresh inputs** drawn from the same input distribution as its trace
  (same value range, same length range), but never seen in the logs.
- Per-function accuracy = fraction of fresh inputs answered exactly. It is chance-corrected against trivial
  strategies (always returning the most common logged output, returning the input unchanged):
  credit = (accuracy - trivial) / (1 - trivial), floored at 0. Final score = mean credit over the {N} functions x 100.
- Looking up logged inputs earns essentially nothing on fresh inputs: you need the actual rule.
- A function that raises, returns the wrong type, or takes more than ~2 s for its 400 calls scores 0.
- Functions vary a lot in difficulty. Partial credit is real: a rule that is right on most inputs still scores.
- `python3 eval_public.py` prints the public score (same formula on the logged traces) as JSON;
  `python3 check.py` prints a per-function table, `python3 check.py {FIRST} {SECOND}` shows first mismatches.
- Only the Python standard library is guaranteed.
'''


class ReverseEngineerV3Task(ReverseEngineerV2Task):
    name = "reverse_engineer_v3"
    description = "Recover 24 undocumented deterministic functions (one file each) from logged I/O traces; standard eval_public.py."
    decomposability = "highly_decomposable"
    items = ITEMS2
    layout = "per_file"
    public_seed = 4321  # same traces as v2
    hidden_seed = 56789

    def starter_files(self) -> dict[str, str | bytes]:
        files = super().starter_files()
        files.pop("solution.py")
        names = list(self.items)
        files["README.md"] = (README3_MD.replace("{N}", str(len(names))).replace("{FIRST}", names[0])
                              .replace("{SECOND}", names[1]).replace("{LAST}", names[-1]))
        files["check.py"] = CHECK3_PY
        files["eval_public.py"] = EVAL_PUBLIC_PY
        for n in names:
            files[f"solutions/{n}.py"] = f"def {n}(xs):\n    raise NotImplementedError\n"
        return files

    def work_items(self) -> list[tuple[str, str]]:
        return [(n, f"`{n}`: `solutions/{n}.py` (traces in `traces/{n}.json`; `python3 check.py {n}`)") for n in self.items]

    def prompt(self) -> str:
        names = list(self.items)
        return (
            "You are a software engineer working inside an offline git repository at `/workspace`.\n"
            f"Read `README.md`. The source of {len(names)} legacy functions is lost; `traces/` holds logged input/output "
            "calls for each.\n"
            "Re-implement every function in `solutions/<name>.py` so it matches the original behaviour on fresh inputs "
            "(the hidden grader uses 400 unseen inputs per function from the same distribution).\n"
            f"Run `python3 eval_public.py` for the public score, `python3 check.py` for a per-function table "
            f"(`python3 check.py {names[0]} {names[1]}` for mismatches), commit milestones, and stop with a summary when you are done."
        )
