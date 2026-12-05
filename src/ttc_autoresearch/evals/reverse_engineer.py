"""Task 5: Reverse-engineer 28 undocumented legacy functions from logged I/O traces (portfolio task).

Design goals (see README "Wave 3: portfolio tasks"):
  * Many independent items -> run-level noise averages out (~1/sqrt(K)) while method effects add coherently.
  * Per-item partial credit (fraction of fresh hidden inputs answered exactly).
  * Graded difficulty tiers so more compute keeps buying points instead of saturating.
  * Hidden functions never enter the jail: the host generates hidden inputs + expected outputs, the jail only
    evaluates the agent's `solution.py` on the inputs, and the host compares.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from typing import Any, Callable

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

# ---------------------------------------------------------------------------------------------------------------
# Hidden legacy functions (host-side only). Every function takes a list[int] and returns an int or list[int].
# ---------------------------------------------------------------------------------------------------------------


def _f01(xs):  # alternating sum
    return sum(xs[0::2]) - sum(xs[1::2])


def _f02(xs):  # number of ascents
    return sum(1 for i in range(1, len(xs)) if xs[i] > xs[i - 1])


def _f03(xs):  # multiplicity of each element
    return [xs.count(x) for x in xs]


def _f04(xs):  # inclusive prefix xor
    out, acc = [], 0
    for x in xs:
        acc ^= x
        out.append(acc)
    return out


def _f05(xs):  # running max that resets on zero
    out, cur = [], 0
    for x in xs:
        cur = 0 if x == 0 else max(cur, x)
        out.append(cur)
    return out


def _f06(xs):  # longest strictly increasing contiguous run
    best = cur = 1
    for i in range(1, len(xs)):
        cur = cur + 1 if xs[i] > xs[i - 1] else 1
        best = max(best, cur)
    return best


def _f07(xs):  # stable sort by residue mod 5
    return sorted(xs, key=lambda x: x % 5)


def _f08(xs):  # distinct values occurring exactly twice
    return sum(1 for v in set(xs) if xs.count(v) == 2)


def _f09(xs):  # run-length encoding, flattened [v, c, v, c, ...]
    out = []
    for x in xs:
        if out and out[-2] == x:
            out[-1] += 1
        else:
            out += [x, 1]
    return out


def _f10(xs):  # rotate left by 1 + first element mod (length - 1)
    k = 1 + xs[0] % (len(xs) - 1)
    return xs[k:] + xs[:k]


def _f11(xs):  # sum of elements strictly above the mean
    n, s = len(xs), sum(xs)
    return sum(x for x in xs if x * n > s)


def _f12(xs):  # value-weighted histogram over sorted distinct values
    return [v * xs.count(v) for v in sorted(set(xs))]


def _f13(xs):  # smaller elements to the right
    return [sum(1 for y in xs[i + 1:] if y < x) for i, x in enumerate(xs)]


def _f14(xs):  # pairs i<j whose sum is divisible by 7
    n = len(xs)
    return sum(1 for i in range(n) for j in range(i + 1, n) if (xs[i] + xs[j]) % 7 == 0)


def _f15(xs):  # nodes reached from index 0 in the functional graph i -> xs[i] mod n
    n, seen, i = len(xs), set(), 0
    while i not in seen:
        seen.add(i)
        i = xs[i] % n
    return len(seen)


def _f16(xs):  # longest palindromic contiguous subarray
    n, best = len(xs), 0
    for i in range(n):
        for j in range(i, n):
            seg = xs[i:j + 1]
            if seg == seg[::-1]:
                best = max(best, j - i + 1)
    return best


def _f17(xs):  # sequential smoothing: x[i] += x[i-1] whenever x[i] < x[i-1] (uses updated values)
    out = list(xs)
    for i in range(1, len(out)):
        if out[i] < out[i - 1]:
            out[i] += out[i - 1]
    return out


def _f18(xs):  # weighted running checksum mod 17
    out, acc = [], 0
    for i, x in enumerate(xs):
        acc = (acc + (i + 1) * x) % 17
        out.append(acc)
    return out


def _f19(xs):  # parity-dependent sort, then drop adjacent duplicates
    s = sorted(xs, reverse=(len(xs) % 2 == 1))
    out = []
    for x in s:
        if not out or out[-1] != x:
            out.append(x)
    return out


def _f20(xs):  # base-21 little-endian value mod 1009
    v = 0
    for x in reversed(xs):
        v = (v * 21 + x) % 1009
    return v


def _f21(xs):  # Fibonacci-weighted sum mod 101
    a, b, s = 1, 1, 0
    for x in xs:
        s = (s + a * x) % 101
        a, b = b, a + b
    return s


def _f22(xs):  # 3-state transducer: emit (x + 7*s) mod 21, then s <- (s + x) mod 3
    s, out = 0, []
    for x in xs:
        out.append((x + 7 * s) % 21)
        s = (s + x) % 3
    return out


def _f23(xs):  # stack machine: even -> push; odd -> pop a, push (a*x) mod 23 (or push x if empty)
    st = []
    for x in xs:
        if x % 2 == 0:
            st.append(x)
        elif st:
            st.append((st.pop() * x) % 23)
        else:
            st.append(x)
    return st


def _f24(xs):  # elementary CA rule 110 on parity bits, zero boundary, 3 steps
    b = [x % 2 for x in xs]
    for _ in range(3):
        p = [0] + b + [0]
        b = [(110 >> (p[i] * 4 + p[i + 1] * 2 + p[i + 2])) & 1 for i in range(len(b))]
    return b


def _f25(xs):  # number of distinct subset sums (including the empty subset)
    sums = {0}
    for x in xs:
        sums |= {s + x for s in sums}
    return len(sums)


def _f26(xs):  # ways to cut the list into contiguous segments each with sum <= 20, mod 1000
    n = len(xs)
    dp = [1] + [0] * n
    for i in range(1, n + 1):
        s = 0
        for j in range(i - 1, -1, -1):
            s += xs[j]
            if s > 20:
                break
            dp[i] += dp[j]
    return dp[n] % 1000


def _f27(xs):  # gap to the next strictly greater element to the right (0 if none)
    out = []
    for i, x in enumerate(xs):
        d = 0
        for j in range(i + 1, len(xs)):
            if xs[j] > x:
                d = j - i
                break
        out.append(d)
    return out


def _f28(xs):  # Euclid division steps on (sum even idx + 1, sum odd idx + 1)
    a, b = sum(xs[0::2]) + 1, sum(xs[1::2]) + 1
    steps = 0
    while b:
        a, b = b, a % b
        steps += 1
    return steps


# name -> (function, value_max, len_min, len_max, tier)
ITEMS: dict[str, tuple[Callable[[list[int]], Any], int, int, int, int]] = {
    "f01": (_f01, 20, 3, 12, 1),
    "f02": (_f02, 20, 4, 16, 1),
    "f03": (_f03, 6, 3, 12, 1),
    "f04": (_f04, 31, 3, 10, 1),
    "f05": (_f05, 9, 4, 12, 2),
    "f06": (_f06, 9, 4, 16, 2),
    "f07": (_f07, 20, 4, 10, 2),
    "f08": (_f08, 7, 4, 16, 2),
    "f09": (_f09, 3, 4, 12, 2),
    "f10": (_f10, 20, 3, 10, 2),
    "f11": (_f11, 20, 3, 10, 2),
    "f12": (_f12, 9, 3, 12, 2),
    "f13": (_f13, 20, 3, 10, 3),
    "f14": (_f14, 20, 4, 14, 3),
    "f15": (_f15, 30, 4, 16, 3),
    "f16": (_f16, 3, 4, 14, 3),
    "f17": (_f17, 20, 4, 10, 3),
    "f18": (_f18, 20, 3, 10, 3),
    "f19": (_f19, 9, 3, 10, 3),
    "f20": (_f20, 20, 2, 8, 4),
    "f21": (_f21, 20, 3, 10, 4),
    "f22": (_f22, 20, 4, 10, 4),
    "f23": (_f23, 20, 4, 10, 4),
    "f24": (_f24, 20, 3, 12, 4),
    "f25": (_f25, 20, 3, 10, 4),
    "f26": (_f26, 12, 3, 10, 4),
    "f27": (_f27, 9, 3, 10, 3),
    "f28": (_f28, 40, 3, 12, 4),
}

N_PUBLIC = 120
N_HIDDEN = 400
PUBLIC_SEED = 1234
HIDDEN_SEED = 98765


def _gen_inputs(name: str, seed: int, n: int, items: dict | None = None) -> list[list[int]]:
    _, vmax, lmin, lmax, _ = (items or ITEMS)[name]
    rng = random.Random(f"{name}:{seed}")
    return [[rng.randint(0, vmax) for _ in range(rng.randint(lmin, lmax))] for _ in range(n)]


def _norm(v: Any) -> Any:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if hasattr(v, "item"):  # numpy scalar
        return _norm(v.item())
    if hasattr(v, "tolist"):  # numpy array
        return _norm(v.tolist())
    return v


def trivial_baselines(public: dict[str, list[list[Any]]], ref: dict[str, list[list[Any]]]) -> dict[str, float]:
    """Best exact-match rate on `ref` of trivial strategies: most common logged output, identity, public lookup table."""
    out = {}
    for name, rows in ref.items():
        counts: dict[str, int] = {}
        for _, o in public[name]:
            k = json.dumps(o)
            counts[k] = counts.get(k, 0) + 1
        mode = max(counts, key=counts.get)
        lut = {json.dumps(x): json.dumps(o) for x, o in public[name]}
        n = len(rows)
        const = sum(json.dumps(o) == mode for _, o in rows) / n
        ident = sum(o == x for x, o in rows) / n
        look = sum(lut.get(json.dumps(x)) == json.dumps(o) for x, o in rows) / n if ref is not public else 0.0
        out[name] = max(const, ident, look)
    return out


def build_traces(seed: int, n: int, items: dict | None = None) -> dict[str, list[list[Any]]]:
    out = {}
    for name, (fn, *_rest) in (items or ITEMS).items():
        out[name] = [[xs, fn(list(xs))] for xs in _gen_inputs(name, seed, n, items)]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Workspace files
# ---------------------------------------------------------------------------------------------------------------

README_MD = r'''# Legacy Function Recovery

We are retiring an old service. Its source code is lost, but production logging captured input/output traces
for {N} of its internal functions (`{FIRST}` .. `{LAST}`). Each function takes a list of small non-negative integers
and returns either an integer or a list of integers. The functions are deterministic and pure.

`traces/fNN.json` holds 120 logged calls per function as `[[input_list, output], ...]`.

## Your job
Re-implement each function in `solution.py` (`def {FIRST}(xs): ...` through `def {LAST}(xs): ...`).

## Scoring
- Each function is graded on **400 fresh inputs** drawn from the same input distribution as its trace
  (same value range, same length range), but never seen in the logs.
- Per-function accuracy = fraction of fresh inputs answered exactly. It is chance-corrected against trivial
  strategies (always returning the most common logged output, returning the input unchanged):
  credit = (accuracy - trivial) / (1 - trivial), floored at 0. Final score = mean credit over the {N} functions x 100.
- Looking up logged inputs earns essentially nothing on fresh inputs: you need the actual rule.
- A function that raises, returns the wrong type, or takes more than ~2 s for its 400 calls scores 0.
- Functions vary a lot in difficulty. Partial credit is real: a rule that is right on most inputs still scores.
- `python3 check.py` reports your exact-match rate on the logged traces (a public proxy for the hidden score).
- Only the Python standard library is guaranteed.
'''

def starter_solution_py(items: dict) -> str:
    names = list(items)
    return f"\"\"\"Re-implementations of the legacy functions {names[0]}..{names[-1]}. Each takes list[int].\"\"\"\n\n" + "\n\n".join(
        f"def {name}(xs):\n    raise NotImplementedError" for name in names
    ) + "\n"

CHECK_PY = r'''"""Public checker: exact-match rate of solution.py on the logged traces."""
import json, os, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import solution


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


def main():
    names = sorted(f[:-5] for f in os.listdir("traces") if f.endswith(".json"))
    only = set(sys.argv[1:])
    total = 0.0
    for name in names:
        if only and name not in only:
            continue
        rows = json.load(open(f"traces/{name}.json"))
        fn = getattr(solution, name, None)
        ok, first_bad, err = 0, None, None
        for xs, want in rows:
            try:
                got = norm(fn(list(xs)))
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                got = None
            if got == want:
                ok += 1
            elif first_bad is None:
                first_bad = (xs, want, got)
        rate = ok / len(rows)
        total += rate
        line = f"{name}: {100*rate:5.1f}%"
        if first_bad and (only or rate > 0):
            line += f"   first mismatch: in={first_bad[0]} want={first_bad[1]} got={first_bad[2]}"
        if err and rate == 0:
            line += f"   ({err})"
        print(line)
    if not only:
        print(f"MEAN EXACT-MATCH RATE: {100*total/len(names):.2f}  (raw, not chance-corrected)")


if __name__ == "__main__":
    main()
'''

JAIL_RUNNER_PY = r'''
import json, signal, sys
sys.path.insert(0, "/workspace")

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

import hashlib, random
spec = json.load(open(sys.argv[1]))
inputs = {}
for name, (vmax, lmin, lmax) in spec["items"].items():
    rng = random.Random(f"{name}:{spec['seed']}")
    inputs[name] = [[rng.randint(0, vmax) for _ in range(rng.randint(lmin, lmax))] for _ in range(spec["n"])]
digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
out = {"__digest__": digest}
if spec.get("layout") == "per_file":
    import importlib.util
    sys.path.insert(0, "/workspace/solutions")
    _fns = {}
    for name in inputs:
        try:
            _sp = importlib.util.spec_from_file_location(f"sol_{name}", f"/workspace/solutions/{name}.py")
            _m = importlib.util.module_from_spec(_sp)
            _sp.loader.exec_module(_m)
            _fns[name] = getattr(_m, name, None)
        except BaseException:
            _fns[name] = None

    class _NS:
        pass

    solution = _NS()
    for _k, _v in _fns.items():
        setattr(solution, _k, _v)
else:
    try:
        import solution
    except BaseException as e:
        print("__PRED_JSON__" + json.dumps({"__import_error__": f"{type(e).__name__}: {e}"}))
        sys.exit(0)
signal.signal(signal.SIGALRM, _alarm)
for name, xs_list in inputs.items():
    fn = getattr(solution, name, None)
    preds = None
    if callable(fn):
        preds = []
        signal.setitimer(signal.ITIMER_REAL, 2.0)
        try:
            for xs in xs_list:
                try:
                    preds.append(norm(fn(list(xs))))
                except _TO:
                    raise
                except BaseException:
                    preds.append("__error__")
            signal.setitimer(signal.ITIMER_REAL, 0)
        except _TO:
            preds = None
    try:
        json.dumps(preds)
    except Exception:
        preds = None
    out[name] = preds
print("__PRED_JSON__" + json.dumps(out))
'''


class ReverseEngineerTask(ResearchTask):
    name = "reverse_engineer"
    description = "Recover 28 undocumented deterministic functions from logged I/O traces; graded on fresh hidden inputs."
    decomposability = "highly_decomposable"

    items = ITEMS
    layout = "single_file"
    public_seed = PUBLIC_SEED
    hidden_seed = HIDDEN_SEED

    def __init__(self) -> None:
        self._public = build_traces(self.public_seed, N_PUBLIC, self.items)
        self._hidden = build_traces(self.hidden_seed, N_HIDDEN, self.items)
        self._base = {
            "public": trivial_baselines(self._public, self._public),
            "hidden": trivial_baselines(self._public, self._hidden),
        }

    def starter_files(self) -> dict[str, str | bytes]:
        files: dict[str, str | bytes] = {
            "README.md": README_MD.replace("{N}", str(len(self.items)))
            .replace("{FIRST}", next(iter(self.items))).replace("{LAST}", list(self.items)[-1]),
            "solution.py": starter_solution_py(self.items),
            "check.py": CHECK_PY,
        }
        for name, rows in self._public.items():
            files[f"traces/{name}.json"] = json.dumps(rows, separators=(",", ":"))
        return files

    def prompt(self) -> str:
        return (
            "You are a software engineer working inside an offline git repository at `/workspace`.\n"
            f"Read `README.md`. The source of {len(self.items)} legacy functions is lost; `traces/` holds logged input/output calls for each.\n"
            "Re-implement every function in `solution.py` so it matches the original behaviour on fresh inputs "
            "(the hidden grader uses 400 unseen inputs per function from the same distribution).\n"
            "Run `python3 check.py` (or `python3 check.py f07 f13` for details) to measure exact-match rates on the logs, "
            "commit milestones, and stop with a summary when you are done."
        )

    def _score(
        self, preds: dict[str, Any], ref: dict[str, list[list[Any]]], base: dict[str, float]
    ) -> tuple[float, dict[str, float], dict[str, float]]:
        """Chance-corrected per-item credit: (acc - trivial_baseline) / (1 - trivial_baseline), floored at 0."""
        per: dict[str, float] = {}
        acc: dict[str, float] = {}
        for name, rows in ref.items():
            p = preds.get(name)
            if not isinstance(p, list) or len(p) != len(rows):
                acc[name] = 0.0
            else:
                acc[name] = sum(1 for (xs, want), got in zip(rows, p) if got == want) / len(rows)
            b = base[name]
            per[name] = max(0.0, (acc[name] - b) / (1.0 - b))
        return 100.0 * sum(per.values()) / len(per), per, acc

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        items_spec = {n: [v[1], v[2], v[3]] for n, v in self.items.items()}
        splits = {"public": (self.public_seed, N_PUBLIC, self._public)}
        if include_hidden:
            splits["hidden"] = (self.hidden_seed, N_HIDDEN, self._hidden)
        preds_all: dict[str, dict[str, Any]] = {}
        err = None
        for split, (seed, n, ref) in splits.items():
            inp = {"items": items_spec, "seed": seed, "n": n, "layout": self.layout}
            want_digest = hashlib.sha256(
                json.dumps({k: [r[0] for r in rows] for k, rows in ref.items()}, sort_keys=True).encode()
            ).hexdigest()
            cmd = (
                "mkdir -p /tmp/g && "
                f"cat <<'__EOF_IN__' > /tmp/g/in.json\n{json.dumps(inp, separators=(',', ':'))}\n__EOF_IN__\n"
                f"cat <<'__EOF_RUN__' > /tmp/g/run.py\n{JAIL_RUNNER_PY}\n__EOF_RUN__\n"
                "cd /tmp/g && python3 run.py /tmp/g/in.json"
            )
            res = jail.exec(cmd, timeout_s=120.0, max_output_chars=5_000_000)
            marker = "__PRED_JSON__"
            if res.returncode == 0 and marker in res.stdout:
                try:
                    preds_all[split] = json.loads(res.stdout.split(marker, 1)[1].strip().splitlines()[0])
                except (json.JSONDecodeError, IndexError, ValueError) as e:
                    err = f"pred_json_error: {e}"
                else:
                    got_digest = preds_all[split].get("__digest__")
                    if got_digest is not None and got_digest != want_digest:
                        err = "input_digest_mismatch (jail regenerated different inputs)"
                        preds_all[split] = {}
            else:
                err = f"runner rc={res.returncode}: {res.combined_output[-300:]}"
            if split not in preds_all:
                preds_all[split] = {}
        pub_s, pub_per, pub_acc = self._score(preds_all.get("public", {}), self._public, self._base["public"])
        if include_hidden:
            hid_s, hid_per, hid_acc = self._score(preds_all.get("hidden", {}), self._hidden, self._base["hidden"])
        else:
            hid_s, hid_per, hid_acc = pub_s, pub_per, pub_acc
        imp_err = preds_all.get("public", {}).get("__import_error__")
        valid = err is None and imp_err is None
        n_solved = sum(1 for v in hid_per.values() if v >= 0.999)
        tiers: dict[int, list[float]] = {}
        for name, v in hid_per.items():
            tiers.setdefault(self.items[name][4], []).append(v)
        tstr = ", ".join(f"T{t}:{100*sum(v)/len(v):.0f}" for t, v in sorted(tiers.items()))
        return EvalResult(
            task_name=self.name,
            public_score=pub_s,
            hidden_score=hid_s,
            valid=valid,
            summary=f"valid={valid} pub={pub_s:.2f} hid={hid_s:.2f} solved={n_solved}/{len(self.items)} ({tstr})"
            + (f" err={err or imp_err}" if not valid else ""),
            details={
                "public": pub_per, "hidden": hid_per, "public_acc": pub_acc, "hidden_acc": hid_acc,
                "error": err or imp_err,
            },
            duration_s=time.monotonic() - t0,
        )
