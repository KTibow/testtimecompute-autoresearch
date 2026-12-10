"""Free checks of prior-art claims on existing runs (2026-12-07). See docs/data/prior_art_comparison_2026-12-07.md.

1. Paradigm 3's no-talk best@k: team of k independent single agents scored as the BEST of their submissions (their
   definition: "the best submission made by any of its agents", i.e. hidden-oracle selection), averaged over all
   k-subsets of our independent single-high runs. Compared with our measured swarms and the for-loop.
2. Anthropic's "token usage by itself explains 80% of the variance": within-task R^2 of score on log(weighted tokens),
   vs a model that adds method dummies.

Scores are the submitted-artifact hidden score (analyze_separation.score default, addendum 17) unless stated.
"""

from __future__ import annotations

import itertools
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze_separation import load, score  # noqa: E402

TASKS = ["reverse_engineer_v3", "accel_kernels", "kestrel_cc", "riscv_emu_blind", "jq_full_blind", "causal_forensics"]


def best_at_k(vals: list[float], k: int) -> float | None:
    if len(vals) < k:
        return None
    return st.mean(max(c) for c in itertools.combinations(vals, k))


def main() -> None:
    print("== 1. Paradigm-3-style no-talk best@k from independent single-high runs (hidden-oracle selection)")
    print(f"   {'task':22s} {'n solo':>6s} {'solo mean':>9s} {'best@2':>7s} {'best@4':>7s} | measured: swarm_notalk4 / board4 / for-loop / subagents4")
    rows = []
    for t in TASKS:
        cells = load(t)
        solo = [score(r) for r in cells.get("reasoning_high", [])]
        meas = {m: (st.mean([score(r) for r in cells[m]]) if cells.get(m) else None)
                for m in ("swarm_notalk_4", "swarm_rogue_board_4", "itemloop_all", "subagents_4")}
        b2, b4 = best_at_k(solo, 2), best_at_k(solo, 4)
        f = lambda v: f"{v:6.1f}" if v is not None else "     -"  # noqa: E731
        print(f"   {t:22s} {len(solo):6d} {st.mean(solo):9.1f} {f(b2):>7s} {f(b4):>7s} | "
              + " / ".join(f(meas[m]).strip() for m in meas))
        rows.append((t, solo))

    print("\n== 2. Does token usage explain score? (within-task, all mv runs with natural stops)")
    X_tok, X_meth, y, tasks_col = [], [], [], []
    methods = set()
    data = []
    for t in TASKS:
        for m, rs in load(t).items():
            for r in rs:
                data.append((t, m, float(np.log(max(1.0, r["usage"]["weighted_tokens"]))), score(r)))
                methods.add(m)
    methods = sorted(methods)
    tasks = sorted({d[0] for d in data})

    def design(with_method: bool) -> np.ndarray:
        cols = []
        for t, m, lt, _ in data:
            row = [1.0 if t == tt else 0.0 for tt in tasks] + [lt]
            if with_method:
                row += [1.0 if m == mm else 0.0 for mm in methods[1:]]
            cols.append(row)
        return np.array(cols)

    yv = np.array([d[3] for d in data])
    task_only = np.array([[1.0 if t == tt else 0.0 for tt in tasks] for t, *_ in data])

    def r2(X: np.ndarray) -> float:
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        res = yv - X @ beta
        return 1 - (res @ res) / ((yv - yv.mean()) @ (yv - yv.mean()))

    base = r2(task_only)
    tok = r2(design(False))
    full = r2(design(True))
    within = lambda r: (r - base) / (1 - base)  # noqa: E731  share of within-task variance explained
    print(f"   runs={len(data)} tasks={len(tasks)} methods={len(methods)}")
    print(f"   R^2 task only {base:.3f} | + log tokens {tok:.3f} | + method {full:.3f}")
    print(f"   within-task variance explained: log tokens alone {within(tok):.2f}; tokens + method {within(full):.2f}")


if __name__ == "__main__":
    main()
