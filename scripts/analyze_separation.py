"""Technique separation per task: deltas vs single high (score, weighted tokens, active wall time) and Ord's lambda.

Lambda (Ord 2026; Paradigm 3): N agents achieve what one agent achieves working N^lambda times longer. We build the
*serial* scaling curve per task from fresh-restart chains plus single-agent runs (score as a function of cumulative
weighted tokens, pooled over runs, made monotone), then for each N-agent run with total weighted tokens T and final
score S: X = serial^-1(S), lambda = ln(X / (T/N)) / ln N. If S exceeds what the serial curve ever reached, lambda is
reported as a lower bound ('>').

Usage: uv run python scripts/analyze_separation.py --tasks reverse_engineer_v3 causal_forensics ... [--json out.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import statistics as st
from pathlib import Path

RUNS = Path("results/runs")
MODEL = "mv/deepseek-v4-1-flash-1017"
NATURAL = ("natural", "natural_declined_continue")
N_AGENTS = {"subagents_4": 4, "swarm_notalk_4": 4, "swarm_rogue_board_4": 4, "subagents_2": 2, "swarm_notalk_2": 2,
            "swarm_rogue_board_2": 2}
SERIAL_METHODS = ("reasoning_high", "restarts_2", "restarts_4", "continue_2")


METRIC = "submitted"
# "submitted" (primary since prereg addendum 17, 2026-12-09): hidden score of the artifact the method itself shipped
#   (summary.json final_hidden_score, graded last after the method's OWN final selection).
# "selected" (= "credited"): hidden score of the checkpoint with the max HARNESS public score across the whole curve.
#   The harness public score is never budget-limited, so on tasks whose in-jail eval_public.py draws on a per-run budget
#   (catalyst_lab, silicon_isa, detector_calibration) this credits multi-agent methods and restarts with a final
#   selection they could not make once that budget was spent. Reported as secondary only.
# "best": max hidden score over all checkpoints (hidden-oracle selection; diagnostics only).


def credited(s: dict) -> float:
    """Hidden score of the max-harness-public checkpoint (latest on ties) across the run's whole curve."""
    best = None
    for p in s.get("curve", []):
        if best is None or p.get("public_score", -1) >= best.get("public_score", -1):
            best = p
    return best["hidden_score"] if best else s["best_hidden_score"]


def submitted(s: dict) -> float:
    """Hidden score of the artifact the method shipped (final_hidden_score); falls back to credited() if absent."""
    v = s.get("final_hidden_score")
    return float(v) if v is not None else credited(s)


def score(s: dict) -> float:
    """Hidden score used for comparisons, per METRIC (default "submitted", see above)."""
    if METRIC == "best":
        return s["best_hidden_score"]
    if METRIC == "selected":
        return credited(s)
    return submitted(s)


def so_far(curve: list[dict]) -> list[float]:
    """Score-so-far after each checkpoint, used to build the SERIAL scaling frontier: the running max hidden score
    ("best") or, for both "selected" and "submitted", the public-selected hidden score so far. A serial run has no
    cross-agent selection, and its in-run artifact is the public-best state so far, so the frontier is built the same
    way under both; the N-agent run being placed on it is scored with score() (submitted by default). This is
    conservative for lambda: the serial frontier is never lowered by the correction."""
    if METRIC == "best":
        return [p["best_hidden_so_far"] for p in curve]
    out, best = [], None
    for p in curve:
        if best is None or p.get("public_score", -1) >= best.get("public_score", -1):
            best = p
        out.append(best["hidden_score"])
    return out


def load(task: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = collections.defaultdict(list)
    for f in sorted(RUNS.glob(f"{task}__*/summary.json")):
        s = json.loads(f.read_text())
        if s.get("model") != MODEL or s.get("stop_reason") not in NATURAL or s.get("task") != task:
            continue
        out[s["method"]].append(s)
    return out


def serial_curve(cells: dict[str, list[dict]]) -> list[tuple[float, float]]:
    """Monotone (tokens, score) envelope: median score-so-far (per METRIC) across serial runs on a log-token grid."""
    runs = [r for m in SERIAL_METHODS for r in cells.get(m, [])]
    if not runs:
        return []
    curves = []
    for r in runs:
        pts = [(p["usage"]["weighted_tokens"], v) for p, v in zip(r["curve"], so_far(r["curve"]))
               if p["usage"]["weighted_tokens"] > 0]
        if pts:
            curves.append(sorted(pts))
    lo = min(c[0][0] for c in curves)
    hi = max(c[-1][0] for c in curves)
    grid = [lo * (hi / lo) ** (i / 60) for i in range(61)]
    env = []
    for g in grid:
        vals = []
        for c in curves:
            if g > c[-1][0] * 1.0001:
                continue  # this run never spent that much; do not extrapolate it
            v = 0.0
            for t, sc in c:
                if t <= g:
                    v = sc
            vals.append(v)
        if len(vals) >= 1:
            env.append((g, st.median(vals)))
    # enforce monotonicity
    best = 0.0
    mono = []
    for g, v in env:
        best = max(best, v)
        mono.append((g, best))
    return mono


def invert(curve: list[tuple[float, float]], score: float) -> float | None:
    for (t0, s0), (t1, s1) in zip(curve, curve[1:]):
        if s0 < score <= s1:
            if s1 == s0:
                return t1
            f = (score - s0) / (s1 - s0)
            return math.exp(math.log(t0) + f * (math.log(t1) - math.log(t0)))
    if curve and score <= curve[0][1]:
        return curve[0][0]
    return None  # beyond the serial curve


def summarize(task: str) -> dict:
    cells = load(task)
    base = cells.get("reasoning_high", [])
    bs = [score(r) for r in base]
    curve = serial_curve(cells)
    res = {"task": task, "n_high": len(bs), "high_mean": st.mean(bs) if bs else None, "methods": {}}
    print(f"\n== {task}  (single high n={len(bs)}: {[round(x, 1) for x in bs]})")
    print(f"   {'method':22s} {'n':>2s} {'score':>13s} {'d_score':>8s} {'tok x':>6s} {'time x':>7s}  sep?  lambda")
    bt = st.mean([r["usage"]["weighted_tokens"] for r in base]) if base else None
    bw = st.mean([r["wall_time_s"] for r in base]) if base else None
    for m in sorted(cells):
        rs = cells[m]
        sc = [score(r) for r in rs]
        tok = st.mean([r["usage"]["weighted_tokens"] for r in rs])
        wall = st.mean([r["wall_time_s"] for r in rs])
        d = (st.mean(sc) - st.mean(bs)) if bs else None
        # screen rule (preregistered): all runs on one side of all baseline runs AND |gap| >= 2x pooled SD
        sep = ""
        if bs and m != "reasoning_high" and len(sc) >= 2 and len(bs) >= 2:
            pooled = math.sqrt(((len(sc) - 1) * st.variance(sc) + (len(bs) - 1) * st.variance(bs)) / (len(sc) + len(bs) - 2))
            side = min(sc) > max(bs) or max(sc) < min(bs)
            sep = "YES" if side and abs(d) >= 2 * pooled else "no"
        lam_s = ""
        lams = []
        if m in N_AGENTS and curve:
            n = N_AGENTS[m]
            for r in rs:
                x = invert(curve, score(r))
                per = r["usage"]["weighted_tokens"] / n
                if x is None:
                    x = curve[-1][0]
                    lams.append((">", math.log(x / per) / math.log(n)))
                else:
                    lams.append(("", math.log(x / per) / math.log(n)))
            lam_s = " ".join(f"{p}{v:+.2f}" for p, v in lams)
        print(f"   {m:22s} {len(sc):2d} {st.mean(sc):6.1f}±{(st.stdev(sc) if len(sc) > 1 else 0):5.1f} "
              f"{(f'{d:+8.1f}' if d is not None else '       -')} {(tok / bt if bt else float('nan')):6.2f} "
              f"{(wall / bw if bw else float('nan')):7.2f}  {sep:4s}  {lam_s}")
        res["methods"][m] = {"n": len(sc), "scores": sc, "mean": st.mean(sc), "delta_vs_high": d,
                             "tokens_ratio": tok / bt if bt else None, "wall_ratio": wall / bw if bw else None,
                             "separated": sep == "YES", "lambda": lams}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--metric", choices=["submitted", "selected", "best"], default="submitted")
    args = ap.parse_args()
    global METRIC
    METRIC = args.metric
    out = [summarize(t) for t in args.tasks]
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
