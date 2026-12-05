"""Task-quality report: how well does each task separate methods per run and per minute?

For every task (core DeepSeek route, inclusion rules from README) prints:
  * pooled within-cell SD of best_hidden_score (cells with n >= 2)
  * SD of cell means / pooled SD   (between/within ratio; higher = methods separate more cleanly)
  * low->high and high->max standardized effects (Cohen's d with the pooled SD) where both cells exist
  * median active wall-clock minutes and actual $ per run
For portfolio tasks (per-item credits in the final grade) also splits item-credit variance into a run-level
component (runs that are "good at everything") and an item-level residual, which is what averages away as 1/K.

Usage: uv run python scripts/analyze_task_snr.py [--model mv/deepseek-v4-1-flash-1017] [--json out.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics as st
from pathlib import Path

RUNS = Path("results/runs")
PORTFOLIO_ITEM_KEY = {"reverse_engineer": ("hidden", None), "superopt": ("rows", "credit")}


def load(model: str) -> list[dict]:
    out = []
    for f in sorted(RUNS.glob("*/summary.json")):
        s = json.loads(f.read_text())
        if s.get("model") != model:
            continue
        if s.get("stop_reason") not in ("natural", "natural_declined_continue"):
            continue
        if "witness" in s.get("method", ""):
            continue
        portfolio = s["task"] in PORTFOLIO_ITEM_KEY
        if not portfolio and (s.get("best_hidden_score") or 0) <= 40:
            continue
        s["_dir"] = f.parent
        out.append(s)
    return out


def _items_from_details(task: str, det: dict) -> dict[str, float] | None:
    key, sub = PORTFOLIO_ITEM_KEY[task]
    if sub is None:
        return det.get(key)
    return {r["name"]: r[sub] for r in det.get(key, [])} or None


def best_item_credits(run: dict) -> dict[str, float] | None:
    """Per-item hidden credits at the run's best commit: grades.jsonl if present, else regrade from the workspace repo."""
    task, sha = run["task"], run.get("best_commit_sha")
    g = run["_dir"] / "grades.jsonl"
    if g.exists():
        best = None
        for line in g.read_text().splitlines():
            e = json.loads(line)
            if best is None or e["hidden_score"] > best["hidden_score"]:
                best = e
        if best:
            return _items_from_details(task, best["details"])
    cache = run["_dir"] / "best_item_credits.json"
    if cache.exists():
        return json.loads(cache.read_text())
    ws = run["_dir"] / "workspace"
    if not sha or not (ws / ".git").exists():
        return None
    import subprocess
    import tempfile

    from ttc_autoresearch.evals.registry import get_task
    from ttc_autoresearch.jail import GitJail

    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "ws"
        subprocess.run(["git", "clone", "-q", str(ws), str(dst)], check=True)
        subprocess.run(["git", "-C", str(dst), "checkout", "-q", sha], check=True)
        ev = get_task(task).grade(GitJail(dst), include_hidden=True)
    items = _items_from_details(task, ev.details)
    if items and abs(ev.hidden_score - run["best_hidden_score"]) < 0.05:
        cache.write_text(json.dumps(items))
    return items


def cohen(a: list[float], b: list[float], sd: float) -> float | None:
    if not a or not b or sd <= 0:
        return None
    return (st.mean(b) - st.mean(a)) / sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mv/deepseek-v4-1-flash-1017")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    runs = load(args.model)
    by_task: dict[str, dict[str, list[dict]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in runs:
        by_task[r["task"]][r["method"]].append(r)

    report = {}
    print(f"{'task':18s} {'runs':>4s} {'wSD':>5s} {'btw/w':>6s} {'d lo>hi':>8s} {'d hi>max':>8s} {'min/run':>8s} {'$/run':>7s}")
    for task in sorted(by_task):
        cells = by_task[task]
        scores = {m: [r["best_hidden_score"] for r in v] for m, v in cells.items()}
        within = [(len(v) - 1, st.variance(v)) for v in scores.values() if len(v) > 1]
        if not within:
            continue
        pooled = (sum(d * v for d, v in within) / sum(d for d, _ in within)) ** 0.5
        means = [st.mean(v) for v in scores.values()]
        ratio = st.stdev(means) / pooled if len(means) > 1 and pooled > 0 else float("nan")
        d_lh = cohen(scores.get("reasoning_low", []), scores.get("reasoning_high", []), pooled)
        d_hm = cohen(scores.get("reasoning_high", []), scores.get("reasoning_max", []), pooled)
        all_runs = [r for v in cells.values() for r in v]
        mins = st.median(r["wall_time_s"] / 60 for r in all_runs)
        cost = st.mean(r["usage"]["cost_actual_usd"] for r in all_runs)
        fmt = lambda x: f"{x:+8.2f}" if x is not None else f"{'-':>8s}"
        print(f"{task:18s} {len(all_runs):4d} {pooled:5.2f} {ratio:6.2f} {fmt(d_lh)} {fmt(d_hm)} {mins:8.1f} {cost:7.3f}")
        row = {"n_runs": len(all_runs), "pooled_sd": pooled, "between_within_ratio": ratio, "d_low_high": d_lh,
               "d_high_max": d_hm, "median_minutes": mins, "mean_actual_usd": cost,
               "cells": {m: {"n": len(v), "mean": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else None}
                         for m, v in scores.items()}}

        if task in PORTFOLIO_ITEM_KEY:
            # item credits matrix: residual after removing cell mean per item -> run effect vs item residual
            resid_run, resid_item = [], []
            for m, rs in cells.items():
                mats = [c for c in (best_item_credits(r) for r in rs) if c]
                if len(mats) < 2:
                    continue
                names = sorted(mats[0])
                item_mean = {n: st.mean(c[n] for c in mats) for n in names}
                for c in mats:
                    dev = [c[n] - item_mean[n] for n in names]
                    run_eff = st.mean(dev)
                    resid_run.append(run_eff)
                    resid_item.extend(d - run_eff for d in dev)
                k = len(names)
            if resid_run and resid_item:
                # Observed variance of a run's mean deviation = true run-level variance + item noise / K.
                v_obs = st.pvariance(resid_run)
                v_item = st.pvariance(resid_item)
                v_true = max(0.0, v_obs - v_item / k)
                share = v_true / v_obs if v_obs > 0 else float("nan")
                print(f"{'':18s}   items K={k}: score SD {100*v_obs**0.5:.2f} pts = run-level {100*v_true**0.5:.2f} (+) item noise "
                      f"{100*(v_item/k)**0.5:.2f}; item SD/item {100*v_item**0.5:.1f} pts -> {share:.0%} run-level (won't average away)")
                row["portfolio"] = {"k": k, "run_level_sd_pts": 100 * v_true ** 0.5,
                                    "item_noise_sd_pts": 100 * (v_item / k) ** 0.5,
                                    "item_level_sd_pts": 100 * v_item ** 0.5, "run_level_share": share}
        report[task] = row
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
