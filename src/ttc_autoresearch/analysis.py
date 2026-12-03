"""Statistical analysis, continuous curve aggregation, Ord's lambda estimation, and publication-grade charts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_runs(runs_dir: Path | str = "results/runs") -> list[dict[str, Any]]:
    root = Path(runs_dir)
    runs = []
    if not root.exists():
        return runs
    for p in sorted(root.glob("*/summary.json")):
        try:
            d = json.loads(p.read_text())
            d["_dir"] = str(p.parent)
            runs.append(d)
        except Exception:
            continue
    return runs


def extract_xy(run: dict[str, Any], x_axis: str = "weighted_tokens", y_axis: str = "best_hidden_score") -> tuple[np.ndarray, np.ndarray]:
    """Extract monotone (x, y) trajectory curve from a run's continuous curve points."""
    curve = run.get("curve") or []
    xs, ys = [], []
    for pt in curve:
        u = pt.get("usage") or {}
        if x_axis == "wall_time_s":
            x = float(pt.get("wall_time_s", 0.0))
        elif x_axis in u:
            x = float(u[x_axis])
        else:
            x = float(pt.get(x_axis, 0.0))
        if y_axis == "best_hidden_score":
            y = float(pt.get("best_hidden_so_far", pt.get("hidden_score", 0.0)))
        elif y_axis == "best_public_score":
            y = float(pt.get("best_public_so_far", pt.get("public_score", 0.0)))
        else:
            y = float(pt.get(y_axis, 0.0))
        xs.append(x)
        ys.append(y)
    if not xs:
        return np.array([0.0]), np.array([0.0])
    # Ensure non-decreasing x & forward-fill y for step-function interpolation
    order = np.argsort(xs, kind="mergesort")
    x_arr = np.array(xs)[order]
    y_arr = np.maximum.accumulate(np.array(ys)[order]) if "best" in y_axis else np.array(ys)[order]
    return x_arr, y_arr


def eval_curve_at(xs: np.ndarray, ys: np.ndarray, target_x: float) -> float:
    """Step-function evaluation of score achieved by resource level target_x."""
    idx = int(np.searchsorted(xs, target_x, side="right")) - 1
    if idx < 0:
        return float(ys[0])
    return float(ys[min(idx, len(ys) - 1)])


def estimate_ord_lambda(
    single_runs: list[dict[str, Any]],
    team_runs: list[dict[str, Any]],
    team_size: int,
    x_axis: str = "weighted_tokens",
    y_axis: str = "best_hidden_score",
) -> dict[str, Any]:
    """Estimate Toby Ord / Paradigm 3 'stepping on toes' parameter lambda.

    Under Ord's model, a team of N agents each spending b tokens (total B = N*b) achieves the
    same score S_team as a single agent spending X = b * N^lambda tokens.
    Thus: lambda = ln(X / b) / ln(N) = 1 + ln(X / B) / ln(N).
    - lambda = 1.0: zero coordination tax (matches single agent at equal total tokens B)
    - lambda < 1.0: stepping-on-toes penalty (needs more tokens than single agent to reach S_team)
    - lambda > 1.0: true super-linear collaborative synergy!
    """
    if team_size <= 1 or not single_runs or not team_runs:
        return {"lambda": None, "reason": "insufficient_data"}

    team_scores = [float(r[y_axis]) for r in team_runs]
    team_B = float(np.mean([r["usage"][x_axis] if x_axis in r["usage"] else r[x_axis] for r in team_runs]))
    b = team_B / team_size
    mean_team_score = float(np.mean(team_scores))

    # Build mean single-agent curve over a dense log-spaced grid
    all_single_x = []
    curves = []
    for r in single_runs:
        xs, ys = extract_xy(r, x_axis=x_axis, y_axis=y_axis)
        curves.append((xs, ys))
        all_single_x.extend(xs.tolist())
    max_single_x = max(all_single_x) if all_single_x else 1.0
    min_pos = min((x for x in all_single_x if x > 0), default=1.0)
    grid = np.geomspace(max(1.0, min_pos), max(max_single_x, 2.0), 400)
    mean_single_y = np.array([
        np.mean([eval_curve_at(xs, ys, gx) for xs, ys in curves]) for gx in grid
    ])

    max_single_y = float(mean_single_y[-1])
    if mean_team_score > max_single_y:
        # Team exceeded single-agent ceiling! Compute lower bound on lambda using max_single_x
        lam_lb = 1.0 + math.log(max(max_single_x, 1e-9) / max(team_B, 1e-9)) / math.log(team_size)
        return {
            "lambda": None,
            "lambda_lower_bound": round(lam_lb, 3),
            "exceeds_baseline_ceiling": True,
            "team_score": round(mean_team_score, 2),
            "baseline_max_score": round(max_single_y, 2),
            "team_total_x": round(team_B, 1),
            "baseline_max_x": round(max_single_x, 1),
        }

    # Find first grid x where single agent reaches mean_team_score
    hit_idx = int(np.searchsorted(mean_single_y, mean_team_score, side="left"))
    X = float(grid[min(hit_idx, len(grid) - 1)])
    lam = math.log(max(X, 1e-9) / max(b, 1e-9)) / math.log(team_size)
    return {
        "lambda": round(lam, 3),
        "exceeds_baseline_ceiling": False,
        "team_score": round(mean_team_score, 2),
        "baseline_max_score": round(max_single_y, 2),
        "matched_single_x": round(X, 1),
        "team_total_x": round(team_B, 1),
        "token_overhead_ratio": round(team_B / max(X, 1e-9), 3),
    }


def summarize_table(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group runs by (task, model, method) and compute summary statistics."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in runs:
        key = (r["task"], r["model"], r["method"])
        groups.setdefault(key, []).append(r)

    rows = []
    for (task, model, method), grp in sorted(groups.items()):
        pub = [r["best_public_score"] for r in grp]
        hid = [r["best_hidden_score"] for r in grp]
        wtok = [r["usage"]["weighted_tokens"] for r in grp]
        out_tok = [r["usage"]["completion_tokens"] for r in grp]
        cost_act = [r["usage"]["cost_actual_usd"] for r in grp]
        cost_list = [r["usage"]["cost_list_usd"] for r in grp]
        wall = [r["wall_time_s"] for r in grp]
        calls = [r["llm_calls"] for r in grp]
        rows.append({
            "task": task,
            "model": model,
            "method": method,
            "n": len(grp),
            "pub_mean": round(float(np.mean(pub)), 2),
            "hid_mean": round(float(np.mean(hid)), 2),
            "hid_std": round(float(np.std(hid)), 2),
            "hid_max": round(float(np.max(hid)), 2),
            "wtok_k": round(float(np.mean(wtok)) / 1e3, 1),
            "out_k": round(float(np.mean(out_tok)) / 1e3, 1),
            "cost_act_c": round(float(np.mean(cost_act)) * 100.0, 3),  # cents
            "cost_list_c": round(float(np.mean(cost_list)) * 100.0, 2),
            "wall_s": round(float(np.mean(wall)), 1),
            "calls": round(float(np.mean(calls)), 1),
        })
    return rows


def print_summary(runs_dir: str = "results/runs") -> None:
    runs = load_runs(runs_dir)
    rows = summarize_table(runs)
    if not rows:
        print("No completed runs found.")
        return
    hdr = f"{'Task':18s} | {'Method':26s} | {'N':2s} | {'Pub':5s} | {'Hid':6s} | {'±SD':4s} | {'wTok':7s} | {'Out':6s} | {'Act¢':6s} | {'List¢':6s} | {'Wall':6s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['task']:18s} | {r['method']:26s} | {r['n']:2d} | {r['pub_mean']:5.1f} | {r['hid_mean']:6.1f} | "
            f"{r['hid_std']:4.1f} | {r['wtok_k']:6.1f}k | {r['out_k']:5.1f}k | {r['cost_act_c']:6.3f} | "
            f"{r['cost_list_c']:6.2f} | {r['wall_s']:5.1f}s"
        )


if __name__ == "__main__":
    print_summary()
