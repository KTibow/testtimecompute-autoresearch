"""Strictly causal (zero-hindsight) replay of early-stopping policies and fixed deadlines."""

from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

RUNS_DIR = Path("results/runs")


def load_natural_runs() -> list[dict[str, Any]]:
    out = []
    for p in sorted(glob.glob(str(RUNS_DIR / "*" / "summary.json"))):
        s = json.load(open(p))
        if s.get("best_hidden_score", 0) < 10:
            continue
        if s.get("stop_reason") not in ("natural", "natural_declined_continue"):
            # Include spectral_compress reasoning_high for baseline reference only
            if not (s["task"] == "spectral_compress" and s["method"] == "reasoning_high"):
                continue
        out.append(s)
    return out


def causal_best_at_time(run: dict[str, Any], cutoff_s: float) -> tuple[float, float, float]:
    """Return (hidden_of_best_public_commit, list_cost_usd, wall_s) strictly using events <= cutoff_s."""
    best_pub = -1.0
    best_hid_of_pub = 0.0
    last_cost = 0.0
    last_wall = 0.0
    for pt in run.get("curve", []):
        w = float(pt.get("wall_time_s", 0.0))
        if w > cutoff_s:
            break
        last_wall = w
        last_cost = float(pt.get("usage", {}).get("cost_list_usd", last_cost))
        pub = float(pt.get("public_score", 0.0))
        hid = float(pt.get("hidden_score", 0.0))
        if pt.get("valid", True) and pub > best_pub:
            best_pub = pub
            best_hid_of_pub = hid
    tot_w = float(run.get("wall_time_s", 0.0))
    if tot_w <= cutoff_s:
        last_wall = tot_w
        last_cost = float(run["usage"]["cost_list_usd"])
        best_hid_of_pub = max(best_hid_of_pub, float(run["best_hidden_score"]))
    return best_hid_of_pub, last_cost, min(cutoff_s, tot_w)


def sim_race_to_k(run: dict[str, Any], k: int) -> tuple[float, float, float]:
    """Stop swarm as soon as k distinct peers emit session_end (strictly causal)."""
    ended: set[str] = set()
    cutoff_s = float(run["wall_time_s"])
    for pt in run.get("curve", []):
        if pt.get("event") == "session_end":
            ended.add(str(pt.get("agent_id", "")))
            if len(ended) >= k:
                cutoff_s = float(pt.get("wall_time_s", cutoff_s))
                break
    return causal_best_at_time(run, cutoff_s)


def sim_plateau_timeout(run: dict[str, Any], patience_min: float, min_gain: float = 0.2) -> tuple[float, float, float]:
    """Stop once best_public_so_far >= 50 and fails to improve by >= min_gain for patience_min."""
    best_pub = 0.0
    last_improve_s: float | None = None
    cutoff_s = float(run["wall_time_s"])
    for pt in run.get("curve", []):
        w = float(pt.get("wall_time_s", 0.0))
        if last_improve_s is not None and (w - last_improve_s) >= patience_min * 60.0:
            cutoff_s = last_improve_s + patience_min * 60.0
            break
        pub = float(pt.get("best_public_so_far", 0.0))
        if pub >= 50.0 and (last_improve_s is None or pub >= best_pub + min_gain):
            best_pub = pub
            last_improve_s = w
    return causal_best_at_time(run, cutoff_s)


def main() -> None:
    runs = load_natural_runs()
    unsat = ["vliw_kernel", "spectral_compress", "circuit_synth"]
    ds_runs = [r for r in runs if r["model"] == "ds/deepseek-flash" and r["task"] in unsat]

    # 1. Swarm Early-Stopping Replay (Race-to-k & Plateau Timeout)
    swarms = [r for r in ds_runs if r["method"] in ("swarm_notalk_4", "swarm_rogue_board_4", "swarm_artifacts_only_4")]
    print(f"=== CAUSAL EARLY-STOPPING REPLAY ON {len(swarms)} DEEPSEEK N=4 SWARMS ===")
    policies: list[tuple[str, Any]] = [
        ("Uncapped (k=4)", lambda r: (r["best_hidden_score"], r["usage"]["cost_list_usd"], r["wall_time_s"])),
        ("Race-to-3/4 peers", lambda r: sim_race_to_k(r, 3)),
        ("Race-to-2/4 peers", lambda r: sim_race_to_k(r, 2)),
        ("Race-to-1/4 peers", lambda r: sim_race_to_k(r, 1)),
        ("Plateau 20m", lambda r: sim_plateau_timeout(r, 20.0)),
        ("Plateau 15m", lambda r: sim_plateau_timeout(r, 15.0)),
        ("Plateau 10m", lambda r: sim_plateau_timeout(r, 10.0)),
    ]

    # Compute High baseline wall-clock per task for relative time
    high_wall = {
        t: float(np.mean([r["wall_time_s"] for r in ds_runs if r["task"] == t and r["method"] == "reasoning_high"]))
        for t in unsat
    }
    high_score = {
        t: float(np.mean([r["best_hidden_score"] for r in ds_runs if r["task"] == t and r["method"] == "reasoning_high"]))
        for t in unsat
    }

    print(f"{'Policy':20s} | {'Mean Δ vs Full':>14s} | {'Mean Δ vs High':>14s} | {'Time Saved':>10s} | {'Rel Time vs High':>16s} | {'Cost Saved':>10s}")
    print("-" * 100)
    summary_out: dict[str, Any] = {"early_stop_policies": [], "deadlines": {}}
    for pname, fn in policies:
        d_full, d_high, t_saved, rel_t, c_saved = [], [], [], [], []
        for r in swarms:
            hid, cost, wall = fn(r)
            full_h = float(r["best_hidden_score"])
            full_w = float(r["wall_time_s"])
            full_c = float(r["usage"]["cost_list_usd"])
            d_full.append(hid - full_h)
            d_high.append(hid - high_score[r["task"]])
            t_saved.append(100.0 * (1.0 - wall / max(1.0, full_w)))
            rel_t.append(wall / high_wall[r["task"]])
            c_saved.append(100.0 * (1.0 - cost / max(1e-6, full_c)))
        rec = {
            "policy": pname,
            "n_swarms": len(swarms),
            "mean_delta_vs_full": round(float(np.mean(d_full)), 2),
            "mean_delta_vs_high": round(float(np.mean(d_high)), 2),
            "mean_time_saved_pct": round(float(np.mean(t_saved)), 1),
            "mean_rel_time_vs_high": round(float(np.mean(rel_t)), 2),
            "mean_cost_saved_pct": round(float(np.mean(c_saved)), 1),
        }
        summary_out["early_stop_policies"].append(rec)
        print(
            f"{pname:20s} | {rec['mean_delta_vs_full']:+14.2f} | {rec['mean_delta_vs_high']:+14.2f} |"
            f" {rec['mean_time_saved_pct']:9.1f}% | {rec['mean_rel_time_vs_high']:15.2f}x | {rec['mean_cost_saved_pct']:9.1f}%"
        )

    # 2. Causal Fixed Wall-Clock Deadline Comparison (20m, 30m, 45m, 60m)
    print("\n=== STRICTLY CAUSAL FIXED WALL-CLOCK DEADLINES (Mean Δ vs Final High, 3 Unsaturated Tasks) ===")
    methods = ["reasoning_low", "reasoning_high", "reasoning_max", "continue_2", "restarts_2", "swarm_notalk_4", "swarm_rogue_board_4", "subagents_4"]
    deadlines = [20, 30, 45, 60, 90]
    hdr = f"{'Method':22s} | " + " | ".join(f"{d:5d} min" for d in deadlines)
    print(hdr)
    print("-" * len(hdr))
    for m in methods:
        row_str = []
        row_vals = {}
        for dl in deadlines:
            task_d = []
            for t in unsat:
                rs = [r for r in ds_runs if r["task"] == t and r["method"] == m]
                if not rs:
                    continue
                hids = [causal_best_at_time(r, dl * 60.0)[0] for r in rs]
                task_d.append(float(np.mean(hids)) - high_score[t])
            if task_d:
                val = float(np.mean(task_d))
                row_vals[str(dl)] = round(val, 2)
                row_str.append(f"{val:+9.2f}")
            else:
                row_str.append("        —")
        summary_out["deadlines"][m] = row_vals
        print(f"{m:22s} | " + " | ".join(row_str))

    out_path = Path("docs/data/early_stop_replay.json")
    out_path.write_text(json.dumps(summary_out, indent=2))
    print(f"\nSaved causal replay results to {out_path}")


if __name__ == "__main__":
    main()
