"""Generate publication-grade matplotlib figures from experiment runs in results/runs/."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ttc_autoresearch.analysis import estimate_ord_lambda, eval_curve_at, extract_xy, load_runs, summarize_table

# Okabe-Ito colorblind-safe palette + distinct markers
METHOD_STYLES: dict[str, tuple[str, str, str]] = {
    "reasoning_none":           ("#7f7f7f", "--", "o"),
    "reasoning_low":            ("#56B4E9", "-",  "o"),
    "reasoning_high":           ("#0072B2", "-",  "s"),
    "reasoning_max":            ("#003f5c", "-",  "D"),
    "continue_1":               ("#E69F00", ":",  "^"),
    "continue_2":               ("#E69F00", "--", "^"),
    "continue_4":               ("#D55E00", "-",  "^"),
    "continue_8":               ("#A63603", "-",  "^"),
    "restarts_2":               ("#009E73", "--", "P"),
    "restarts_4":               ("#009E73", "-",  "P"),
    "restarts_8":               ("#006449", "-",  "P"),
    "elo_upfront_light":        ("#CC79A7", ":",  "v"),
    "elo_upfront_medium":       ("#CC79A7", "-",  "v"),
    "elo_upfront_heavy":        ("#882255", "-",  "v"),
    "elo_tool_light":           ("#AA4499", "--", "<"),
    "elo_tool_medium":          ("#AA4499", "-",  "<"),
    "subagents_2":              ("#8C564B", "--", ">"),
    "subagents_4":              ("#8C564B", "-",  ">"),
    "subagents_8":              ("#5C3317", "-",  ">"),
    "swarm_notalk_2":           ("#BBBBBB", ":",  "x"),
    "swarm_notalk_4":           ("#999999", "--", "x"),
    "swarm_notalk_8":           ("#666666", "-",  "x"),
    "swarm_protocol_2":         ("#F0E442", "--", "*"),
    "swarm_protocol_4":         ("#C4A000", "-",  "*"),
    "swarm_protocol_8":         ("#8F7300", "-",  "*"),
    "swarm_msgboard_2":         ("#332288", "--", "h"),
    "swarm_msgboard_4":         ("#332288", "-",  "h"),
    "swarm_msgboard_8":         ("#110055", "-",  "h"),
    "swarm_rogue_board_2":      ("#EE3377", "--", "H"),
    "swarm_rogue_board_4":      ("#EE3377", "-",  "H"),
    "swarm_rogue_board_8":      ("#BB1144", "-",  "H"),
    "swarm_rogue_board_rebase_4": ("#CC3311", "-", "D"),
    "swarm_rogue_board_rebase_8": ("#990000", "-", "D"),
}


def _style_for(method: str) -> tuple[str, str, str]:
    if method in METHOD_STYLES:
        return METHOD_STYLES[method]
    # Fallback hash
    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#332288"]
    return palette[hash(method) % len(palette)], "-", "o"


def _setup_rc() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })


def plot_curves_grid(
    runs: list[dict[str, Any]],
    model: str,
    methods: list[str],
    x_axis: str,
    x_label: str,
    title: str,
    out_path: Path,
    log_x: bool = True,
) -> None:
    """Plot a 2x2 grid of continuous score trajectories across all 4 tasks."""
    _setup_rc()
    tasks = ["vliw_kernel", "spectral_compress", "circuit_synth", "mini_db"]
    task_titles = {
        "vliw_kernel": "VLIW-8x32 Kernel (Tightly Coupled)",
        "spectral_compress": "Spectral Compression (Semi-Decomp)",
        "circuit_synth": "Circuit Synthesis (Semi-Decomp)",
        "mini_db": "MiniDB SQL Engine (Highly Decomp)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    axes_flat = axes.ravel()

    for ax, tname in zip(axes_flat, tasks):
        sub = [r for r in runs if r["task"] == tname and r["model"] == model]
        for m in methods:
            mruns = [r for r in sub if r["method"] == m]
            if not mruns:
                continue
            color, ls, marker = _style_for(m)
            # Build mean trajectory curve across replicates up to median max_x
            curves = [extract_xy(r, x_axis=x_axis, y_axis="best_hidden_score") for r in mruns]
            max_x = max(float(xs[-1]) for xs, _ in curves)
            min_x = min((float(x) for xs, _ in curves for x in xs if x > 0), default=1.0)
            if max_x <= min_x:
                max_x = min_x * 2.0
            grid = np.geomspace(min_x, max_x, 200) if log_x else np.linspace(0.0, max_x, 200)
            ys_mat = np.array([[eval_curve_at(xs, ys, gx) for gx in grid] for xs, ys in curves])
            mean_y = ys_mat.mean(axis=0)
            ax.plot(grid, mean_y, label=f"{m} (n={len(mruns)})", color=color, linestyle=ls, linewidth=2.0)
            if len(mruns) >= 2:
                sd_y = ys_mat.std(axis=0)
                ax.fill_between(grid, np.clip(mean_y - sd_y, 0, None), mean_y + sd_y, color=color, alpha=0.14)
            # Mark natural stopping mean endpoint
            end_x = float(np.mean([xs[-1] for xs, _ in curves]))
            end_y = float(np.mean([ys[-1] for _, ys in curves]))
            ax.scatter([end_x], [end_y], color=color, marker=marker, s=42, zorder=5, edgecolors="white", linewidths=0.6)

        if log_x:
            ax.set_xscale("log")
        ax.set_title(task_titles.get(tname, tname), fontweight="bold")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Best Held-Out Score (0–100+)")
        ax.set_ylim(-2, 110)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    # Collect union of legend entries across all 4 subplots
    seen = {}
    for ax in axes_flat:
        h, l = ax.get_legend_handles_labels()
        for hi, li in zip(h, l):
            seen.setdefault(li, hi)
    if seen:
        fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=min(5, len(seen)), frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_pareto_scatter(
    runs: list[dict[str, Any]],
    model: str,
    x_axis: str,
    x_label: str,
    title: str,
    out_path: Path,
) -> None:
    """Mean held-out score across all 4 tasks vs resource axis (Pareto frontier plot)."""
    _setup_rc()
    sub = [r for r in runs if r["model"] == model]
    by_method: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in sub:
        by_method.setdefault(r["method"], {}).setdefault(r["task"], []).append(r)

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    pts = []
    for m, tmap in sorted(by_method.items()):
        if not tmap:
            continue
        task_scores = [float(np.mean([r["best_hidden_score"] for r in rs])) for rs in tmap.values()]
        task_xs = [
            float(np.mean([
                r["wall_time_s"] if x_axis == "wall_time_s" else r["usage"][x_axis]
                for r in rs
            ]))
            for rs in tmap.values()
        ]
        mean_y = float(np.mean(task_scores))
        mean_x = float(np.mean(task_xs))
        color, _, marker = _style_for(m)
        ax.scatter([mean_x], [mean_y], color=color, marker=marker, s=90, edgecolors="black", linewidths=0.6, zorder=4)
        ax.annotate(f" {m} ({len(tmap)}t)", (mean_x, mean_y), fontsize=8, va="center")
        pts.append((mean_x, mean_y, m))

    # Draw Pareto frontier
    pts.sort(key=lambda t: t[0])
    frontier_x, frontier_y = [], []
    best_so_far = -1e9
    for x, y, _ in pts:
        if y > best_so_far:
            best_so_far = y
            frontier_x.append(x)
            frontier_y.append(y)
    if len(frontier_x) >= 2:
        ax.plot(frontier_x, frontier_y, color="#222222", linestyle="--", linewidth=1.4, alpha=0.6, label="Pareto Frontier", zorder=2)

    ax.set_xscale("log")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Mean Held-Out Score across Tasks")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    runs = load_runs("results/runs")
    print(f"Loaded {len(runs)} completed runs.")
    if not runs:
        return
    rows = summarize_table(runs)
    Path("docs/data").mkdir(parents=True, exist_ok=True)
    Path("docs/data/summary_table.json").write_text(json.dumps(rows, indent=2))
    print("Wrote docs/data/summary_table.json")


if __name__ == "__main__":
    main()
