"""Separation charts (2026-12-06): per-task score / tokens / time by method, plus the cross-task effort contrasts.

Metric (prereg addendum 17): hidden score of the artifact the method itself SUBMITTED (final_hidden_score, after its own
final selection), see analyze_separation.submitted. The old public-selected-checkpoint metric is in site_runs.json as "credited".
Intervals: mean +/- t(0.975, n-1) * sd / sqrt(n) (no interval when n < 2). Every run is also drawn as a dot.
Method colour encodes family only (single agent / sequential fresh sessions / multi-agent); the method name is always
on the axis, so identity never relies on colour. Palette validated with the dataviz skill's validator (light mode).

Usage: uv run python scripts/separation_charts.py [--tasks ...]   -> docs/charts/sep_*.png + docs/data/separation.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from analyze_separation import MODEL, NATURAL, score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs"
CHARTS = ROOT / "docs" / "charts"
DATA = ROOT / "docs" / "data"

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
FAMILY = {"single": "#257de0", "sequential": "#00b894", "multi": "#f47230"}
ORDER = [  # (method key, label, family)
    ("reasoning_low", "single, low effort", "single"),
    ("reasoning_high", "single, high effort", "single"),
    ("reasoning_max", "single, max effort", "single"),
    ("restarts_4", "restarts ×4", "sequential"),
    ("itemloop_all", "for-loop (1 session / item)", "sequential"),
    ("wf_scout_loop", "scout → for-loop", "sequential"),
    ("wf_scout_loop_verify", "scout → for-loop → verify", "sequential"),
    ("subagents_4", "subagents ×4", "multi"),
    ("swarm_notalk_4", "swarm ×4, isolated", "multi"),
    ("swarm_rogue_board_4", "swarm ×4, board", "multi"),
    ("swarm_evo", "swarm ×4, evo-islands", "multi"),
    ("swarm_ledger_4", "swarm ×4, verified ledger", "multi"),
    ("swarm_ledger_adv_4", "swarm ×4, ledger + skeptic", "multi"),
]
TASKS = ["reverse_engineer_v3", "accel_kernels", "kestrel_cc", "superopt_v3", "silicon_isa", "detector_calibration",
         "calib_shift", "catalyst_lab", "riscv_emu_blind", "jq_full_blind", "causal_forensics"]
TITLES = {
    "reverse_engineer_v3": "reverse_engineer_v3: 24 independent functions",
    "accel_kernels": "accel_kernels: 10 kernels for an invented accelerator",
    "kestrel_cc": "kestrel_cc: one compiler, graded on unseen programs",
    "detector_calibration": "detector_calibration: undocumented instrument",
    "silicon_isa": "silicon_isa: undocumented chip, finite bench budget",
    "riscv_emu_blind": "riscv_emu_blind: emulator without visible tests",
    "jq_full_blind": "jq_full_blind: jq CLI without visible tests",
    "causal_forensics": "causal_forensics: data forensics + causal estimates",
    "superopt_v3": "superopt_v3: 16 routines to shorten (no ceiling)",
    "calib_shift": "calib_shift: fraud-score calibration under shift",
    "catalyst_lab": "catalyst_lab: undocumented reactor, 120 shared runs",
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})

T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 12: 2.18, 15: 2.13}


def method_key(m: str) -> str:
    if m.startswith("swarm_evo"):
        return "swarm_evo"
    return re.sub(r"^(swarm_ledger(?:_adv)?_\d+)_b[\d.]+k$", r"\1", m)


def load(task: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = collections.defaultdict(list)
    for f in sorted(RUNS.glob(f"{task}__*/summary.json")):
        s = json.loads(f.read_text())
        if s.get("model") != MODEL or s.get("stop_reason") not in NATURAL or s.get("task") != task:
            continue
        out[method_key(s["method"])].append(s)
    return out


def ci(v: list[float]) -> tuple[float, float]:
    m = st.mean(v)
    if len(v) < 2:
        return m, 0.0
    return m, T975.get(len(v) - 1, 2.0) * st.stdev(v) / math.sqrt(len(v))


def summarize(tasks: list[str]) -> dict:
    out = {}
    for t in tasks:
        cells = load(t)
        base = cells.get("reasoning_high", [])
        bt = st.mean([r["usage"]["weighted_tokens"] for r in base]) if base else None
        bw = st.mean([r["wall_time_s"] for r in base]) if base else None
        rows = []
        for key, label, fam in ORDER:
            rs = cells.get(key, [])
            if not rs:
                continue
            sc = [score(r) for r in rs]
            tok = [r["usage"]["weighted_tokens"] for r in rs]
            wall = [r["wall_time_s"] for r in rs]
            cost = [r["usage"].get("cost_actual_usd") or 0.0 for r in rs]
            m, h = ci(sc)
            rows.append({"method": key, "label": label, "family": fam, "n": len(rs), "scores": sc,
                         "mean": m, "ci95": h, "tokens_mean": st.mean(tok), "wall_mean_s": st.mean(wall),
                         "cost_actual_mean": st.mean(cost),
                         "tokens_x_high": st.mean(tok) / bt if bt else None,
                         "wall_x_high": st.mean(wall) / bw if bw else None})
        out[t] = rows
    return out


def chart_scores(summary: dict, tasks: list[str], path: Path) -> None:
    tasks = [t for t in tasks if summary.get(t)]
    ncol = 2
    nrow = math.ceil(len(tasks) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.9 * nrow), squeeze=False)
    for ax, t in zip(axes.flat, tasks):
        rows = summary[t]
        ys = list(range(len(rows)))[::-1]
        top = max(max(r["scores"]) for r in rows)
        xmax = 100 if top <= 100 else 10 * math.ceil((top + 5) / 10)  # superopt_v3 has no ceiling
        for y, r in zip(ys, rows):
            c = FAMILY[r["family"]]
            ax.scatter(r["scores"], [y] * len(r["scores"]), s=22, color=c, alpha=0.45, linewidths=0, zorder=2)
            if r["n"] >= 3:   # 95% interval of the mean
                ax.plot([max(0, r["mean"] - r["ci95"]), min(xmax, r["mean"] + r["ci95"])], [y, y], color=c, lw=2.5,
                        zorder=3, solid_capstyle="round")
            elif r["n"] == 2:  # t(0.975, 1) = 12.7 makes a 95% interval meaningless; show the two runs' range
                ax.plot([min(r["scores"]), max(r["scores"])], [y, y], color=c, lw=1.2, alpha=0.8, zorder=3,
                        ls=(0, (1, 1.5)))
            ax.scatter([r["mean"]], [y], s=64, color=c, edgecolors=SURFACE, linewidths=2, zorder=4)
            ax.text(xmax + 1, y, f"n={r['n']}", va="center", fontsize=8, color=INK2)
        hi = next((r for r in rows if r["method"] == "reasoning_high"), None)
        if hi:
            ax.axvline(hi["mean"], color=INK2, lw=1, ls=(0, (2, 3)), zorder=1)
        ax.set_yticks(ys)
        ax.set_yticklabels([r["label"] for r in rows], fontsize=9)
        ax.set_xlim(0, xmax)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(TITLES.get(t, t), fontsize=10, loc="left", color=INK)
    for ax in list(axes.flat)[len(tasks):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("hidden score of the submitted artifact")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=7, label=l)
               for l, c in (("single agent", FAMILY["single"]), ("sequential fresh sessions", FAMILY["sequential"]),
                            ("multi-agent", FAMILY["multi"]))]
    handles.append(plt.Line2D([], [], color=INK2, lw=2.5, label="95% interval (n ≥ 3)"))
    handles.append(plt.Line2D([], [], color=INK2, lw=1.2, ls=(0, (1, 1.5)), label="range of 2 runs"))
    handles.append(plt.Line2D([], [], color=INK2, lw=1, ls=(0, (2, 3)), label="single high-effort mean"))
    fig_h = fig.get_size_inches()[1]
    top_in = 0.72  # inches reserved for title + legend, independent of how many task rows there are
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1 - 0.32 / fig_h))
    fig.suptitle("Score by method (small dots: individual runs; large dot: mean)", y=1 - 0.05 / fig_h, fontsize=12,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - top_in / fig_h))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


SHORT = {"reasoning_low": "low", "reasoning_high": "high", "reasoning_max": "max", "restarts_4": "restarts",
         "itemloop_all": "for-loop", "subagents_4": "subagents", "swarm_notalk_4": "swarm (isolated)",
         "swarm_rogue_board_4": "swarm (board)", "swarm_evo": "evo-islands", "wf_scout_loop": "scout→loop",
         "wf_scout_loop_verify": "scout→loop→verify", "swarm_ledger_4": "ledger", "swarm_ledger_adv_4": "ledger+skeptic"}


# Hand placement where the automatic rule collides (reverse_engineer_v3's top-right cluster near 100).
LABEL_NUDGE = {
    ("reverse_engineer_v3", "wf_scout_loop"): (-6, -13),
    ("reverse_engineer_v3", "subagents_4"): (6, -13),
    ("reverse_engineer_v3", "wf_scout_loop_verify"): (4, 7),
    ("reverse_engineer_v3", "itemloop_all"): (-6, 6),
}


def chart_efficiency(summary: dict, tasks: list[str], path: Path) -> None:
    tasks = [t for t in tasks if summary.get(t)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.4 * len(tasks), 3.6), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        rows = [r for r in summary[t] if r["tokens_x_high"]]
        for r in rows:
            c = FAMILY[r["family"]]
            ax.errorbar(r["tokens_x_high"], r["mean"], yerr=(r["ci95"] if r["n"] >= 3 else None), fmt="o", color=c, ms=7,
                        mec=SURFACE, mew=1.5, elinewidth=2, capsize=0, zorder=3)
            short = SHORT.get(r["method"], r["label"])
            # put the label below the point when a close neighbour sits higher, above otherwise
            near_higher = any(o is not r and abs(math.log2(o["tokens_x_high"] / r["tokens_x_high"])) < 0.7
                              and 0 < o["mean"] - r["mean"] < 10 for o in rows)
            dx, dy = (6, -11) if near_higher else (6, 4)
            dx, dy = LABEL_NUDGE.get((t, r["method"]), (dx, dy))
            ax.annotate(short, (r["tokens_x_high"], r["mean"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8, color=INK, ha="left" if dx >= 0 else "right")
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.4, 12)
        ax.set_ylim(0, 105)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("weighted tokens, × single high-effort mean")
        ax.set_title(TITLES.get(t, t).split(":")[0], fontsize=10, loc="left")
    axes[0][0].set_ylabel("hidden score (mean; 95% CI when n ≥ 3)")
    fig.suptitle("What each method's score costs in tokens", y=1.02, fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def effort_contrasts() -> list[dict]:
    """low - high and max - high per task, with Welch 95% intervals, for every task with >= 2 runs per cell."""
    rows = []
    tasks = sorted({f.parent.name.split("__")[0] for f in RUNS.glob("*__reasoning_*__r*/summary.json")})
    for t in tasks:
        cells = load(t)
        hi = [score(r) for r in cells.get("reasoning_high", [])]
        if len(hi) < 2:
            continue
        for key in ("reasoning_low", "reasoning_max"):
            other = [score(r) for r in cells.get(key, [])]
            if len(other) < 2:
                continue
            d = st.mean(other) - st.mean(hi)
            va, vb = st.variance(other) / len(other), st.variance(hi) / len(hi)
            se = math.sqrt(va + vb)
            # Welch-Satterthwaite degrees of freedom (rounded down, at least 1)
            df = max(1, int((va + vb) ** 2 / ((va ** 2 / (len(other) - 1)) + (vb ** 2 / (len(hi) - 1))))) if se > 0 else 1
            rows.append({"task": t, "contrast": key.replace("reasoning_", "") + " - high", "delta": d,
                         "ci95": T975.get(df, 2.0) * se, "n": [len(other), len(hi)]})
    return rows


def chart_effort(rows: list[dict], path: Path) -> None:
    rows = sorted(rows, key=lambda r: (r["contrast"], r["task"]))
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.2))
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        c = FAMILY["single"] if r["contrast"].startswith("max") else "#6a4ce2"
        lo, hi = r["delta"] - r["ci95"], r["delta"] + r["ci95"]
        ax.plot([max(lo, -60), min(hi, 60)], [y, y], color=c, lw=2, solid_capstyle="round")
        xd = max(-59, min(59, r["delta"]))
        ax.scatter([xd], [y], s=48, color=c, edgecolors=SURFACE, linewidths=1.5, zorder=3,
                   marker="o" if xd == r["delta"] else ("<" if r["delta"] < 0 else ">"))
        if xd != r["delta"]:
            ax.text(xd + (3 if r["delta"] < 0 else -3), y + 0.25, f"{r['delta']:+.0f}", fontsize=8, color=INK,
                    ha="left" if r["delta"] < 0 else "right")
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r['task']}  ({r['contrast']}, n={r['n'][0]}/{r['n'][1]})" for r in rows], fontsize=8)
    ax.set_xlim(-60, 60)
    ax.set_xlabel("score difference vs single high effort (Welch 95% interval; ◀ ▶ = beyond ±60)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Reasoning effort: low vs high (violet) and max vs high (blue)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    args = ap.parse_args()
    CHARTS.mkdir(parents=True, exist_ok=True)
    summary = summarize(args.tasks)
    effort = effort_contrasts()
    chart_scores(summary, args.tasks, CHARTS / "sep_scores.png")
    chart_efficiency(summary, ["reverse_engineer_v3", "accel_kernels", "kestrel_cc"], CHARTS / "sep_efficiency.png")
    chart_effort(effort, CHARTS / "sep_effort.png")
    (DATA / "separation.json").write_text(json.dumps({"metric": "submitted-artifact hidden score (addendum 17)", "tasks": summary,
                                                       "effort_contrasts": effort}, indent=1))
    print("wrote", CHARTS / "sep_scores.png", CHARTS / "sep_efficiency.png", CHARTS / "sep_effort.png")


if __name__ == "__main__":
    main()
