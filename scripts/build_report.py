"""Generate publication-grade analysis JSON, 6 consistent-aspect charts, and GitHub Pages report."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from ttc_autoresearch.analysis import estimate_ord_lambda, eval_curve_at, extract_xy

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "results" / "runs"
WAVE1_DIR = ROOT / "results" / "long_horizon_circuit_synth"
CHARTS_DIR = ROOT / "docs" / "charts"
DATA_DIR = ROOT / "docs" / "data"

CHARTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#cbd5e1",
    "legend.fontsize": 8.5,
    "figure.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "savefig.dpi": 200,
})

METHOD_COLORS: dict[str, str] = {
    "reasoning_low": "#64748b",
    "reasoning_high": "#2563eb",
    "reasoning_max": "#7c3aed",
    "reasoning_witness_high_102": "#0891b2",
    "continue_2": "#0ea5e9",
    "restarts_2": "#10b981",
    "restarts_4": "#059669",
    "elo_upfront_medium": "#f59e0b",
    "elo_tool_medium": "#d97706",
    "swarm_rogue_board_4": "#dc2626",
    "swarm_rogue_board_rebase_4": "#e11d48",
    "swarm_elo_seeded_4": "#ea580c",
    "swarm_rogue_board_witness_4_102": "#be123c",
    "swarm_artifacts_only_4": "#9333ea",
    "swarm_phase_barrier_4": "#059669",
    "swarm_hetero_max_4": "#4f46e5",
    "swarm_notalk_4": "#475569",
    "swarm_msgboard_4": "#b91c1c",
    "swarm_protocol_4": "#991b1b",
    "subagents_4": "#0d9488",
    "glm54_reasoning_high": "#16a34a",
    "glm54_reasoning_max": "#15803d",
    "glm54_restarts_2": "#65a30d",
}

METHOD_LABELS: dict[str, str] = {
    "reasoning_low": "Single: reasoning=low",
    "reasoning_high": "Single: reasoning=high",
    "reasoning_max": "Single: reasoning=max",
    "reasoning_witness_high_102": "Single: high + witness(>=102)",
    "continue_2": "Single: Continue. x2",
    "restarts_2": "Single: Restarts x2",
    "restarts_4": "Single: Restarts x4",
    "elo_upfront_medium": "Single: Elo Upfront (med)",
    "elo_tool_medium": "Single: Elo Tool (med)",
    "swarm_rogue_board_4": "Swarm (N=4): Rogue Blackboard",
    "swarm_rogue_board_rebase_4": "Swarm (N=4): Rogue + Rebase",
    "swarm_elo_seeded_4": "Swarm (N=4): Elo-Seeded",
    "swarm_rogue_board_witness_4_102": "Swarm (N=4): Rogue + Witness(>=102)",
    "swarm_artifacts_only_4": "Swarm (N=4): Artifacts-Only",
    "swarm_phase_barrier_4": "Swarm (N=4): Phase-Barrier (Iso->Int)",
    "swarm_hetero_max_4": "Swarm (N=4): Hetero-Max",
    "swarm_notalk_4": "Swarm (N=4): No-Talk (Indep.)",
    "swarm_msgboard_4": "Swarm (N=4): Message Board",
    "swarm_protocol_4": "Swarm (N=4): Park Protocol",
    "subagents_4": "Subagents (N=4): Hierarchical",
    "glm54_reasoning_high": "GLM-5.4: reasoning=high",
    "glm54_reasoning_max": "GLM-5.4: reasoning=max",
    "glm54_restarts_2": "GLM-5.4: Restarts x2",
}


def count_sse_drops(run_dir: Path) -> int:
    t = run_dir / "transcript.jsonl"
    if not t.exists():
        return 0
    drops = 0
    for line in t.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("type") == "llm" and r.get("finish_reason") is None:
            drops += 1
    return drops


def parse_physical_metric(run: dict[str, Any]) -> dict[str, Any]:
    task = run["task"]
    curve = run.get("curve") or []
    best_pt = max(curve, key=lambda c: c.get("hidden_score", -1.0)) if curve else {}
    summ = str(best_pt.get("summary", ""))
    out: dict[str, Any] = {"summary": summ}
    if task == "vliw_kernel":
        m34 = re.search(r"34x48:(\d+)", summ)
        m22 = re.search(r"22x32:(\d+)", summ)
        m14 = re.search(r"14x16:(\d+)", summ)
        if m34:
            cyc = int(m34.group(1))
            out["cycles_34x48"] = cyc
            out["speedup_34x48"] = round(85087.0 / max(cyc, 1), 1)
            out["physical_str"] = f"{cyc:,}c ({85087.0/max(cyc,1):.1f}x)"
        if m22:
            out["cycles_22x32"] = int(m22.group(1))
        if m14:
            out["cycles_14x16"] = int(m14.group(1))
    elif task == "spectral_compress":
        hid = float(run.get("best_hidden_score", 0.0))
        # Score 100 = 50% size reduction vs lzma -6 (2.0x smaller)
        pct_smaller = 0.5 * hid
        out["pct_smaller_than_lzma"] = round(pct_smaller, 1)
        out["physical_str"] = f"-{pct_smaller:.1f}% vs lzma"
    elif task == "circuit_synth":
        parts = re.findall(r"(gf2_linear|sbox|arithmetic):([\d.]+)", summ)
        for k, v in parts:
            out[k] = float(v)
        if parts:
            out["physical_str"] = ", ".join(f"{k[:3]}:{float(v):.0f}" for k, v in parts)
    elif task == "mini_db":
        m = re.search(r"hid=[\d.]+ \((\d+/\d+)\)", summ)
        out["physical_str"] = f"{m.group(1)} hid" if m else f"{run.get('best_hidden_score',0):.1f}"
    return out


def load_dataset(root: Path, wave_label: str) -> list[dict[str, Any]]:
    rows = []
    if not root.exists():
        return rows
    for p in sorted(root.glob("*/summary.json")):
        d = json.loads(p.read_text())
        if d.get("llm_calls", 0) == 0:
            continue
        # Exclude trivial early-halted stubs (<15 calls & score near baseline)
        if d.get("llm_calls", 0) < 15 and d.get("best_hidden_score", 0.0) < 5.0:
            continue
        d["_dir"] = str(p.parent)
        d["_wave"] = wave_label
        d["_effort"] = str((d.get("config") or {}).get("effort", "high"))
        if d["_effort"] != "high" and not str(d.get("method", "")).startswith("reasoning_") and not str(d.get("method", "")).endswith(f"_e{d['_effort']}"):
            d["method"] = f"{d['method']}_e{d['_effort']}"
        d["_sse_drops"] = count_sse_drops(p.parent)
        d["_phys"] = parse_physical_metric(d)
        rows.append(d)
    return rows


def _fmt_usd(x: float, _pos: Any = None) -> str:
    if x >= 1.0:
        return f"${x:g}"
    if x >= 0.1:
        return f"${x:.2f}".rstrip("0").rstrip(".")
    return f"${x:.3f}".rstrip("0").rstrip(".")


def set_uniform_log_xlim(ax: plt.Axes, values: list[float], target_decades: float = 1.9, right_pad_factor: float = 1.25, is_usd: bool = False) -> None:
    pos = [v for v in values if v > 0]
    if not pos:
        return
    xmax = max(pos) * right_pad_factor
    xmin = xmax / (10.0 ** target_decades)
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    if is_usd:
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_usd))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())


def style_key(run: dict[str, Any]) -> str:
    if run["model"].startswith("zai/"):
        return f"glm54_{run['method']}"
    return run["method"]


def plot_fig1_vliw_4panel(wave2: list[dict[str, Any]]) -> None:
    runs = [r for r in wave2 if r["task"] == "vliw_kernel"]
    if not runs:
        return
    order = [
        ("ds/deepseek-flash", "reasoning_low"),
        ("ds/deepseek-flash", "reasoning_high"),
        ("ds/deepseek-flash", "restarts_2"),
        ("ds/deepseek-flash", "reasoning_max"),
        ("ds/deepseek-flash", "swarm_notalk_4"),
        ("ds/deepseek-flash", "swarm_rogue_board_4"),
        ("ds/deepseek-flash", "swarm_hetero_max_4"),
        ("ds/deepseek-flash", "swarm_rogue_board_witness_4_102"),
        ("zai/glm-5.4", "reasoning_high"),
    ]
    selected = []
    for mod, meth in order:
        for r in runs:
            if r["model"] == mod and r["method"] == meth:
                selected.append(r)
                break

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), sharey=True)
    panels = [
        ("weighted_tokens", "CAISI Weighted Tokens (log scale)", lambda x: x, 1.85),
        ("cost_list_usd", "Official List Price USD (log scale)", lambda x: x, 1.85),
        ("cost_actual_usd", "Actual InferHub Cost USD (log scale)", lambda x: x, 1.85),
        ("wall_time_s", "Active Wall-Clock Time (minutes, log scale)", lambda x: x / 60.0, 1.85),
    ]

    for idx, (x_key, xlabel, x_scale, decades) in enumerate(panels):
        ax = axes[idx // 2][idx % 2]
        all_end_x = []
        for r in selected:
            sk = style_key(r)
            color = METHOD_COLORS.get(sk, "#334155")
            label = METHOD_LABELS.get(sk, sk)
            xs, ys = extract_xy(r, x_axis=x_key, y_axis="best_hidden_score")
            xs = x_scale(xs)
            # Filter out x=0 for log plot
            mask = xs > 0
            if not np.any(mask):
                continue
            xp, yp = xs[mask], ys[mask]
            all_end_x.append(float(xp[-1]))
            lw = 2.6 if r["method"] in ("reasoning_max", "swarm_notalk_4", "swarm_rogue_board_4") else 1.8
            ls = "--" if r["model"].startswith("zai/") else ("-." if r["method"] in ("restarts_2", "swarm_hetero_max_4") else "-")
            ax.step(xp, yp, where="post", color=color, linewidth=lw, linestyle=ls, label=label, alpha=0.92)
            ax.scatter([xp[-1]], [yp[-1]], color=color, s=38, zorder=5, edgecolors="white", linewidth=0.7)

        # Horizontal reference band for int32 representation wall (~97.8-98.9)
        ax.axhspan(97.7, 99.0, color="#fef2f2", alpha=0.75, zorder=0)
        ax.axhline(97.85, color="#ef4444", linestyle=":", linewidth=1.0, alpha=0.75)
        ax.axhline(101.55, color="#7c3aed", linestyle=":", linewidth=1.0, alpha=0.7)

        set_uniform_log_xlim(ax, all_end_x, target_decades=decades, right_pad_factor=1.35, is_usd=("cost" in x_key))
        ax.set_ylim(78, 105.5)
        ax.set_xlabel(xlabel)
        ax.grid(True, which="major", alpha=0.7)
        if idx % 2 == 0:
            ax.set_ylabel("Held-Out VLIW Kernel Score (4 hidden shapes)")
        if idx == 0:
            ax.annotate("int32 wall (~2,110-2,205c)\nALL 6 talking swarms + GLM-5.4",
                        xy=(4.2e5, 97.9), xytext=(7e4, 85.5),
                        fontsize=8, color="#b91c1c",
                        arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.0),
                        bbox=dict(boxstyle="round,pad=0.3", fc="#fff1f2", ec="#fecdd3"))
            ax.annotate("swarm_notalk:4 (103.0 / 1,791c!)\n& reasoning:max (101.5 / 1,890c)",
                        xy=(9.65e5, 101.55), xytext=(1.1e5, 102.6),
                        fontsize=8, fontweight="bold", color="#334155",
                        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1),
                        bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1"))
        if idx == 3:
            ax.annotate("35-min silent J-curve\nbefore SWAR breakthrough",
                        xy=(42.0, 101.5), xytext=(2.8, 84.5),
                        fontsize=8, color="#6d28d9",
                        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.0),
                        bbox=dict(boxstyle="round,pad=0.25", fc="#f5f3ff", ec="#ddd6fe"))

        # Secondary physical right y-axis on right column
        if idx % 2 == 1:
            ax2 = ax.twinx()
            ax2.set_ylim(78, 105.5)
            ticks = [85, 92.2, 97.9, 101.5, 103.0]
            labels = ["~3,450c (25x)", "2,699c (32x)", "2,201c (39x)", "1,890c (45x)", "1,791c (48x)"]
            ax2.set_yticks(ticks)
            ax2.set_yticklabels(labels, fontsize=8, color="#475569")
            ax2.set_ylabel("Hidden 34x48 Cycles (Speedup vs Scalar)", color="#475569", fontsize=9)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, fontsize=8.3)
    fig.suptitle(
        "VLIW SIMD Kernel: Isolated swarm_notalk:4 (103.0) & Single reasoning=max (101.5) Shatter the int32 Wall That Traps All 6 Talking Swarms",
        y=0.922, fontsize=11.8, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.895])
    out = CHARTS_DIR / "fig1_vliw_4panel_curves.png"
    fig.savefig(out)
    plt.close(fig)


def plot_fig2_multitask_reasoning(wave2: list[dict[str, Any]]) -> None:
    tasks = [
        ("vliw_kernel", "VLIW SIMD Kernel (Tightly Coupled)", (75, 104)),
        ("spectral_compress", "Spectral Lossless Codec (Semi-Decomp.)", (70, 98)),
        ("circuit_synth", "Boolean/GF(2) Circuit Synth (Semi-Decomp.)", (40, 84)),
        ("mini_db", "Transactional SQL Engine (Saturated Control)", (50, 112)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    for idx, (task, title, ylim) in enumerate(tasks):
        ax = axes[idx // 2][idx % 2]
        truns = [r for r in wave2 if r["task"] == task and r["model"] == "ds/deepseek-flash" and r["method"].startswith("reasoning_")]
        all_end_x = []
        seen_labels = set()
        for r in sorted(truns, key=lambda z: ({"reasoning_low": 0, "reasoning_high": 1, "reasoning_max": 2}.get(z["method"], 9), z["run_id"])):
            m = r["method"]
            if m == "reasoning_witness_high_102":
                continue
            color = METHOD_COLORS.get(m, "#334155")
            lbl = METHOD_LABELS.get(m, m)
            if lbl in seen_labels:
                lbl = None
            else:
                seen_labels.add(lbl)
            xs, ys = extract_xy(r, x_axis="weighted_tokens", y_axis="best_hidden_score")
            mask = xs > 0
            if not np.any(mask):
                continue
            xp, yp = xs[mask], ys[mask]
            all_end_x.append(float(xp[-1]))
            ax.step(xp, yp, where="post", color=color, linewidth=2.2, label=lbl, alpha=0.9)
            ax.scatter([xp[-1]], [yp[-1]], color=color, s=42, zorder=5, edgecolors="white", linewidth=0.7)
            phys = r["_phys"].get("physical_str", "")
            ax.annotate(f"{yp[-1]:.1f}" + (f" ({phys})" if phys and task == "vliw_kernel" else ""),
                        xy=(xp[-1], yp[-1]), xytext=(4, 2), textcoords="offset points",
                        fontsize=7.8, color=color, fontweight="bold")
        set_uniform_log_xlim(ax, all_end_x, target_decades=1.7, right_pad_factor=1.55)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_xlabel("CAISI Weighted Tokens (log scale)")
        ax.set_ylabel("Held-Out Score")
        ax.grid(True, alpha=0.7)
        if task == "mini_db":
            ax.axhline(107.0, color="#94a3b8", linestyle=":", linewidth=1.2)
            ax.text(0.05, 0.90, "Ceiling=107.0 (low wins on cost & time!)",
                    transform=ax.transAxes, fontsize=8.5, color="#475569",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1"))

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=3, fontsize=9.5)
    fig.suptitle(
        "Reasoning Effort Scaling (DeepSeek V4.1 Flash): Monotonic Gains on All 3 Unsaturated Tasks, Saturation Inversion on MiniDB",
        y=0.94, fontsize=12, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.915])
    fig.savefig(CHARTS_DIR / "fig2_multitask_reasoning_scaling.png")
    plt.close(fig)


def plot_fig3_dual_pareto(wave2: list[dict[str, Any]], wave1: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.5))
    vliw_clean = [
        r for r in wave2
        if r["task"] == "vliw_kernel" and r["best_hidden_score"] > 80.0
    ]
    cs_clean = (
        [r for r in wave1 if r["method"] != "reasoning_none"]
        + [r for r in wave2 if r["task"] == "circuit_synth" and r["best_hidden_score"] > 50.0]
    )
    datasets = [
        ("VLIW SIMD Kernel (Wave 2, Clean Completed Runs)", vliw_clean, (89.5, 103.5)),
        ("Circuit Synthesis (Wave 1 + Wave 2)", cs_clean, (61.5, 81.2)),
    ]

    # Manual clean label offsets by short key to avoid any overlap
    vliw_offsets = {
        "reasoning_low": (6, -12),
        "reasoning_high": (-10, 8),
        "reasoning_max": (-18, 9),
        "reasoning_witness_high_102": (6, -11),
        "swarm_rogue_board_4": (6, 6),
        "swarm_rogue_board_witness_4_102": (-120, 12),
        "swarm_rogue_board_rebase_4": (6, 10),
        "swarm_elo_seeded_4": (-20, -18),
        "glm54_reasoning_high": (-14, -18),
        "glm54_reasoning_max": (6, -14),
        "glm54_restarts_2": (-10, 10),
    }
    cs_offsets = {
        ("wave2", "reasoning_low"): (7, -4),
        ("wave2", "reasoning_high"): (-42, 6),
        ("wave2", "reasoning_max"): (7, 4),
        ("wave1", "reasoning_low"): (7, -11),
        ("wave1", "reasoning_high"): (-36, -14),
        ("wave1", "continue_2"): (7, 8),
        ("wave1", "restarts_2"): (7, -4),
        ("wave1", "elo_upfront_medium"): (7, -11),
        ("wave1", "elo_tool_medium"): (7, -4),
        ("wave1", "swarm_rogue_board_4"): (-95, 10),
    }

    for row_idx, (title_prefix, subset, ylim) in enumerate(datasets):
        for col_idx, (x_key, xlabel, x_scale) in enumerate([
            ("wall_time_s", "Active Wall-Clock Time (minutes)", lambda v: v / 60.0),
            ("cost_list_usd", "Official List Price (USD, log scale)", lambda v: v),
        ]):
            ax = axes[row_idx][col_idx]
            pts = []
            for r in subset:
                sk = style_key(r)
                color = METHOD_COLORS.get(sk, "#475569")
                x_val = x_scale(r["wall_time_s"] if x_key == "wall_time_s" else r["usage"][x_key])
                y_val = float(r["best_hidden_score"])
                marker = "^" if "swarm" in r["method"] else ("s" if r["model"].startswith("zai/") else "o")
                if r["_wave"] == "wave1":
                    marker = "D" if "swarm" not in r["method"] else "^"
                ax.scatter([x_val], [y_val], color=color, marker=marker, s=78, edgecolors="white", linewidth=0.9, zorder=5)
                short = (
                    METHOD_LABELS.get(sk, sk)
                    .replace("Single: ", "")
                    .replace("Swarm (N=4): ", "Swarm: ")
                    .replace("reasoning=", "")
                )
                if r["_wave"] == "wave1":
                    short += " [W1]"
                if row_idx == 0:
                    if col_idx == 1 and sk == "glm54_reasoning_high":
                        dx, dy = (-52, -16)
                    elif col_idx == 1 and sk == "swarm_elo_seeded_4":
                        dx, dy = (-2, -20)
                    else:
                        dx, dy = vliw_offsets.get(sk, (6, 4))
                else:
                    if col_idx == 1 and r["method"] == "swarm_rogue_board_4":
                        dx, dy = (-15, -18)
                    elif col_idx == 0 and r["method"] == "swarm_rogue_board_4":
                        dx, dy = (-140, 10)
                    else:
                        dx, dy = cs_offsets.get((r["_wave"], r["method"]), (6, 4))
                ax.annotate(
                    f"{short} ({y_val:.1f})",
                    xy=(x_val, y_val),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.6,
                    fontweight="bold" if r["method"] in ("reasoning_max", "swarm_rogue_board_4") else "normal",
                    color=color,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.5, alpha=0.5) if abs(dx) > 12 or abs(dy) > 10 else None,
                )
                pts.append((x_val, y_val))

            pts.sort(key=lambda t: t[0])
            frontier = []
            best_y = -1e9
            for x, y in pts:
                if y > best_y:
                    frontier.append((x, y))
                    best_y = y
            if len(frontier) >= 2:
                fx, fy = zip(*frontier)
                ax.plot(fx, fy, color="#0f172a", linestyle="--", linewidth=1.4, alpha=0.65, label="Pareto Frontier", zorder=3)

            ax.set_title(f"{title_prefix}\n{xlabel} vs. Hidden Score")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Held-Out Score")
            ax.grid(True, alpha=0.7)
            if col_idx == 1:
                set_uniform_log_xlim(ax, [p[0] for p in pts], target_decades=1.5, right_pad_factor=1.8, is_usd=True)
            else:
                ax.set_xlim(0, max(p[0] for p in pts) * 1.25)
            ax.set_ylim(*ylim)
            ax.legend(loc="lower right", fontsize=8.2)

    fig.suptitle(
        "Dual Global Pareto Frontiers: Wall-Clock Speed vs. Compute Cost (Circles=Single, Triangles=Swarm N=4, Squares=GLM-5.4)",
        y=0.985, fontsize=12, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(CHARTS_DIR / "fig3_dual_pareto_frontiers.png")
    plt.close(fig)


def plot_fig4_ord_lambda_and_ablations(wave2: list[dict[str, Any]], wave1: list[dict[str, Any]]) -> dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 7.2))

    # Left panel: Ord's lambda across swarms vs single-agent baselines
    vliw_single_high = [r for r in wave2 if r["task"] == "vliw_kernel" and r["model"] == "ds/deepseek-flash" and r["method"] == "reasoning_high"]
    vliw_single_max = [r for r in wave2 if r["task"] == "vliw_kernel" and r["model"] == "ds/deepseek-flash" and r["method"] == "reasoning_max"]
    cs_w1_singles = [r for r in wave1 if r["method"] in ("reasoning_high", "continue_2", "restarts_2")]

    lam_records = []
    comparisons = [
        ("VLIW No-Talk Swarm (N=4)\nvs. Single max", vliw_single_max,
         [r for r in wave2 if r["task"] == "vliw_kernel" and r["method"] == "swarm_notalk_4"], 4),
        ("VLIW Rogue Swarm (N=4)\nvs. Single max", vliw_single_max,
         [r for r in wave2 if r["task"] == "vliw_kernel" and r["method"] == "swarm_rogue_board_4"], 4),
        ("VLIW Hetero-Max Swarm (N=4)\nvs. Single max", vliw_single_max,
         [r for r in wave2 if r["task"] == "vliw_kernel" and r["method"] == "swarm_hetero_max_4"], 4),
        ("VLIW Subagents (N=4)\nvs. Single max", vliw_single_max,
         [r for r in wave2 if r["task"] == "vliw_kernel" and r["method"] == "subagents_4"], 4),
        ("VLIW Rebase Swarm (N=4)\nvs. Single high", vliw_single_high,
         [r for r in wave2 if r["task"] == "vliw_kernel" and r["method"] == "swarm_rogue_board_rebase_4"], 4),
        ("Spectral Artifacts-Only (N=4)\nvs. Single max",
         [r for r in wave2 if r["task"] == "spectral_compress" and r["model"] == "ds/deepseek-flash" and r["method"] == "reasoning_max"],
         [r for r in wave2 if r["task"] == "spectral_compress" and r["method"] == "swarm_artifacts_only_4"], 4),
        ("Spectral No-Talk Swarm (N=4)\nvs. Single max",
         [r for r in wave2 if r["task"] == "spectral_compress" and r["model"] == "ds/deepseek-flash" and r["method"] == "reasoning_max"],
         [r for r in wave2 if r["task"] == "spectral_compress" and r["method"] == "swarm_notalk_4"], 4),
        ("Spectral Rogue Swarm (N=4)\nvs. Single max",
         [r for r in wave2 if r["task"] == "spectral_compress" and r["model"] == "ds/deepseek-flash" and r["method"] == "reasoning_max"],
         [r for r in wave2 if r["task"] == "spectral_compress" and r["method"] == "swarm_rogue_board_4"], 4),
    ]
    for label, base, team, N in comparisons:
        if not base or not team:
            continue
        est = estimate_ord_lambda(base, team, team_size=N, x_axis="weighted_tokens", y_axis="best_hidden_score")
        lam_val = est.get("lambda") if est.get("lambda") is not None else est.get("lambda_lower_bound")
        lam_records.append({"label": label, "est": est, "val": lam_val})

    y_pos = np.arange(len(lam_records))
    vals = [r["val"] if r["val"] is not None else 0.0 for r in lam_records]
    colors = ["#dc2626" if (v < 0.5) else "#ea580c" for v in vals]
    bars = ax1.barh(y_pos, vals, color=colors, height=0.55, edgecolor="#1e293b", linewidth=0.7, alpha=0.88)
    ax1.axvline(1.0, color="#16a34a", linestyle="--", linewidth=1.6, label="lambda = 1.0 (zero coord. tax)")
    ax1.axvline(0.0, color="#94a3b8", linestyle="-", linewidth=0.9)
    ax1.axvspan(0.5, 0.9, color="#fef9c3", alpha=0.5, label="Ord (2026) / Paradigm 3 range (0.5-0.9)")
    for i, rec in enumerate(lam_records):
        v = rec["val"]
        is_lb = rec["est"].get("exceeds_baseline_ceiling", False)
        txt = f"{'>=' if is_lb else ''}{v:.2f}"
        if rec["est"].get("token_overhead_ratio"):
            txt += f" ({rec['est']['token_overhead_ratio']:.1f}x tok)"
        ax1.text(max(v, 0.02) + 0.03, i, txt, va="center", fontsize=8.5, fontweight="bold", color="#1e293b")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r["label"] for r in lam_records], fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.55, 1.45)
    ax1.set_xlabel("Ord's Stepping-on-Toes Parameter  lambda  (weighted tokens)")
    ax1.set_title("Swarm Token Efficiency (Ord's lambda < 1 Everywhere)")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(True, axis="x", alpha=0.7)

    # Right panel: VLIW causal ablation ladder with physical cycles
    vliw_runs = [r for r in wave2 if r["task"] == "vliw_kernel"]
    ladder_spec = [
        ("ds/deepseek-flash", "reasoning_low", "DS: low"),
        ("ds/deepseek-flash", "reasoning_witness_high_102", "DS: high + witness(>=102)"),
        ("ds/deepseek-flash", "continue_2", "DS: Continue. x2"),
        ("zai/glm-5.4", "reasoning_high", "GLM-5.4: high ($0.026)"),
        ("ds/deepseek-flash", "elo_upfront_medium", "DS: Elo Upfront (med)"),
        ("zai/glm-5.4", "reasoning_max", "GLM-5.4: max ($0.029)"),
        ("ds/deepseek-flash", "swarm_elo_seeded_4", "DS: Elo-Seeded Swarm (N=4)"),
        ("ds/deepseek-flash", "swarm_rogue_board_rebase_4", "DS: Rebase Swarm (N=4)"),
        ("ds/deepseek-flash", "reasoning_high", "DS: high"),
        ("ds/deepseek-flash", "swarm_artifacts_only_4", "DS: Artifacts-Only Swarm (N=4)"),
        ("ds/deepseek-flash", "subagents_4", "DS: Subagents (N=4)"),
        ("ds/deepseek-flash", "swarm_hetero_max_4", "DS: Hetero-Max Swarm (N=4)"),
        ("ds/deepseek-flash", "swarm_rogue_board_witness_4_102", "DS: Witness Swarm (N=4)"),
        ("ds/deepseek-flash", "swarm_rogue_board_4", "DS: Rogue Swarm (N=4)"),
        ("ds/deepseek-flash", "restarts_2", "DS: Restarts x2 (ALU offload)"),
        ("ds/deepseek-flash", "reasoning_max", "DS: max (16-bit SWAR)"),
        ("ds/deepseek-flash", "swarm_notalk_4", "DS: No-Talk Swarm (16-bit SWAR)"),
    ]
    ladder = []
    for mod, meth, lbl in ladder_spec:
        for r in vliw_runs:
            if r["model"] == mod and r["method"] == meth:
                ladder.append((lbl, r))
                break
    y2 = np.arange(len(ladder))
    scores = [r["best_hidden_score"] for _, r in ladder]
    c2 = [METHOD_COLORS.get(style_key(r), "#475569") for _, r in ladder]
    ax2.barh(y2, scores, color=c2, height=0.6, edgecolor="#1e293b", linewidth=0.7, alpha=0.9)
    ax2.axvline(97.86, color="#ef4444", linestyle=":", linewidth=1.2, label="int32 wall (2,201c)")
    for i, (lbl, r) in enumerate(ladder):
        phys = r["_phys"].get("physical_str", "")
        wt = r["usage"]["weighted_tokens"] / 1e3
        ax2.text(r["best_hidden_score"] + 0.15, i, f"{r['best_hidden_score']:.1f} | {phys} | {wt:.0f}k wTok",
                 va="center", fontsize=8.0, fontweight="bold" if r["method"] in ("reasoning_max", "swarm_notalk_4") else "normal")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[0] for x in ladder], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(88, 113.5)
    ax2.set_xlabel("Held-Out VLIW Score (with 34x48 cycles & speedup)")
    ax2.set_title("VLIW Causal Ablation Ladder: Depth vs. Scale")
    ax2.grid(True, axis="x", alpha=0.7)

    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "fig4_ord_lambda_and_ablations.png")
    plt.close(fig)
    return {"ord_lambda": [{"label": r["label"].replace("\n", " "), **r["est"]} for r in lam_records]}


def plot_fig5_swarm_anatomy(wave2: list[dict[str, Any]], wave1: list[dict[str, Any]]) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.2, 8.2))

    # Top panel: Circuit Synth Wave 1 (Constructive specialization + bug catch)
    cs_swarm = next((r for r in wave1 if r["method"] == "swarm_rogue_board_4"), None)
    cs_high = next((r for r in wave1 if r["method"] == "reasoning_high"), None)
    if cs_swarm and cs_high:
        xs_s, ys_s = extract_xy(cs_swarm, "wall_time_s", "best_hidden_score")
        xs_h, ys_h = extract_xy(cs_high, "wall_time_s", "best_hidden_score")
        ax1.step(xs_s / 60.0, ys_s, where="post", color="#dc2626", lw=2.3, label="Swarm N=4 Rogue Blackboard (2.05M wTok, $1.01)")
        ax1.step(xs_h / 60.0, ys_h, where="post", color="#2563eb", lw=2.0, linestyle="--", label="Single reasoning=high (406k wTok, $0.21)")
        bb_path = Path(cs_swarm["_dir"]) / "blackboard.jsonl"
        if bb_path.exists():
            arts = [json.loads(l) for l in bb_path.read_text().splitlines() if l.strip()]
            art_idx = 0
            for ev in arts:
                t_m = float(ev.get("t", 0.0)) / 60.0
                if ev.get("type") == "artifact" and ev.get("new_best"):
                    sc = float(ev.get("pub_score", 0.0))
                    ax1.scatter([t_m], [sc], color="#b91c1c", s=45, zorder=6)
                    dy = 8 if art_idx % 2 == 0 else -14
                    ax1.annotate(f"{ev['id']} (@{ev['author']})", xy=(t_m, sc), xytext=(0, dy),
                                 textcoords="offset points", ha="center", fontsize=7.5, color="#991b1b")
                    art_idx += 1
                elif ev.get("type") == "signal" and ev.get("kind") == "DISPROVED" and "XNOR" in str(ev.get("note", "")).upper():
                    ax1.axvline(t_m, color="#16a34a", linestyle=":", lw=1.3)
                    ax1.text(t_m + 0.5, 48, f"@{ev['author']} DISPROVED bug\n(XNOR(a,1)=a caught!)", fontsize=8, color="#15803d",
                             bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdf4", ec="#bbf7d0"))
        ax1.set_title("Constructive Swarm (Semi-Decomposable Circuit Synth): Verified Artifacts ART-1..ART-7 + Peer Bug Verification Buy Wall-Clock Speed")
        ax1.set_xlabel("Active Wall-Clock Time (minutes)")
        ax1.set_ylabel("Held-Out Score")
        ax1.set_ylim(20, 85)
        ax1.legend(loc="lower right")
        ax1.grid(True, alpha=0.7)

    # Bottom panel: VLIW Wave 2 (Split-Channel Verification Asymmetry & False-Floor Groupthink vs reasoning:max SWAR)
    vl_swarm = next((r for r in wave2 if r["task"] == "vliw_kernel" and r["method"] == "swarm_rogue_board_4"), None)
    vl_rebase = next((r for r in wave2 if r["task"] == "vliw_kernel" and r["method"] == "swarm_rogue_board_rebase_4"), None)
    vl_max = next((r for r in wave2 if r["task"] == "vliw_kernel" and r["method"] == "reasoning_max"), None)
    if vl_swarm and vl_max:
        xs_s, ys_s = extract_xy(vl_swarm, "wall_time_s", "best_hidden_score")
        xs_m, ys_m = extract_xy(vl_max, "wall_time_s", "best_hidden_score")
        ax2.step(xs_s / 60.0, ys_s, where="post", color="#dc2626", lw=2.3, label="Swarm N=4 Rogue Blackboard (2.38M wTok, 98.9 hid / 2,110c)")
        if vl_rebase:
            xs_r, ys_r = extract_xy(vl_rebase, "wall_time_s", "best_hidden_score")
            ax2.step(xs_r / 60.0, ys_r, where="post", color="#e11d48", lw=1.8, linestyle="-.", label="Swarm N=4 Rogue + Rebase (1.84M wTok, 97.8 hid / 2,202c)")
        ax2.step(xs_m / 60.0, ys_m, where="post", color="#7c3aed", lw=2.5, label="Single reasoning=max (965k wTok, 101.5 hid / 1,890c via 16-bit SWAR)")
        bb_path = Path(vl_swarm["_dir"]) / "blackboard.jsonl"
        if bb_path.exists():
            for l in bb_path.read_text().splitlines():
                ev = json.loads(l)
                t_m = float(ev.get("t", 0.0)) / 60.0
                if ev.get("type") == "signal" and ev.get("kind") == "DISPROVED" and ("floor" in str(ev.get("note", "")).lower() or "42" in str(ev.get("note", ""))):
                    ax2.axvline(t_m, color="#dc2626", linestyle=":", lw=1.2, alpha=0.8)
            ax2.annotate("Split-channel asymmetry:\nVerified 99.4 pub + unverified\n'FLOOR CONFIRMED' DISPROVED\nprunes orthogonal search",
                         xy=(38.0, 98.8), xytext=(5.0, 62.0), fontsize=8.2, color="#991b1b",
                         arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1),
                         bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fecaca"))
        ax2.annotate("Single reasoning=max\n35-min silent design ->\n16-bit SWAR leap (101.5)",
                     xy=(42.0, 101.5), xytext=(52.0, 74.0), fontsize=8.2, fontweight="bold", color="#6d28d9",
                     arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.1),
                     bbox=dict(boxstyle="round,pad=0.3", fc="#f5f3ff", ec="#ddd6fe"))
        ax2.set_title("Coupled Research Task (VLIW Kernel): False-Floor Groupthink on Verified Blackboard vs. Single-Agent Deep Representation Shift")
        ax2.set_xlabel("Active Wall-Clock Time (minutes)")
        ax2.set_ylabel("Held-Out Score")
        ax2.set_ylim(-5, 106)
        ax2.legend(loc="lower right", fontsize=8.3)
        ax2.grid(True, alpha=0.7)

    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "fig5_swarm_anatomy_comparison.png")
    plt.close(fig)


def plot_fig6_generalization_and_saturation(wave2: list[dict[str, Any]], wave1: list[dict[str, Any]]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8))

    # Left: Public vs Held-Out Generalization Scatter
    task_colors = {
        "vliw_kernel": "#7c3aed",
        "spectral_compress": "#2563eb",
        "circuit_synth": "#ea580c",
        "mini_db": "#10b981",
    }
    all_runs = [r for r in (wave2 + wave1) if r["best_public_score"] > 50]
    for task, col in task_colors.items():
        pts = [r for r in all_runs if r["task"] == task]
        if not pts:
            continue
        ax1.scatter([r["best_public_score"] for r in pts], [r["best_hidden_score"] for r in pts],
                    color=col, s=62, alpha=0.85, edgecolors="white", linewidth=0.7, label=f"{task} (n={len(pts)})")
    ax1.plot([60, 110], [60, 110], color="#94a3b8", linestyle="--", lw=1.2, label="y = x (perfect generalization)")
    # Highlight notable gaps
    for r in all_runs:
        gap = r["best_public_score"] - r["best_hidden_score"]
        if gap >= 2.0:
            ax1.annotate(f"{r['task'][:4]}:{r['method'].replace('reasoning_', '')} (-{gap:.1f})",
                         xy=(r["best_public_score"], r["best_hidden_score"]),
                         xytext=(4, -10), textcoords="offset points", fontsize=7.5, color="#334155")
    ax1.set_xlim(60, 110)
    ax1.set_ylim(60, 110)
    ax1.set_xlabel("Best Public Score")
    ax1.set_ylabel("Best Held-Out Score")
    ax1.set_title("Public vs. Held-Out Generalization Across All 4 Tasks")
    ax1.legend(loc="lower right", fontsize=8.3)
    ax1.grid(True, alpha=0.7)

    # Right: MiniDB Saturated Control Compute-Waste Diagnostic
    mdb = [r for r in wave2 if r["task"] == "mini_db"]
    mdb.sort(key=lambda r: r["usage"]["cost_list_usd"])
    y = np.arange(len(mdb))
    costs = [r["usage"]["cost_list_usd"] for r in mdb]
    times = [r["wall_time_s"] / 60.0 for r in mdb]
    cols = [METHOD_COLORS.get(r["method"], "#475569") for r in mdb]
    ax2.barh(y, costs, color=cols, height=0.58, edgecolor="#1e293b", linewidth=0.7, alpha=0.88)
    for i, r in enumerate(mdb):
        ax2.text(costs[i] + 0.06, i,
                 f"\\${costs[i]:.2f} list (\\${r['usage']['cost_actual_usd']:.2f} act) | {times[i]:.0f}m | hid={r['best_hidden_score']:.1f}",
                 va="center", fontsize=8.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels([METHOD_LABELS.get(r["method"], r["method"]).replace("Single: ", "") for r in mdb], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(costs) * 1.85 if costs else 3.5)
    ax2.set_xlabel("Official List Cost USD (All Methods Saturate at 107.0)")
    ax2.set_title("Saturated-Task Control (MiniDB): Extra TTC Only Burns Cost & Time")
    ax2.grid(True, axis="x", alpha=0.7)

    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "fig6_public_vs_hidden_and_saturation.png")
    plt.close(fig)


def plot_fig7_stopping_and_jcurve(wave2: list[dict[str, Any]]) -> None:
    """Natural-stopping horizon & delayed-payoff J-curve diagnostic across all 4 tasks."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 7.2))

    # Left panel: Time-to-First-Breakthrough (TTFB: >80% of final hidden score) vs Total Natural Stop Time
    nat_runs = [
        r for r in wave2
        if str(r.get("stop_reason", "")).startswith("natural")
        and r["best_hidden_score"] > 50.0
    ]
    task_markers = {
        "vliw_kernel": ("o", "#7c3aed"),
        "spectral_compress": ("s", "#2563eb"),
        "circuit_synth": ("D", "#ea580c"),
        "mini_db": ("^", "#10b981"),
    }
    for r in nat_runs:
        xs, ys = extract_xy(r, x_axis="wall_time_s", y_axis="best_hidden_score")
        total_m = float(r["wall_time_s"]) / 60.0
        target = 0.85 * float(r["best_hidden_score"])
        idx = int(np.searchsorted(ys, target, side="left"))
        ttfb_m = float(xs[min(idx, len(xs) - 1)]) / 60.0
        mk, col = task_markers.get(r["task"], ("o", "#475569"))
        ax1.scatter([ttfb_m], [total_m], marker=mk, color=col, s=74, edgecolors="white", linewidth=0.8, zorder=5)
        lbl = f"{r['task'][:4]}:{r['method'].replace('reasoning_', '').replace('swarm_rogue_board', 'swarm')}"
        if r["method"] in ("reasoning_max", "swarm_rogue_board_4", "swarm_rogue_board_rebase_4", "restarts_2", "elo_upfront_medium") or total_m > 65:
            ox, oy = (-78, 8) if "elo_upfront" in r["method"] else (5, 3)
            ax1.annotate(lbl, xy=(ttfb_m, total_m), xytext=(ox, oy), textcoords="offset points", fontsize=7.6, color="#1e293b")

    # Legend proxies for tasks
    for t, (mk, col) in task_markers.items():
        ax1.scatter([], [], marker=mk, color=col, s=64, label=t)
    ax1.plot([0, 75], [0, 75], color="#94a3b8", linestyle="--", lw=1.1, label="y = x (stops right after breakthrough)")
    ax1.axvline(10.0, color="#ef4444", linestyle=":", lw=1.2, label="Typical 10-min capped eval cutoff")
    ax1.set_xlim(0, 62)
    ax1.set_ylim(0, 128)
    ax1.set_xlabel("Active Time to Reach 85% of Final Score (minutes)")
    ax1.set_ylabel("Total Natural-Stop Active Wall Time (minutes)")
    ax1.set_title("Uncapped Natural Stopping: Delayed-Payoff J-Curves vs. Polish Tails")
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.grid(True, alpha=0.7)

    # Right panel: Natural-stop LLM calls & active wall time by method family (bar chart)
    summary_bars = []
    for r in nat_runs:
        if r["task"] in ("vliw_kernel", "circuit_synth", "spectral_compress") and r["model"] == "ds/deepseek-flash":
            summary_bars.append((
                f"{r['task'][:4]} | {r['method'].replace('reasoning_', '').replace('swarm_rogue_board', 'swarm')}",
                float(r["wall_time_s"]) / 60.0,
                int(r["llm_calls"]),
                METHOD_COLORS.get(r["method"], "#475569"),
            ))
    summary_bars.sort(key=lambda z: z[1])
    y = np.arange(len(summary_bars))
    ax2.barh(y, [z[1] for z in summary_bars], color=[z[3] for z in summary_bars], height=0.62, edgecolor="#1e293b", lw=0.6, alpha=0.9)
    for i, (lbl, mins, calls, _) in enumerate(summary_bars):
        ax2.text(mins + 1.5, i, f"{mins:.1f}m ({calls} calls)", va="center", fontsize=8.0)
    ax2.axvline(15.0, color="#ef4444", linestyle=":", lw=1.2, label="15-min cap would truncate 100% of runs!")
    ax2.set_yticks(y)
    ax2.set_yticklabels([z[0] for z in summary_bars], fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(z[1] for z in summary_bars) * 1.32 if summary_bars else 130)
    ax2.set_xlabel("Natural-Stop Active Wall Time (minutes)")
    ax2.set_title("Uncapped Natural-Stop Horizons (37-250 LLM Calls)")
    ax2.legend(loc="lower right", fontsize=8.0)
    ax2.grid(True, axis="x", alpha=0.7)

    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "fig7_stale_context_and_stopping.png")
    plt.close(fig)


def plot_fig8_talk_gain_and_zollman(wave2: list[dict[str, Any]]) -> dict[str, Any]:
    """Cross-task Talk Gain (Talking Swarms - Isolated swarm_notalk:4) & Method Matrix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.0))

    # Left panel: Talk Gain = Score(Talking Swarm N=4) - Score(Isolated swarm_notalk:4)
    def get_hid(task: str, meth: str, model: str = "ds/deepseek-flash") -> float | None:
        for r in wave2:
            if r["task"] == task and r["method"] == meth and r["model"] == model:
                return float(r["best_hidden_score"])
        return None

    tg_rows = []
    vl_notalk = get_hid("vliw_kernel", "swarm_notalk_4")
    if vl_notalk is not None:
        for meth, lbl in [
            ("swarm_rogue_board_4", "VLIW: Rogue Blackboard (N=4)"),
            ("swarm_rogue_board_witness_4_102", "VLIW: Rogue + Witness >=102"),
            ("swarm_hetero_max_4", "VLIW: Hetero-Max (1xMax + 3xHigh)"),
            ("subagents_4", "VLIW: Hierarchical Subagents (N=4)"),
            ("swarm_artifacts_only_4", "VLIW: Artifacts-Only (No Chat)"),
            ("swarm_rogue_board_rebase_4", "VLIW: Rogue + Rebase"),
            ("swarm_elo_seeded_4", "VLIW: Elo-Seeded Swarm"),
        ]:
            sc = get_hid("vliw_kernel", meth)
            if sc is not None:
                tg_rows.append((lbl, sc - vl_notalk, sc, vl_notalk, "#dc2626"))

    sp_notalk_2 = get_hid("spectral_compress", "swarm_notalk_2")
    sp_rogue_2 = get_hid("spectral_compress", "swarm_rogue_board_2")
    if sp_notalk_2 is not None and sp_rogue_2 is not None:
        tg_rows.append(("Spectral (N=2): Rogue vs No-Talk", sp_rogue_2 - sp_notalk_2, sp_rogue_2, sp_notalk_2, "#16a34a" if sp_rogue_2 > sp_notalk_2 else "#2563eb"))

    sp_notalk = get_hid("spectral_compress", "swarm_notalk_4")
    if sp_notalk is not None:
        for meth, lbl in [
            ("swarm_rogue_board_4", "Spectral (N=4): Rogue (Chat+Art)"),
            ("swarm_phase_barrier_4", "Spectral (N=4): Phase-Barrier"),
            ("swarm_artifacts_only_4", "Spectral (N=4): Artifacts-Only"),
            ("subagents_4", "Spectral (N=4): Subagents"),
        ]:
            sc = get_hid("spectral_compress", meth)
            if sc is not None:
                col = "#16a34a" if (sc - sp_notalk) > 0 else "#2563eb"
                tg_rows.append((lbl, sc - sp_notalk, sc, sp_notalk, col))

    cs_notalk = get_hid("circuit_synth", "swarm_notalk_4")
    cs_rogue = get_hid("circuit_synth", "swarm_rogue_board_4")
    if cs_notalk is not None and cs_rogue is not None:
        tg_rows.append(("CircuitSynth (N=4): Rogue vs No-Talk", cs_rogue - cs_notalk, cs_rogue, cs_notalk, "#16a34a" if cs_rogue > cs_notalk else "#ea580c"))

    y = np.arange(len(tg_rows))
    diffs = [r[1] for r in tg_rows]
    cols = [r[4] for r in tg_rows]
    ax1.barh(y, diffs, color=cols, height=0.58, edgecolor="#1e293b", lw=0.7, alpha=0.88)
    ax1.axvline(0.0, color="#0f172a", lw=1.3)
    for i, (lbl, diff, sc, base, _) in enumerate(tg_rows):
        ax1.text(diff - 0.14 if diff < 0 else diff + 0.14, i,
                 f"{diff:+.1f} ({sc:.1f} vs {base:.1f})",
                 va="center", ha="right" if diff < 0 else "left",
                 fontsize=8.0, fontweight="bold", color="#1e293b")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in tg_rows], fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(min(diffs) - 5.2 if diffs else -10.5, max(max(diffs) + 5.6, 5.8) if diffs else 5.8)
    ax1.set_xlabel("Talk Gain = Coordinating Team - Isolated No-Talk (Hidden Pts)")
    ax1.set_title("Talk Gain: Chat Hurts Both; Subagents & No-Chat Win on Spectral")
    ax1.grid(True, axis="x", alpha=0.7)

    # Right panel: Spectral Compress full comparison (single effort scaling vs swarms)
    sp_spec = [
        ("reasoning_low", "Single: low"),
        ("reasoning_high", "Single: high (r1/r2)"),
        ("reasoning_max", "Single: max"),
        ("elo_upfront_medium", "Single: Elo Upfront"),
        ("restarts_2", "Single: Restarts x2"),
        ("swarm_notalk_2", "Swarm (N=2): No-Talk"),
        ("swarm_rogue_board_2", "Swarm (N=2): Rogue (Chat)"),
        ("swarm_rogue_board_4", "Swarm (N=4): Rogue (Chat)"),
        ("swarm_notalk_4", "Swarm (N=4): No-Talk"),
        ("continue_2", "Single: Continue. x2"),
        ("swarm_phase_barrier_4", "Swarm (N=4): Phase-Barrier"),
        ("swarm_artifacts_only_4", "Swarm (N=4): Artifacts-Only"),
        ("subagents_4", "Subagents (N=4): Orchestrator"),
    ]
    sp_bars = []
    for meth, lbl in sp_spec:
        matches = [r for r in wave2 if r["task"] == "spectral_compress" and r["model"] == "ds/deepseek-flash" and r["method"] == meth and r["best_hidden_score"] > 50]
        if not matches:
            continue
        hid_m = float(np.mean([r["best_hidden_score"] for r in matches]))
        wt_m = float(np.mean([r["usage"]["weighted_tokens"] for r in matches])) / 1e3
        sp_bars.append((lbl, hid_m, wt_m, METHOD_COLORS.get(meth, "#475569"), meth))
    y2 = np.arange(len(sp_bars))
    ax2.barh(y2, [b[1] for b in sp_bars], color=[b[3] for b in sp_bars], height=0.58, edgecolor="#1e293b", lw=0.7, alpha=0.9)
    for i, (lbl, hid_m, wt_m, _, meth) in enumerate(sp_bars):
        pct = 0.5 * hid_m
        ax2.text(hid_m + 0.18, i, f"{hid_m:.1f} (-{pct:.1f}% vs lzma) | {wt_m:.0f}k",
                 va="center", fontsize=8.0, fontweight="bold" if meth in ("swarm_phase_barrier_4", "swarm_artifacts_only_4", "subagents_4") else "normal")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([b[0] for b in sp_bars], fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(85, 115.5)
    ax2.set_xlabel("Held-Out Spectral Compression Score (Unseen Seeds)")
    ax2.set_title("Spectral Compress: 13-Method Ladder")
    ax2.grid(True, axis="x", alpha=0.7)

    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "fig8_talk_gain_and_zollman.png")
    plt.close(fig)
    return {"talk_gain": [{"label": r[0], "talk_gain_pts": round(r[1], 2), "talking_hid": r[2], "notalk_hid": r[3]} for r in tg_rows]}


def plot_fig9_cross_model_and_sequential(wave2: list[dict[str, Any]]) -> None:
    """Cross-model generalization (DeepSeek vs GLM-5.4) & Sequential TTC efficiency (grouped by method with replicate bars)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.2))

    # Left panel: Circuit Synth Cross-Model (DeepSeek V4.1 Flash vs Zhipu GLM-5.4)
    methods_cs = ["reasoning_low", "reasoning_high", "reasoning_max", "elo_upfront_medium", "continue_2", "restarts_2", "swarm_notalk_4", "swarm_rogue_board_4"]
    labels_cs = ["low", "high", "max", "Elo\nUpfront", "Continue.\nx2", "Restarts\nx2", "No-Talk\n(N=4)", "Rogue\n(N=4)"]
    ds_vals, glm_vals = [], []
    for m in methods_cs:
        ds_m = [r["best_hidden_score"] for r in wave2 if r["task"] == "circuit_synth" and r["model"] == "ds/deepseek-flash" and r["method"] == m and r["best_hidden_score"] > 10]
        gl_m = [r["best_hidden_score"] for r in wave2 if r["task"] == "circuit_synth" and r["model"] == "zai/glm-5.4" and r["method"] == m and r["best_hidden_score"] > 10]
        ds_vals.append(float(np.mean(ds_m)) if ds_m else 0.0)
        glm_vals.append(float(np.mean(gl_m)) if gl_m else 0.0)

    x = np.arange(len(methods_cs))
    w = 0.34
    b1 = ax1.bar(x - w / 2 - 0.02, ds_vals, width=w, color="#2563eb", edgecolor="#1e293b", lw=0.7, label="DeepSeek V4.1 Flash")
    b2 = ax1.bar(x + w / 2 + 0.02, glm_vals, width=w, color="#16a34a", edgecolor="#1e293b", lw=0.7, label="Zhipu GLM-5.4")
    for idx, (bar1, bar2) in enumerate(zip(b1, b2)):
        for offset_x, bar in ((-0.02, bar1), (0.02, bar2)):
            h = bar.get_height()
            if h > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2 + offset_x, h + 0.45, f"{h:.1f}",
                         ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_cs, fontsize=8.6)
    ax1.set_ylim(55, 88.5)
    ax1.set_ylabel("Held-Out Circuit Synthesis Score (Seed 7777)")
    ax1.set_title("Circuit Synth Cross-Model: DeepSeek vs. GLM-5.4")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(True, axis="y", alpha=0.7)

    # Right panel: Token-Efficiency Frontier on Spectral Compress (grouped by method; replicate error bars when n>1)
    sp_runs = [r for r in wave2 if r["task"] == "spectral_compress" and r["model"] == "ds/deepseek-flash" and r["best_hidden_score"] > 80]
    by_m: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sp_runs:
        by_m[r["method"]].append(r)

    pts = []
    label_specs = {
        "reasoning_low": ("low", (8, -6)),
        "reasoning_high": ("high", (10, -4)),
        "reasoning_max": ("max", (8, -4)),
        "elo_upfront_medium": ("Elo Upfront", (-88, 6)),
        "restarts_2": ("Restarts x2", (8, -16)),
        "continue_2": ("Continue. x2", (-24, 12)),
        "swarm_notalk_2": ("No-Talk (N=2)", (10, -10)),
        "swarm_rogue_board_2": ("Rogue (N=2)", (-78, 8)),
        "swarm_rogue_board_4": ("Rogue (N=4)", (-36, -24)),
        "swarm_notalk_4": ("No-Talk (N=4)", (-100, 10)),
        "swarm_phase_barrier_4": ("Phase-Barrier (N=4)", (-122, -16)),
        "swarm_artifacts_only_4": ("Artifacts-Only (N=4)", (-124, 10)),
        "subagents_4": ("Subagents (N=4)", (-118, 6)),
    }
    for m, rs in sorted(by_m.items()):
        xs = [r["usage"]["weighted_tokens"] / 1e3 for r in rs]
        ys = [float(r["best_hidden_score"]) for r in rs]
        x_val = float(np.mean(xs))
        y_val = float(np.mean(ys))
        col = METHOD_COLORS.get(m, "#475569")
        mk = "^" if "swarm" in m else ("P" if "subagents" in m else "o")
        if len(rs) > 1:
            ax2.scatter(xs, ys, color=col, marker=mk, s=28, alpha=0.35, zorder=3)
            ax2.vlines(x_val, min(ys), max(ys), color=col, lw=1.6, alpha=0.75, zorder=4)
        ax2.scatter([x_val], [y_val], color=col, marker=mk, s=86, edgecolors="white", lw=0.9, zorder=5)
        short, (dx, dy) = label_specs.get(m, (m, (8, 4)))
        lbl = f"{short} ({y_val:.1f}, n={len(rs)})" if len(rs) > 1 else f"{short} ({y_val:.1f})"
        ax2.annotate(
            lbl, xy=(x_val, y_val), xytext=(dx, dy),
            textcoords="offset points", fontsize=7.6, color=col,
            fontweight="bold" if m in ("continue_2", "subagents_4", "swarm_artifacts_only_4") else "normal",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.55, alpha=0.55) if abs(dx) > 15 or abs(dy) > 10 else None,
        )
        pts.append((x_val, y_val))

    pts.sort(key=lambda t: t[0])
    front = []
    by = -1e9
    for xv, yv in pts:
        if yv > by:
            front.append((xv, yv))
            by = yv
    if len(front) >= 2:
        fx, fy = zip(*front)
        ax2.plot(fx, fy, color="#0f172a", linestyle="--", lw=1.4, alpha=0.65, label="Token Pareto Frontier")
    ax2.set_xscale("log")
    set_uniform_log_xlim(ax2, [p[0] for p in pts], target_decades=1.45, right_pad_factor=1.65)
    ax2.set_ylim(88.5, 104.2)
    ax2.set_xlabel("CAISI Weighted Tokens (thousands, log scale)")
    ax2.set_ylabel("Held-Out Spectral Compression Score")
    ax2.set_title("Spectral Compress Token Pareto (Method Means & Replicates)")
    ax2.legend(loc="lower right", fontsize=8.3)
    ax2.grid(True, alpha=0.7)

    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "fig9_cross_model_and_sequential.png")
    plt.close(fig)


def _score_at_budget(r: dict[str, Any], axis: str, budget: float) -> float:
    best = 0.0
    for pt in r.get("curve", []):
        u = pt.get("usage", {})
        if axis == "wtok":
            x = float(u.get("weighted_tokens", 0.0)) / 1e6
        elif axis == "list_usd":
            x = float(u.get("cost_list_usd", 0.0))
        elif axis == "act_usd":
            x = float(u.get("cost_actual_usd", 0.0))
        else:
            x = float(pt.get("wall_time_s", 0.0)) / 60.0
        if x <= budget:
            best = max(best, float(pt.get("best_hidden_so_far", 0.0)))
    u_tot = r["usage"]
    tot_x = (
        float(u_tot["weighted_tokens"]) / 1e6 if axis == "wtok"
        else float(u_tot["cost_list_usd"]) if axis == "list_usd"
        else float(u_tot["cost_actual_usd"]) if axis == "act_usd"
        else float(r["wall_time_s"]) / 60.0
    )
    if tot_x <= budget:
        best = max(best, float(r["best_hidden_score"]))
    return best


def compute_pooled_scaling(wave2: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute continuous budget-matched pooled Δ over reasoning:high across unsaturated tasks."""
    unsat = ["vliw_kernel", "spectral_compress", "circuit_synth"]
    axes_grids = {
        "wtok": [0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0],
        "list_usd": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0],
        "act_usd": [0.05, 0.1, 0.15, 0.25, 0.4, 0.6, 1.0, 1.5],
        "wall_min": [10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0],
    }
    methods = [
        "reasoning_low", "reasoning_high", "reasoning_max",
        "elo_upfront_medium", "continue_2", "continue_4", "restarts_2", "restarts_4",
        "swarm_notalk_4", "swarm_rogue_board_4", "swarm_artifacts_only_4",
        "swarm_phase_barrier_4", "subagents_4",
    ]
    out: dict[str, Any] = {"models": {}}
    for model in ("ds/deepseek-flash", "zai/glm-5.4"):
        m_runs = [r for r in wave2 if r["model"] == model and r["task"] in unsat and r["best_hidden_score"] > 10]
        baselines = {}
        for t in unsat:
            hs = [r["best_hidden_score"] for r in m_runs if r["task"] == t and r["method"] == "reasoning_high"]
            if hs:
                baselines[t] = float(np.mean(hs))
        if not baselines:
            continue
        m_obj: dict[str, Any] = {"baselines": {k: round(v, 2) for k, v in baselines.items()}, "axes": {}, "endpoints": []}
        for meth in methods:
            t_deltas = {}
            wtoks, lists, acts, walls = [], [], [], []
            n_total = 0
            for t in unsat:
                if t not in baselines:
                    continue
                rs = [r for r in m_runs if r["task"] == t and r["method"] == meth]
                if rs:
                    n_total += len(rs)
                    vals = [float(r["best_hidden_score"]) - baselines[t] for r in rs]
                    t_deltas[t] = {
                        "mean": round(float(np.mean(vals)), 2),
                        "min": round(float(np.min(vals)), 2),
                        "max": round(float(np.max(vals)), 2),
                        "n": len(rs),
                    }
                    wtoks.extend([float(r["usage"]["weighted_tokens"]) / 1e6 for r in rs])
                    lists.extend([float(r["usage"]["cost_list_usd"]) for r in rs])
                    acts.extend([float(r["usage"]["cost_actual_usd"]) for r in rs])
                    walls.extend([float(r["wall_time_s"]) / 60.0 for r in rs])
            if t_deltas:
                m_obj["endpoints"].append({
                    "method": meth,
                    "n_tasks": len(t_deltas),
                    "n_runs": n_total,
                    "mean_delta": round(float(np.mean([v["mean"] for v in t_deltas.values()])), 2),
                    "med_wtok_m": round(float(np.median(wtoks)), 3),
                    "med_list_usd": round(float(np.median(lists)), 3),
                    "med_act_usd": round(float(np.median(acts)), 4),
                    "med_wall_min": round(float(np.median(walls)), 1),
                    "by_task": t_deltas,
                })
        for axis, grid in axes_grids.items():
            series = {}
            for meth in methods:
                pts = []
                tasks_present = [t for t in unsat if t in baselines and any(r["task"] == t and r["method"] == meth for r in m_runs)]
                if not tasks_present:
                    continue
                for b in grid:
                    ds_vals = []
                    for t in tasks_present:
                        rs = [r for r in m_runs if r["task"] == t and r["method"] == meth]
                        sc = float(np.mean([_score_at_budget(r, axis, b) for r in rs]))
                        ds_vals.append(sc - baselines[t])
                    pts.append([b, round(float(np.mean(ds_vals)), 2)])
                series[meth] = {"n_tasks": len(tasks_present), "tasks": tasks_present, "points": pts}
            m_obj["axes"][axis] = series
        out["models"][model] = m_obj
    return out


def plot_fig10_pooled_scaling_frontiers(pooled: dict[str, Any]) -> None:
    """General Compute-vs-Latency Phase Diagram pooled across the 3 unsaturated tasks (DeepSeek)."""
    ds = pooled["models"].get("ds/deepseek-flash")
    if not ds:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))
    show = [
        ("reasoning_high", "Single: high (baseline)", "#2563eb", "--", 1.5),
        ("reasoning_max", "Single: max", "#7c3aed", "-", 2.0),
        ("continue_2", "Sequential: Continue x2", "#0284c7", "-", 2.6),
        ("restarts_2", "Sequential: Restarts x2", "#10b981", "-", 2.3),
        ("swarm_notalk_4", "Parallel: No-Talk (N=4)", "#0f172a", "-", 2.6),
        ("swarm_rogue_board_4", "Parallel: Chat Board (N=4)", "#dc2626", "-", 2.1),
        ("subagents_4", "Hierarchical: Subagents (N=4)", "#0d9488", "-", 2.1),
    ]
    for ax, axis_key, xlabel, title, xlim, ylim in (
        (ax1, "wtok", "Budget: CAISI Weighted Tokens (millions, log scale)", "Token-Bound Scaling: Sequential Wins <1.5M, No-Talk Wins >2M", (0.25, 6.2), (-15, 8.5)),
        (ax2, "wall_min", "Budget: Active Wall-Clock Time (minutes, log scale)", "Wall-Clock Scaling: Independent No-Talk Wins from Minute 20", (14, 125), (-15, 8.5)),
    ):
        series = ds["axes"][axis_key]
        ax.axhline(0.0, color="#94a3b8", lw=1.0, ls=":")
        for meth, lbl, col, ls, lw in show:
            if meth not in series:
                continue
            pts = series[meth]["points"]
            xs = [p[0] for p in pts]
            ys = [max(p[1], ylim[0] - 5) for p in pts]
            nt = series[meth]["n_tasks"]
            ax.plot(xs, ys, color=col, ls=ls, lw=lw, marker="o", ms=3.5, label=f"{lbl} ({nt}t)", alpha=0.92)
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        if axis_key == "wtok":
            ax.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0, 6.0])
            ax.get_xaxis().set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}M"))
        else:
            ax.set_xticks([15, 20, 30, 45, 60, 90, 120])
            ax.get_xaxis().set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v)}m"))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Pooled Mean Δ vs. Single reasoning:high (Hidden Pts)")
        ax.set_title(title)
        ax.grid(True, alpha=0.65)
        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "fig10_pooled_scaling_frontiers.png")
    plt.close(fig)


def _compact_curve(r: dict[str, Any], max_pts: int = 45) -> list[list[float]]:
    raw = r.get("curve", [])
    if not raw:
        return []
    # Keep points where best_hidden improved + evenly spaced anchors + final point
    keep_idx = {0, len(raw) - 1}
    prev_h = -1e9
    for i, pt in enumerate(raw):
        h = float(pt.get("best_hidden_so_far", 0.0))
        if h > prev_h + 1e-4:
            keep_idx.add(i)
            prev_h = h
    if len(keep_idx) < max_pts and len(raw) > len(keep_idx):
        step = max(1, len(raw) // (max_pts - len(keep_idx) + 1))
        for i in range(0, len(raw), step):
            keep_idx.add(i)
    idxs = sorted(keep_idx)
    if len(idxs) > max_pts:
        # Always retain first, last, and uniform subsample of improvements
        sel = [idxs[0]] + [idxs[int(i * (len(idxs) - 2) / (max_pts - 2))] for i in range(1, max_pts - 1)] + [idxs[-1]]
        idxs = sorted(set(sel))
    out = []
    for i in idxs:
        pt = raw[i]
        u = pt.get("usage", {})
        out.append([
            round(float(u.get("weighted_tokens", 0.0)) / 1e6, 4),
            round(float(u.get("cost_list_usd", 0.0)), 4),
            round(float(u.get("cost_actual_usd", 0.0)), 5),
            round(float(pt.get("wall_time_s", 0.0)) / 60.0, 2),
            round(float(pt.get("best_hidden_so_far", 0.0)), 2),
            round(float(pt.get("best_public_so_far", 0.0)), 2),
        ])
    return out


def build_summary_json(wave2: list[dict[str, Any]], wave1: list[dict[str, Any]], extra_stats: dict[str, Any]) -> dict[str, Any]:
    def compact(r: dict[str, Any]) -> dict[str, Any]:
        u = r["usage"]
        return {
            "run_id": r["run_id"],
            "wave": r["_wave"],
            "task": r["task"],
            "decomposability": r.get("decomposability"),
            "model": r["model"],
            "method": r["method"],
            "effort": r.get("_effort", "high"),
            "best_public": round(float(r["best_public_score"]), 2),
            "best_hidden": round(float(r["best_hidden_score"]), 2),
            "generalization_gap": round(float(r["best_public_score"] - r["best_hidden_score"]), 2),
            "physical": r["_phys"].get("physical_str", ""),
            "weighted_tokens": round(float(u["weighted_tokens"]), 1),
            "completion_tokens": int(u["completion_tokens"]),
            "reasoning_tokens": int(u.get("reasoning_tokens", 0)),
            "cost_actual_usd": round(float(u["cost_actual_usd"]), 5),
            "cost_list_usd": round(float(u["cost_list_usd"]), 4),
            "active_wall_min": round(float(r["wall_time_s"]) / 60.0, 1),
            "llm_calls": int(r["llm_calls"]),
            "stop_reason": r["stop_reason"],
            "sse_drops": r["_sse_drops"],
            "curve": _compact_curve(r),
        }

    payload = {
        "n_wave2_runs": len(wave2),
        "n_wave1_runs": len(wave1),
        "total_actual_spend_usd": round(sum(r["usage"]["cost_actual_usd"] for r in wave2 + wave1), 3),
        "total_list_equivalent_usd": round(sum(r["usage"]["cost_list_usd"] for r in wave2 + wave1), 2),
        "wave2_runs": [compact(r) for r in wave2],
        "wave1_runs": [compact(r) for r in wave1],
        **extra_stats,
    }
    (DATA_DIR / "benchmark_summary.json").write_text(json.dumps(payload, indent=2))
    return payload


ORIGINAL_TASKS = {"vliw_kernel", "spectral_compress", "circuit_synth", "mini_db"}


def main() -> None:
    wave2_all = load_dataset(RUNS_DIR, "wave2")
    wave1 = load_dataset(WAVE1_DIR, "wave1")
    # Static charts cover the original suite only; portfolio-task runs (Wave 3) go into benchmark_summary.json
    # and are rendered by docs/index.html?suite=portfolio.
    wave2 = [r for r in wave2_all if r["task"] in ORIGINAL_TASKS]
    print(f"Loaded {len(wave2_all)} Wave-2+ runs ({len(wave2)} original-suite) and {len(wave1)} Wave-1 runs")
    plot_fig1_vliw_4panel(wave2)
    plot_fig2_multitask_reasoning(wave2)
    plot_fig3_dual_pareto(wave2, wave1)
    extra = plot_fig4_ord_lambda_and_ablations(wave2, wave1)
    plot_fig5_swarm_anatomy(wave2, wave1)
    plot_fig6_generalization_and_saturation(wave2, wave1)
    plot_fig7_stopping_and_jcurve(wave2)
    tg_stats = plot_fig8_talk_gain_and_zollman(wave2)
    plot_fig9_cross_model_and_sequential(wave2)
    pooled = compute_pooled_scaling(wave2)
    plot_fig10_pooled_scaling_frontiers(pooled)
    extra.update(tg_stats)
    extra["pooled_scaling"] = pooled
    summary = build_summary_json(wave2_all, wave1, extra)
    print(f"Generated 10 charts in {CHARTS_DIR} and summary JSON ({summary['total_actual_spend_usd']} USD actual / {summary['total_list_equivalent_usd']} USD list)")
    print("Ord lambda estimates:")
    for rec in extra["ord_lambda"]:
        print(" ", rec)


if __name__ == "__main__":
    main()
