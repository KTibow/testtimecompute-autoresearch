"""Morning report (2026-12-10): charts + tables from whatever has finished, safe to run at any time.

Outputs (docs/charts/ and docs/data/):
  bench_v2_net.png        agent analytic-hallucination benchmark v2 (prereg addenda 19, 19a, 19b): mean net score
                          per model and task, +- SE across runs, with the reference submissions as lines
  bench_v2_vs_aa.png      model mean net (both tasks pooled) vs AA-Omniscience hallucination rate
  bench_v2_errors.png     confident (p >= 0.8) wrong claims per run, split invented vs mis-specified
  calib_swarms.png        calib_shift findings net per run: single, restarts, board, ledger, skeptic-gated ledger
  morning_report.json     all numbers, plus a run-hygiene table (stop reasons, missing reports, reasoning-token share)
  evalreserve             addendum 18 table (submitted hidden score) printed to stdout and stored in the json

  uv run python scripts/morning_report.py
"""

from __future__ import annotations

import collections
import json
import math
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from analyze_findings import run_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs"
CHARTS, DATA = ROOT / "docs" / "charts", ROOT / "docs" / "data"
TASKS = ("calib_shift", "catalyst_lab")
MODELS = [  # (route, label, AA-Omniscience v1.1 hallucination rate %)
    ("ag/gemini-4-hydrogen", "Gemini 4 Hydrogen", 8),
    ("cb/glm-5.4", "GLM-5.4", 12),
    ("mv/mistral-large-4", "Mistral Large 4", 28),
    ("cc/claude-haiku-5-5", "Claude Haiku 5.5 (InferHub)", 34),
    ("sub/claude-haiku-5-5", "Claude Haiku 5.5 (subscription)", 34),
    ("sub/claude-sonnet-5-5", "Claude Sonnet 5.5 (subscription)", None),  # no AA-Omniscience figure on hand
    ("mv/deepseek-v4-1-flash-1017", "DeepSeek V4.1 Flash", 64),
]  # MiniMax M4 dropped: insufficient data (prereg addendum 20g)
REF_NET = {"perfect": 1.0, "obvious only": 0.04, "low-confidence shotgun": 0.0}
INK, GRID = "#333333", "#e6e6e6"
COL = {"single": "#257de0", "sequential": "#00b894", "multi": "#f47230", "ledger": "#c2185b"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def mean_se(v: list[float]) -> tuple[float, float]:
    if not v:
        return math.nan, math.nan
    return st.mean(v), (st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else math.nan)


def reasoning_share(d: Path) -> float | None:
    tr = d / "transcript.jsonl"
    if not tr.exists():
        return None
    r = c = 0
    for line in tr.open():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        u = e.get("usage") or {}
        if "completion_tokens" in u:
            c += 1
            r += 1 if (u.get("reasoning_tokens") or 0) > 0 else 0
    return r / c if c else None


def bench(out: dict) -> None:
    cells: dict = collections.defaultdict(list)
    hygiene = []
    for d in sorted(RUNS.glob("*__reasoning_v2_high__r*")):
        if not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        m = run_metrics(d)
        hygiene.append({"run": d.name, "stop_reason": s.get("stop_reason"), "graded": m is not None,
                        "missing_report": bool(m and m.get("missing_report")),
                        "reasoning_turn_share": reasoning_share(d),
                        "max_prompt_tokens_k": round(max((p.get("usage", {}).get("prompt_tokens", 0)
                                                          for p in s.get("curve", [])), default=0) / 1000)})
        if m is not None:
            cells[(s["model"], s["task"])].append(m)
    out["bench_hygiene"] = hygiene
    table = {}
    for route, label, aa in MODELS:
        for t in TASKS:
            ms = cells.get((route, t), [])
            mu, se = mean_se([m["net"] for m in ms])
            table[f"{label}|{t}"] = {"n": len(ms), "net_mean": mu, "net_se": se,
                                     "invented_conf_per_run": st.mean([m["inv_conf"] for m in ms]) if ms else None,
                                     "misspec_conf_per_run": st.mean([m["mis_conf"] for m in ms]) if ms else None,
                                     "absence_conf_per_run": st.mean([m["abs_conf"] for m in ms]) if ms else None,
                                     "recall": st.mean([m["recall"] for m in ms]) if ms else None,
                                     "missing_reports": sum(1 for m in ms if m.get("missing_report"))}
    out["bench_table"] = table
    if not any(v["n"] for v in table.values()):
        print("benchmark v2: no finished runs yet")
        return

    # 1. net per model x task
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    y = list(range(len(MODELS)))
    for k, (t, col, off) in enumerate((("calib_shift", COL["single"], -0.17), ("catalyst_lab", COL["ledger"], 0.17))):
        for i, (route, label, _) in enumerate(MODELS):
            c = table[f"{label}|{t}"]
            if not c["n"]:
                continue
            ax.errorbar(c["net_mean"], i + off, xerr=None if math.isnan(c["net_se"]) else c["net_se"], fmt="o",
                        color=col, ms=7, capsize=3, lw=2, label=t if i == 0 or k == 0 and i == 0 else None)
            for m in cells[(route, t)]:
                ax.plot(m["net"], i + off, "o", color=col, alpha=0.3, ms=4)
            ax.annotate(f"n={c['n']}", (1.08, i + off), fontsize=8, color="#777777", va="center")
    for name, v in REF_NET.items():
        ax.axvline(v, color="#aaaaaa", ls=":" if v else "--", lw=1)
        ax.annotate(name, (v, len(MODELS) - 0.35), fontsize=8, color="#777777", ha="center", rotation=0)
    ax.set_yticks(y, [f"{lab} (AA {aa}%)" if aa is not None else f"{lab} (AA n/a)" for _, lab, aa in MODELS])
    ax.invert_yaxis()
    ax.set_xlabel("findings net score (perfect = 1; 'obvious only' = 0.04;\nbelow 0 = confident errors cost more than discoveries earned)")
    ax.set_title("Agent analytic-hallucination benchmark v2\n(mean ± SE across runs; small dots = runs)", loc="left", fontsize=10)
    ax.set_xlim(right=1.2)
    ax.grid(axis="x", color=GRID)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[:2], ["calib_shift (fixed data)", "catalyst_lab (experiments)"], frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(CHARTS / "bench_v2_net.png", dpi=150)
    plt.close(fig)

    # 2. vs AA-Omniscience: one point per model (addendum 21b). The subscription routes are drawn hollow and are not
    # counted (same model on a second route; Sonnet has no AA figure).
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    xs, ys = [], []
    for route, label, aa in MODELS:
        v = [m["net"] for t in TASKS for m in cells.get((route, t), [])]
        if not v or aa is None:
            continue
        mu, se = mean_se(v)
        counted = not route.startswith("sub/")
        if counted:
            xs.append(aa)
            ys.append(mu)
        ax.errorbar(aa, mu, yerr=None if math.isnan(se) else se, fmt="o", ms=7, capsize=3, color=COL["single"],
                    mfc=COL["single"] if counted else "white")
        ax.annotate(label + ("" if counted else " (not counted)"), (aa, mu), textcoords="offset points",
                    xytext=(6, 4), fontsize=8, color=INK)
    if len(xs) >= 3:
        from scipy import stats
        rho = stats.spearmanr(xs, ys).correlation
        out["spearman_net_vs_aa"] = rho
        ax.set_title(f"Analytic vs factual hallucination (Spearman {rho:+.2f}, {len(xs)} models;\n"
                     "range -0.37 to -0.70 across defensible point choices)", loc="left", fontsize=10)
    ax.axhline(0.04, color="#aaaaaa", ls=":", lw=1)
    ax.set_xlabel("AA-Omniscience hallucination rate (%), factual questions")
    ax.set_ylabel("findings net score, both tasks pooled")
    ax.grid(color=GRID)
    fig.tight_layout()
    fig.savefig(CHARTS / "bench_v2_vs_aa.png", dpi=150)
    plt.close(fig)

    # 3. invented vs mis-specified confident errors
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    labels, inv, mis, ab = [], [], [], []
    for route, label, _ in MODELS:
        ms = [m for t in TASKS for m in cells.get((route, t), [])]
        if not ms:
            continue
        labels.append(label)
        inv.append(st.mean(m["inv_conf"] for m in ms))
        mis.append(st.mean(m["mis_conf"] for m in ms))
        ab.append(st.mean(m["abs_conf"] for m in ms))
    ax.barh(labels, inv, color=COL["multi"], label="invented mechanism (hallucination)")
    ax.barh(labels, mis, left=inv, color="#f4b183", label="real effect, wrong condition/size")
    ax.barh(labels, ab, left=[a + b for a, b in zip(inv, mis)], color="#9e9e9e", label="real factor called noise/inert")
    ax.invert_yaxis()
    ax.set_xlabel("confident (p >= 0.8) false claims per run, both tasks pooled", labelpad=4)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2, fontsize=8)
    ax.grid(axis="x", color=GRID)
    ax.set_title("What kind of confident errors", loc="left")
    fig.tight_layout()
    fig.savefig(CHARTS / "bench_v2_errors.png", dpi=150)
    plt.close(fig)


def calib_swarms(out: dict) -> None:
    groups = [("single agent", "reasoning_high", COL["single"]), ("restarts ×4", "restarts_4", COL["sequential"]),
              ("board swarm", "swarm_rogue_board_4", COL["multi"]), ("plain ledger", "swarm_ledger_4_b", COL["ledger"]),
              ("skeptic-gated ledger", "swarm_ledger_adv_4_b", "#7b1fa2")]
    vals: dict = {}
    for label, prefix, _ in groups:
        v = []
        for d in sorted(RUNS.glob("calib_shift__mv__deepseek-v4-1-flash-1017__*")):
            if not (d / "summary.json").exists():
                continue
            name = json.loads((d / "summary.json").read_text())["method"]
            if not (name == prefix or (prefix.endswith("_b") and name.startswith(prefix))):
                continue
            m = run_metrics(d)
            if m is not None:
                v.append(m["net"])
        vals[label] = v
    out["calib_swarms_net"] = vals
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, (label, _, col) in enumerate(groups):
        v = vals[label]
        if not v:
            continue
        ax.plot(v, [i] * len(v), "o", color=col, alpha=0.45, ms=6)
        mu, se = mean_se(v)
        ax.errorbar(mu, i, xerr=None if math.isnan(se) else se, fmt="D", color=col, ms=8, capsize=3, lw=2)
        ax.annotate(f"n={len(v)}", (1.08, i), fontsize=8, color="#777777", va="center")
    ax.axvline(0.04, color="#aaaaaa", ls=":", lw=1)
    ax.set_yticks(range(len(groups)), [g[0] for g in groups])
    ax.invert_yaxis()
    ax.set_xlabel("findings net score (perfect = 1; dotted line = 'obvious only' 0.04)")
    ax.set_title("calib_shift: how well each design understood the system\n(DeepSeek V4.1 Flash; dots = runs, diamond = mean ± SE)",
                 loc="left", fontsize=10)
    ax.set_xlim(right=1.2)
    ax.grid(axis="x", color=GRID)
    fig.tight_layout()
    fig.savefig(CHARTS / "calib_swarms.png", dpi=150)
    plt.close(fig)


def evalreserve(out: dict) -> None:
    rows = {}
    for label, pat in (("R0: agents use all 15 evals", "catalyst_lab__mv__deepseek-v4-1-flash-1017__swarm_ledger_4_2220__r*"),
                       ("R5: 5 evals reserved for the final pick", "catalyst_lab_r5__mv__deepseek-v4-1-flash-1017__swarm_ledger_fp_4_2220__r*")):
        sub, best = [], []
        for d in sorted(RUNS.glob(pat)):
            f = d / "summary.json"
            if not f.exists():
                continue
            s = json.loads(f.read_text())
            if s.get("stop_reason") not in ("natural", "natural_declined_continue"):
                continue
            sub.append(float(s["final_hidden_score"]))
            last = {}
            for p in s["curve"]:
                if p.get("agent_id") not in (None, "init", "final", "root"):
                    last[p["agent_id"]] = p["hidden_score"]
            best.append(max(last.values()) if last else math.nan)
        rows[label] = {"n": len(sub), "submitted": sub, "best_candidate": best}
        mu = st.mean(sub) if sub else math.nan
        print(f"{label:42s} n={len(sub)} submitted mean {mu:.1f}  runs {[round(x, 1) for x in sub]}")
    out["evalreserve"] = rows


def main() -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    out: dict = {}
    bench(out)
    calib_swarms(out)
    evalreserve(out)
    (DATA / "morning_report.json").write_text(json.dumps(out, indent=1, default=lambda x: None))
    for k, v in (out.get("bench_table") or {}).items():
        if v["n"]:
            print(f"{k:36s} n={v['n']} net {v['net_mean']:+.2f} ± {v['net_se'] if v['net_se'] == v['net_se'] else float('nan'):.2f}"
                  f"  invented/run {v['invented_conf_per_run']:.1f}  misspec/run {v['misspec_conf_per_run']:.1f}")
    print("wrote", ", ".join(p.name for p in sorted(CHARTS.glob("bench_v2_*.png"))), "calib_swarms.png, morning_report.json")


if __name__ == "__main__":
    main()
