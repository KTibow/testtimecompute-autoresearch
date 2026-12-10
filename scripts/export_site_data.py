"""Export the run table the static site (docs/index.html) reads: docs/data/site_runs.json.

One row per natural-stopping run of mv/deepseek-v4-1-flash-1017 (the older ds/deepseek-flash route and other labs are
left out so every number is one model on one route), hinted "witness" runs excluded, on the site's two task suites:
  - "portfolio" (default view): the many-item task set.
  - "open": the earlier open-ended tasks (vliw_kernel, spectral_compress, circuit_synth).

Metric (prereg addendum 17, 2026-12-09): every run is scored by the hidden score of the artifact the method itself
SUBMITTED (summary final_hidden_score, graded last after the method's own final selection; analyze_separation.submitted).
The field is still called `best_hidden` because the page and analyze_ttc_field.py read that name. `credited` is the
old metric: the hidden score of the max-HARNESS-public checkpoint across the whole curve (analyze_separation.credited),
which on tasks whose in-jail public evaluator is budget-limited credited multi-agent methods and restarts with a
final selection they could not make. `best_public` is the submitted artifact's public score; `credited_public` the
credited checkpoint's.

Also per run:
  - `lambda` / `lambda_lb`: Ord's parallel-scaling exponent for N-agent methods (subagents_*, swarm_*). N agents with
    total weighted tokens T SUBMIT an artifact scoring S; X = tokens the serial curve needs to reach S;
    lambda = ln(X / (T/N)) / ln N. The serial curve is unchanged by addendum 17: the public-selected best-so-far of
    single-high, restarts and continue runs (median envelope over their curve points; a serial run has no cross-agent
    selection), so the correction never lowers the serial frontier. If S is above the serial curve's ceiling, X is set
    to the ceiling's token count and lambda_lb = true (a lower bound).
  - `tail_tok_frac` / `tail_wall_frac`: share of the run's weighted tokens / active wall time spent after the last
    checkpoint that raised the public-selected score by >= 0.2 points.

Wall time (`active_wall_min`) is summary.wall_time_s, which already excludes grading time. Caveat: a few runs active on
2026-12-06 also include a spend-governor pause (results/governor_pauses_2026-12-06.txt, ~15-35 min); this exporter does
not subtract it yet.

Usage (from the main checkout, where results/ lives; results/ is git-ignored):
  uv run python scripts/export_site_data.py [--runs results/runs] [--out docs/data/site_runs.json]
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_separation as sep  # noqa: E402  (score(), so_far(), serial_curve(), invert())

ROOT = Path(__file__).resolve().parent.parent
NATURAL = ("natural", "natural_declined_continue")
SUITES = {
    "portfolio": {
        "tasks": ["reverse_engineer_v3", "accel_kernels", "kestrel_cc", "superopt_v3", "silicon_isa",
                  "detector_calibration", "calib_shift", "catalyst_lab", "riscv_emu_blind", "jq_full_blind",
                  "causal_forensics"],
        "models": ["mv/deepseek-v4-1-flash-1017"],
    },
    "open": {
        # The earlier open-ended campaign ran mostly on the ds/ route of the same DeepSeek V4.1 Flash weights; keep both
        # routes there (the many-item suite only ever used mv/).
        "tasks": ["vliw_kernel", "spectral_compress", "circuit_synth"],
        "models": ["mv/deepseek-v4-1-flash-1017", "ds/deepseek-flash"],
    },
}


def selected_checkpoint(s: dict) -> dict | None:
    best = None
    for p in s.get("curve", []):
        if best is None or p.get("public_score", -1) >= best.get("public_score", -1):
            best = p
    return best


def tail_fracs(s: dict) -> tuple[float | None, float | None]:
    curve = s.get("curve") or []
    if not curve:
        return None, None
    sel = sep.so_far(curve)
    level, last = sel[0], 0
    for i, v in enumerate(sel):
        if v >= level + 0.2:
            level, last = v, i
    tot_t = float(s["usage"]["weighted_tokens"]) or 1.0
    tot_w = float(s["wall_time_s"]) or 1.0
    t_at = float(curve[last]["usage"]["weighted_tokens"])
    w_at = float(curve[last]["wall_time_s"])
    return round(max(0.0, 1 - t_at / tot_t), 4), round(max(0.0, 1 - w_at / tot_w), 4)


FINDINGS_TASKS = ("calib_shift", "catalyst_lab")


def findings_metrics(run_dir: Path) -> dict | None:
    """Findings-report metrics of the submitted artifact (same rules as scripts/analyze_findings.py).

    None when the run was graded before the task had a findings endpoint. A submitted workspace without FINDINGS.json
    is a real failure: findings 0, recall 0, precision / confident-false / Brier undefined (null)."""
    lines = (run_dir / "grades.jsonl").read_text().splitlines() if (run_dir / "grades.jsonl").exists() else []
    det = (json.loads(lines[-1]).get("details") or {}).get("findings") if lines else None
    if not det:
        return None
    if not det.get("present"):
        return {"present": False, "findings_score": 0.0, "recall": 0.0, "precision": None, "n_claims": 0,
                "conf_false": None, "n_conf": 0, "brier": None}
    cl = [c for c in det.get("claims") or [] if c.get("p") is not None]
    conf = [c for c in cl if c["p"] >= 0.8]
    return {
        "present": True,
        "findings_score": round(float(det.get("findings_score") or 0.0), 2),
        "recall": round(float(det.get("recall") or 0.0), 3),
        "precision": round(float(det.get("precision") or 0.0), 3),
        "n_claims": len(cl),
        "conf_false": sum(1 for c in conf if not c.get("true")), "n_conf": len(conf),
        "brier": round(sum((c["p"] - (1.0 if c.get("true") else 0.0)) ** 2 for c in cl) / len(cl), 4) if cl else None,
    }


def method_key(s: dict) -> tuple[str, str]:
    """Method name as the site uses it: non-high effort on a scaffolded method gets an `_e<effort>` suffix; budgeted
    ledger swarms drop their budget tag (swarm_ledger_4_b2876k -> swarm_ledger_4, like evo islands keep one node)."""
    eff = str((s.get("config") or {}).get("effort", "high"))
    m = re.sub(r"^(swarm_ledger(?:_adv)?_\d+(?:_seq)?)_b[\d.]+k$", r"\1", s["method"])
    if eff != "high" and not m.startswith("reasoning_") and not m.endswith(f"_e{eff}"):
        m = f"{m}_e{eff}"
    return m, eff


def n_agents(s: dict, method: str) -> int | None:
    cfg = s.get("config") or {}
    if method.startswith("subagents_"):
        return int(cfg.get("max_workers") or method.split("_")[-1])
    if method.startswith("swarm_"):
        if cfg.get("n_agents"):
            return int(cfg["n_agents"])
        m = re.search(r"_(\d+)(?:_|$)", method)
        return int(m.group(1)) if m else None
    return None


def vliw_cycles(p: dict | None) -> int | None:
    m = re.search(r"34x48:(\d+)", str((p or {}).get("summary", "")))
    return int(m.group(1)) if m else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default=str(ROOT / "docs" / "data" / "site_runs.json"))
    args = ap.parse_args()
    runs_dir = Path(args.runs)
    sep.METRIC = "submitted"

    rows: list[dict] = []
    for suite, spec in SUITES.items():
        for task in spec["tasks"]:
            raw = []
            for f in sorted(runs_dir.glob(f"{task}__*/summary.json")):
                s = json.loads(f.read_text())
                if s.get("task") != task or s.get("model") not in spec["models"] or s.get("stop_reason") not in NATURAL:
                    continue
                if "witness" in s["method"]:
                    continue
                raw.append(s)
            cells: dict[str, list[dict]] = collections.defaultdict(list)
            for s in raw:
                cells[method_key(s)[0]].append(s)
            curve = sep.serial_curve(cells)
            for s in raw:
                m, eff = method_key(s)
                sel = selected_checkpoint(s)
                tt, tw = tail_fracs(s)
                u = s["usage"]
                row = {
                    "run_id": s["run_id"], "suite": suite, "task": task, "model": s["model"], "method": m,
                    "effort": eff,
                    "best_hidden": round(float(sep.submitted(s)), 2),
                    "best_public": round(float(s.get("final_public_score") if s.get("final_public_score") is not None
                                               else (sel["public_score"] if sel else s["best_public_score"])), 2),
                    "credited": round(float(sep.credited(s)), 2),
                    "credited_public": round(float(sel["public_score"] if sel else s["best_public_score"]), 2),
                    "weighted_tokens": round(float(u["weighted_tokens"]), 1),
                    "cost_actual_usd": round(float(u.get("cost_actual_usd", 0.0)), 4),
                    "cost_list_usd": round(float(u["cost_list_usd"]), 4),
                    "active_wall_min": round(float(s["wall_time_s"]) / 60.0, 1),
                    "stop_reason": s["stop_reason"],
                    "tail_tok_frac": tt, "tail_wall_frac": tw,
                }
                if task in FINDINGS_TASKS:
                    fm = findings_metrics(runs_dir / s["run_id"])
                    if fm is not None:
                        row["findings"] = fm
                if task == "vliw_kernel":
                    cyc = vliw_cycles(sel)
                    if cyc:
                        row["physical"] = f"{cyc:,}c"
                n = n_agents(s, s["method"])
                if n and n >= 2 and curve:
                    x = sep.invert(curve, row["best_hidden"])
                    per = row["weighted_tokens"] / n
                    lb = x is None
                    if lb:
                        x = curve[-1][0]
                    row.update({"n_agents": n, "lambda": round(math.log(x / per) / math.log(n), 3), "lambda_lb": lb})
                rows.append(row)
            print(f"{suite:9s} {task:22s} {len(raw):3d} runs  serial-curve points={len(curve)}")

    out = {
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "metric": "best_hidden = hidden score of the artifact the method SUBMITTED (final_hidden_score, after the "
                  "method's own selection; prereg addendum 17). credited = old metric: hidden score of the max-harness-"
                  "public checkpoint across the curve. Natural-stopping runs only. cost_list_usd = official list prices.",
        "lambda": "Ord lambda: the N-agent run's SUBMITTED score placed on a serial curve built from public-selected "
                  "best-so-far of reasoning_high / restarts_2 / restarts_4 / continue_2 runs on the same task; "
                  "lambda_lb = score above the serial ceiling (lower bound).",
        "wall_note": "active_wall_min excludes grading; some 2026-12-06 runs still include a spend-governor pause.",
        "suites": {k: v["tasks"] for k, v in SUITES.items()},
        "runs": rows,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
