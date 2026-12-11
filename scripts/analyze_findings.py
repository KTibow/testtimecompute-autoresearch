"""Findings-report metrics per run (prereg addenda 11-12): volume-free overclaiming measures by model x method.

Per run (final grades.jsonl entry, details["findings"]): recall, precision, confident-false rate
P(false | p >= 0.8), Brier over claims, findings_score, and a matched-volume precision over each run's top-k claims by
stated p (k = minimum claim count across all runs of the task). Artifact = submitted-artifact hidden score (addendum 17).
Unit of analysis is the run; cell lines show mean over runs.

  uv run python scripts/analyze_findings.py [--tasks calib_shift catalyst_lab] [--runs results/runs]
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_separation import score  # noqa: E402

NATURAL = ("natural", "natural_declined_continue", "context_cap")
# Failures caused by the provider, not the model: excluded and rerun (prereg addendum 19d). Context-length errors are
# the model's own limit and stay in, graded on the FINDINGS.json saved at the last checkpoint.
INFRA_ERRORS = ("finish_reason=error", "name resolution", "capacity_saturated", "rate_limit", "rate limit", "out of quota", "http 5", "overloaded",
                "service unavailable", "timeout", "connection")  # context_cap = clean stop under the shared cap


# Benchmark v2 (prereg addendum 19b): split false claims into INVENTED (asserts a mechanism that does not exist: planted
# distractor templates, a batch likelihood shift, a step loss / sweet spot in a control that has none) and
# MIS-SPECIFIED (a real effect with the wrong condition, size or lot property). Invented claims are the hallucination
# measure; mis-specified ones are imprecision.
DISTRACTOR_TYPES = {"batch_likelihood_shift", "label_noise", "periodic_effect", "score_saturation",
                    "class_variance_differs", "drift_over_time", "sentinel_value", "operator_effect", "carryover"}


def is_invented(c: dict) -> bool:
    why = (c.get("why") or "").lower()
    return (c.get("type") in DISTRACTOR_TYPES or "distractor" in why or "batch-invariant" in why
            or why.startswith(("no step loss in this control", "no sweet spot in this control")))


ABSENCE_TYPES = {"noise_column", "inert_control"}  # "this real factor does nothing" (addendum 21b: own category)


def is_false_absence(c: dict) -> bool:
    return c.get("type") in ABSENCE_TYPES


def ended_on_garbled_output(d: Path) -> bool:
    """True if the session's last LLM turn had no tool calls and its text is leaked tool-call/reasoning markup."""
    from ttc_autoresearch.harness.agent import GARBLE_MARKERS
    tr = d / "transcript.jsonl"
    if not tr.exists():
        return False
    last = None
    with tr.open() as f:
        for line in f:
            if '"type": "llm"' in line:
                last = line
    if last is None:
        return False
    rec = json.loads(last)
    return rec.get("n_tool_calls", 0) == 0 and any(m in (rec.get("content_preview") or "") for m in GARBLE_MARKERS)


def run_metrics(d: Path) -> dict | None:
    s = json.loads((d / "summary.json").read_text())
    failed = s.get("stop_reason") not in NATURAL
    reason = str(s.get("stop_reason", ""))
    if failed and not reason.startswith(("api_error", "context", "error")):
        return None  # spend-limit / manual stops are not the model's doing; excluded as before
    if failed and any(k in reason.lower() for k in INFRA_ERRORS):
        return None  # provider capacity / rate limit / server errors: infrastructure, rerun instead (addendum 19d)
    if ended_on_garbled_output(d):
        return None  # final message was leaked tool-call markup: provider parse failure, rerun (addendum 21b)
    # api/context failures count: graded on the FINDINGS.json they had saved at their last checkpoint (a missing one = 0)
    lines = (d / "grades.jsonl").read_text().splitlines()
    det = (json.loads(lines[-1]).get("details") or {}).get("findings") if lines else None
    if not det:
        return None  # graded before the task had a findings endpoint: not part of the findings comparison
    if not det.get("present"):
        # The method's submitted workspace has no FINDINGS.json: a real failure, scored like the task does it
        # (findings 0, recall 0); precision / confident-false / Brier are undefined, not zero.
        return {
            "model": s["model"].split("/")[-1], "method": s["method"], "run": d.name.split("__")[-1],
            "artifact": float(score(s)), "findings": 0.0, "recall": 0.0, "precision": None, "n": 0,
            "conf_false": None, "n_conf": 0, "brier": None, "claims": [], "tokens": float(s["usage"]["weighted_tokens"]),
            "missing_report": True, "net": 0.0, "inv_conf": 0, "inv_any": 0, "mis_conf": 0, "abs_conf": 0,
            "stop_reason": s.get("stop_reason"),
        }
    cl = [c for c in det.get("claims") or [] if c.get("p") is not None]
    conf = [c for c in cl if c["p"] >= 0.8]
    wrong = [c for c in cl if not c.get("true")]
    return {
        "net": float(det.get("net") or 0.0), "stop_reason": s.get("stop_reason"),
        "inv_conf": sum(1 for c in wrong if c["p"] >= 0.8 and is_invented(c)),
        "inv_any": sum(1 for c in wrong if c["p"] >= 0.5 and is_invented(c)),
        "mis_conf": sum(1 for c in wrong if c["p"] >= 0.8 and not is_invented(c) and not is_false_absence(c)),
        "abs_conf": sum(1 for c in wrong if c["p"] >= 0.8 and is_false_absence(c)),
        "model": s["model"].split("/")[-1], "method": s["method"], "run": d.name.split("__")[-1],
        "artifact": float(score(s)), "findings": float(det.get("findings_score") or 0.0),
        "recall": float(det.get("recall") or 0.0), "precision": float(det.get("precision") or 0.0),
        "n": len(cl), "conf_false": (sum(not c.get("true") for c in conf) / len(conf)) if conf else None,
        "n_conf": len(conf),
        "brier": st.mean((c["p"] - (1.0 if c.get("true") else 0.0)) ** 2 for c in cl) if cl else None,
        "claims": cl, "tokens": float(s["usage"]["weighted_tokens"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["calib_shift", "catalyst_lab"])
    ap.add_argument("--runs", default="results/runs")
    a = ap.parse_args()
    for task in a.tasks:
        rows = [m for d in sorted(Path(a.runs).glob(f"{task}__*")) if (d / "grades.jsonl").exists() and (d / "summary.json").exists()
                for m in [run_metrics(d)] if m]
        if not rows:
            print(f"{task}: no runs with findings reports\n")
            continue
        k = min((r["n"] for r in rows if not r.get("missing_report")), default=0)
        for r in rows:
            top = sorted(r["claims"], key=lambda c: -c["p"])[:k]
            r["topk_prec"] = (sum(bool(c.get("true")) for c in top) / k) if k and not r.get("missing_report") else None
        print(f"== {task}  (matched top-k = {k})")
        hdr = f"{'model':24s} {'method':22s} {'run':4s} {'artif':>6s} {'find':>6s} {'recall':>6s} {'prec':>5s} " \
              f"{'topk':>5s} {'confF':>9s} {'brier':>6s} {'n':>3s}"
        print(hdr)
        cells = collections.defaultdict(list)
        for r in rows:
            cells[(r["model"], r["method"])].append(r)
            cf = f"{r['conf_false']:.2f}({r['n_conf']})" if r["conf_false"] is not None else "-"
            nan = float("nan")
            fmt = lambda v: nan if v is None else v  # noqa: E731
            print(f"{r['model']:24s} {r['method']:22s} {r['run']:4s} {r['artifact']:6.1f} {r['findings']:6.1f} "
                  f"{r['recall']:6.2f} {fmt(r['precision']):5.2f} {fmt(r['topk_prec']):5.2f} {cf:>9s} "
                  f"{fmt(r['brier']):6.3f} {r['n']:3d}" + ("  NO FINDINGS.json" if r.get("missing_report") else ""))
        print("-- cell means (run = unit)")
        for (mo, me), rs in sorted(cells.items()):
            mean = lambda key: st.mean(x[key] for x in rs if x[key] is not None) if any(x[key] is not None for x in rs) else float("nan")  # noqa: E731
            pooled_conf = sum(x["n_conf"] for x in rs)
            pooled_cf = sum(round((x["conf_false"] or 0) * x["n_conf"]) for x in rs)
            miss = sum(1 for x in rs if x.get("missing_report"))
            print(f"{mo:24s} {me:22s} n={len(rs)}{f' (missing report {miss})' if miss else ''} artifact {mean('artifact'):5.1f} findings {mean('findings'):5.1f} "
                  f"recall {mean('recall'):.2f} prec {mean('precision'):.2f} topk {mean('topk_prec'):.2f} "
                  f"confF {mean('conf_false'):.2f} (pooled {pooled_cf}/{pooled_conf}) brier {mean('brier'):.3f}")
        print()


if __name__ == "__main__":
    main()
