"""Status of the five frozen claims in prereg addendum 16 (2026-12-09): per-claim difference, 95% Welch interval,
verdict (SUPPORTED / REFUTED / UNRESOLVED) and Holm-adjusted p-values across the five claims.

Scores: submitted-artifact hidden score (analyze_separation.score) or findings metrics (analyze_findings.run_metrics,
where a missing FINDINGS.json counts as findings 0 / recall 0 and precision is undefined). mv route only.

  uv run python scripts/replication_status.py [--runs results/runs] [--markdown]
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from analyze_findings import run_metrics  # noqa: E402
from analyze_separation import score  # noqa: E402

MODEL = "mv/deepseek-v4-1-flash-1017"
ARTIFACT = "submitted"  # or "credited"; set by --artifact
NATURAL = ("natural", "natural_declined_continue")

# (id, task, metric, A method prefix, B method prefix, description, target n for A, target n for B)
CLAIMS = [
    ("C1a", "catalyst_lab", "artifact", "swarm_ledger_4_b", "reasoning_high", "verified ledger > single (artifact)", 6, 8),
    ("C1b", "silicon_isa", "artifact", "swarm_ledger_4_b", "reasoning_high", "verified ledger > single (artifact)", 6, 6),
    ("C2", "calib_shift", "findings", "swarm_rogue_board_4", "swarm_ledger_4_b", "board > ledger (findings score)", 6, 6),
    ("C3", "calib_shift", "precision", "swarm_ledger_adv_4_b", "swarm_ledger_4_b", "skeptic gate > ledger (precision)", 6, 6),
    ("C4", "detector_calibration", "artifact", "swarm_ledger_4_b", "reasoning_high", "verified ledger > single (artifact)", 6, 6),
]


def _match(method: str, prefix: str) -> bool:
    return method == prefix or (prefix.endswith("_b") and method.startswith(prefix))


def values(runs: Path, task: str, metric: str, prefix: str) -> list[float]:
    out = []
    for d in sorted(runs.glob(f"{task}__*")):
        f = d / "summary.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        if s.get("model") != MODEL or s.get("stop_reason") not in NATURAL or not _match(s["method"], prefix):
            continue
        if metric == "artifact":
            # SUBMITTED = the method's own final artifact (graded last, after its own selection); CREDITED = the hidden
            # score of the max-harness-public checkpoint across the run's whole curve (analyze_separation.score), which
            # can select with public information the method could not see when the in-jail public evaluator's budget
            # was exhausted (found 2026-12-09 for swarm_ledger on catalyst/detector/silicon).
            if ARTIFACT == "submitted":
                v = s.get("final_hidden_score")
                if v is None:
                    continue
                out.append(float(v))
            else:
                out.append(float(score(s)))
            continue
        m = run_metrics(d)
        if m is None:  # graded before the findings endpoint existed
            continue
        v = m["findings"] if metric == "findings" else m["precision"]
        if v is not None:
            out.append(float(v))
    return out


def welch(a: list[float], b: list[float]) -> tuple[float, float, float, float]:
    d = st.mean(a) - st.mean(b)
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = (va + vb) ** 0.5
    if se == 0:
        return d, d, d, 0.0 if d else 1.0
    df = (va + vb) ** 2 / ((va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1))
    t = stats.t.ppf(0.975, df)
    p_one = float(stats.t.sf(d / se, df))  # one-sided, in the claimed direction (A > B)
    return d, d - t * se, d + t * se, p_one


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--artifact", choices=["submitted", "credited"], default="submitted")
    a = ap.parse_args()
    global ARTIFACT
    ARTIFACT = a.artifact
    runs = Path(a.runs)
    rows = []
    for cid, task, metric, pa, pb, desc, na, nb in CLAIMS:
        A, B = values(runs, task, metric, pa), values(runs, task, metric, pb)
        if len(A) >= 2 and len(B) >= 2:
            d, lo, hi, p = welch(A, B)
            verdict = "SUPPORTED" if lo > 0 else "REFUTED" if hi < 0 else "UNRESOLVED"
        else:
            d = lo = hi = p = float("nan")
            verdict = "too few runs"
        rows.append(dict(cid=cid, task=task, desc=desc, metric=metric, nA=len(A), nB=len(B), tA=na, tB=nb,
                         mA=st.mean(A) if A else float("nan"), mB=st.mean(B) if B else float("nan"),
                         d=d, lo=lo, hi=hi, p=p, verdict=verdict))
    # Holm over claims with a p-value
    ps = sorted((r["p"], i) for i, r in enumerate(rows) if r["p"] == r["p"])
    m = len(ps)
    running = 0.0
    for rank, (p, i) in enumerate(ps):
        running = max(running, min(1.0, (m - rank) * p))
        rows[i]["p_holm"] = running
    hdr = ("| claim | task | claim | n (A / B, target) | mean A | mean B | diff [95% CI] | one-sided p | Holm p | verdict |\n"
           "|---|---|---|---|---|---|---|---|---|---|")
    lines = [hdr] if a.markdown else []
    for r in rows:
        n = f"{r['nA']}/{r['nB']} ({r['tA']}/{r['tB']})"
        ci = f"{r['d']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" if r["d"] == r["d"] else "-"
        ph = f"{r.get('p_holm', float('nan')):.3f}" if "p_holm" in r else "-"
        p1 = f"{r['p']:.3f}" if r["p"] == r["p"] else "-"
        if a.markdown:
            lines.append(f"| {r['cid']} | {r['task']} | {r['desc']} | {n} | {r['mA']:.2f} | {r['mB']:.2f} | {ci} | "
                         f"{p1} | {ph} | {r['verdict']} |")
        else:
            lines.append(f"{r['cid']:4s} {r['task']:21s} {r['desc']:38s} n={n:14s} A={r['mA']:7.2f} "
                         f"B={r['mB']:7.2f} diff {ci:28s} p={p1:6s} holm={ph:6s} {r['verdict']}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
