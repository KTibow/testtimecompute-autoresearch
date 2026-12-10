"""Prereg addendum 20 live status: swarm vs token-matched best-of-k single runs, per model and task.

Swarms without a final pick (board, notalk) are scored by the re-pick rule (scripts/swarm_repick.py); other methods by
what they submitted. Single runs = reasoning_v2_high (calib_shift, benchmark protocol) or reasoning_high (others).
Best-of-k: mean over all k-subsets of the single pool of the subset's member with the highest final public score;
k = round(method tokens / single tokens), capped at the pool size (flagged). Usage:
    uv run python scripts/addendum20_status.py [--model sub/claude-sonnet-5-5]
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_findings import run_metrics  # noqa: E402
from swarm_repick import repick  # noqa: E402

NAT = ("natural", "natural_declined_continue")
TASKS = {"calib_shift": "reasoning_v2_high", "reverse_engineer_v3": "reasoning_high", "superopt_v3": "reasoning_high"}
METHODS = ("swarm_rogue_board_4", "swarm_notalk_4", "subagents_4", "swarm_ledger_4", "restarts_4")
REPICK = ("swarm_rogue_board_4", "swarm_notalk_4")


def runs(task: str, model: str, method: str) -> list[dict]:
    out = []
    for d in sorted(Path("results/runs").glob(f"{task}__{model.replace('/', '__')}__{method}*__r*")):
        f = d / "summary.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        if s.get("stop_reason") not in NAT:
            continue
        r = {"run": d.name.split("__")[-1], "tokens": float(s["usage"]["weighted_tokens"]),
             "public": float(s["final_public_score"]), "hidden": float(s["final_hidden_score"]), "net": None}
        if any(s["method"].startswith(m) for m in REPICK):
            rp = repick(d)
            if rp:
                r.update(public=rp["public"], hidden=rp["hidden"], net=rp.get("net"))
        elif task == "calib_shift":
            m = run_metrics(d)
            r["net"] = m["net"] if m else None
        out.append(r)
    return out


def best_of_k(pool: list[dict], k: int, key: str) -> float | None:
    vals = [max(c, key=lambda r: r["public"])[key] for c in itertools.combinations(pool, k)]
    vals = [v for v in vals if v is not None]
    return st.mean(vals) if vals else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sub/claude-sonnet-5-5")
    a = ap.parse_args()
    for task, single in TASKS.items():
        pool = runs(task, a.model, single)
        if not pool:
            continue
        tok1 = st.mean(r["tokens"] for r in pool)
        nets = [r["net"] for r in pool if r["net"] is not None]
        print(f"== {task} | singles n={len(pool)} hidden {[round(r['hidden'], 1) for r in pool]}"
              + (f" net {[round(x, 2) for x in nets]}" if nets else ""))
        for m in METHODS:
            rs = runs(task, a.model, m)
            if not rs:
                continue
            ratio = st.mean(r["tokens"] for r in rs) / tok1
            k_want = max(1, round(ratio))
            k = min(k_want, len(pool))
            hid = st.mean(r["hidden"] for r in rs)
            bok = best_of_k(pool, k, "hidden")
            line = (f"   {m:22s} n={len(rs)} tokens {ratio:4.1f}x -> best-of-{k}{'(capped from ' + str(k_want) + ')' if k < k_want else ''}"
                    f" | hidden {hid:6.1f} vs {bok:6.1f} ({hid - bok:+5.1f}) [{', '.join(f'{r['hidden']:.1f}' for r in rs)}]")
            mnets = [r["net"] for r in rs if r["net"] is not None]
            if mnets and nets:
                bn = best_of_k([r for r in pool if r["net"] is not None], min(k, len(nets)), "net")
                line += f" | net {st.mean(mnets):+.2f} vs {bn:+.2f} ({st.mean(mnets) - bn:+.2f})"
            print(line)


if __name__ == "__main__":
    main()
