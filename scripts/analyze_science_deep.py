"""Deep cross-run scientific diagnostics: Goodharting/overfitting under scaling, edit efficiency, stopping priors, and N=2 pair anatomy."""

from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def main() -> None:
    runs = []
    for p in sorted(glob.glob("results/runs/*/summary.json")):
        s = json.load(open(p))
        if s.get("best_hidden_score", 0) < 10:
            continue
        if s.get("stop_reason") not in ("natural", "natural_declined_continue"):
            continue
        runs.append(s)

    print(f"Loaded {len(runs)} natural-stopping Wave-2 runs\n")

    # 1. Inspect vliw_kernel swarm_rogue_board_2 (103.3 hid!)
    rb2_path = Path("results/runs/vliw_kernel__ds__deepseek-flash__swarm_rogue_board_2__r1/summary.json")
    if rb2_path.exists():
        rb2 = json.loads(rb2_path.read_text())
        print("=== VLIW N=2 CHAT BOARD (103.3 HID RECORD) TIMELINE ===")
        prev = 0.0
        for pt in rb2.get("curve", []):
            h = float(pt.get("hidden_score", 0.0))
            if h > prev + 0.4 or h >= 100.0:
                print(
                    f"  {pt.get('agent_id'):3s} {pt.get('event'):11s} wall={pt.get('wall_time_s',0)/60:5.1f}m "
                    f"pub={pt.get('public_score',0):5.1f} hid={h:5.1f} | {pt.get('summary','')[:85]}"
                )
                prev = max(prev, h)

    # 2. Goodharting / Generalization Gap (pub - hid) vs Compute Scaling
    print("\n=== GOODHARTING / PUBLIC-MINUS-HIDDEN GAP BY TASK & SCALING FAMILY ===")
    def fam(m: str) -> str:
        if m.startswith("reasoning_"):
            return "1_effort"
        if m.startswith("elo_"):
            return "2_elo"
        if m.startswith(("continue_", "restarts_")):
            return "3_sequential"
        if m.startswith("subagents"):
            return "5_subagents"
        return "4_peer_swarm"

    for t in ("vliw_kernel", "spectral_compress", "circuit_synth", "mini_db"):
        tr = [r for r in runs if r["task"] == t]
        if not tr:
            continue
        gaps = [r["best_public_score"] - r["best_hidden_score"] for r in tr]
        wtoks = [np.log10(max(1e4, r["usage"]["weighted_tokens"])) for r in tr]
        corr = float(np.corrcoef(wtoks, gaps)[0, 1]) if len(tr) >= 4 else float("nan")
        print(f"\nTask {t} (n={len(tr)}, overall pub-hid mean={np.mean(gaps):+.2f}, corr(log10 wTok, gap)={corr:+.2f}):")
        by_f: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        for r in tr:
            by_f[fam(r["method"])].append((
                r["best_public_score"] - r["best_hidden_score"],
                r["usage"]["weighted_tokens"] / 1e6,
                r["best_hidden_score"],
            ))
        for f_name, vals in sorted(by_f.items()):
            gs = [v[0] for v in vals]
            ws = [v[1] for v in vals]
            hs = [v[2] for v in vals]
            print(f"  {f_name:14s} (n={len(vals):2d}): mean_gap={np.mean(gs):+5.2f} (max={max(gs):+5.2f}) | med_wtok={np.median(ws):4.2f}M | mean_hid={np.mean(hs):5.1f}")

    # 3. Model Comparison: Valid-Commit Rate, Calls, Tokens/Call, and Stopping Horizons
    print("\n=== MODEL ANATOMY (Valid Rate, Reasoning/Call, Wall Time) ===")
    by_tm: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        if r["method"] in ("reasoning_low", "reasoning_high", "reasoning_max", "continue_2", "restarts_2"):
            by_tm[(r["task"], r["model"])].append(r)
    for (t, mod), rs in sorted(by_tm.items()):
        v_rates, imp_rates, reas_per_call, walls = [], [], [], []
        for r in rs:
            c = [pt for pt in r.get("curve", []) if pt.get("event") != "init"]
            if c:
                v_rates.append(sum(1 for pt in c if pt.get("valid")) / len(c))
                prev_p = 0.0
                imps = 0
                for pt in c:
                    p = float(pt.get("public_score", 0.0))
                    if pt.get("valid") and p > prev_p + 1e-4:
                        imps += 1
                        prev_p = p
                imp_rates.append(imps / len(c))
            u = r["usage"]
            reas_per_call.append(u.get("reasoning_tokens", 0) / max(1, r["llm_calls"]))
            walls.append(r["wall_time_s"] / 60.0)
        print(
            f"  {t:18s} {mod:30s} (n={len(rs):2d}) | valid={100*np.mean(v_rates):4.0f}% | "
            f"improve={100*np.mean(imp_rates):4.0f}% | reas/call={np.mean(reas_per_call):5.0f} | med_wall={np.median(walls):5.1f}m"
        )

    # 4. Effort x Scaffolding 2D Slice on VLIW (mv/ vs ds/ sanity check + Low vs High repeats!)
    print("\n=== VLIW 2D EFFORT x SCAFFOLDING + 3-LAB WALL CHECK ===")
    for r in sorted([x for x in runs if x["task"] == "vliw_kernel"], key=lambda x: (x["model"], x["method"])):
        if r["method"] in ("reasoning_low", "reasoning_high", "reasoning_max", "continue_2", "continue_2_elow", "restarts_2", "swarm_notalk_2", "swarm_rogue_board_2", "swarm_notalk_4", "swarm_rogue_board_4", "subagents_4"):
            print(
                f"  {r['model']:30s} {r['method']:22s} | hid={r['best_hidden_score']:5.1f} | "
                f"wtok={r['usage']['weighted_tokens']/1e6:4.2f}M | list=${r['usage']['cost_list_usd']:5.2f} | wall={r['wall_time_s']/60:5.1f}m"
            )


if __name__ == "__main__":
    main()
