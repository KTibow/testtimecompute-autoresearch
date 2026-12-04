"""Mechanistic & statistical analysis of test-time compute scaling across all completed runs.

Answers four core scientific questions:
1. Punctuated Equilibrium vs Smooth Hill-Climbing: what fraction of gains above the
   baseline plateau come from discrete representation jumps, and when do they occur?
2. Tail Waste & Natural Stopping Calibration: how much wall time and token budget is
   spent AFTER the last >= +0.2 pt improvement, by model family and method family?
3. Within-Cell Variance & Replication Power: across replicated cells (n >= 2), how
   large is sigma_within relative to between-method differences (why n=1 flips sign)?
4. Algorithmic Taxonomy of Winning Artifacts: inspect committed code in each run's
   workspace to classify concrete algorithmic regimes (e.g., 16-bit SWAR on VLIW,
   rANS/arithmetic vs lzma on Spectral, SAT/exact vs heuristic on Circuit Synth).
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "results" / "runs"
OUT_JSON = ROOT / "docs" / "data" / "mechanisms_summary.json"


def load_completed_runs() -> list[dict[str, Any]]:
    runs = []
    for p in sorted(RUNS_DIR.glob("*/summary.json")):
        d = json.loads(p.read_text())
        if d.get("stop_reason") not in ("natural", "natural_declined_continue"):
            continue
        d["_dir"] = p.parent
        # Normalize method name with effort suffix when non-high for non-reasoning methods
        m = d.get("method", "")
        eff = (d.get("config") or {}).get("effort", "high")
        if not m.startswith("reasoning_") and eff != "high" and f"_e{eff}" not in m:
            m = f"{m}_e{eff}"
        d["_method_norm"] = m
        d["_effort"] = eff
        runs.append(d)
    return runs


def model_family(model: str) -> str:
    if "deepseek" in model:
        return "DeepSeek-V4.1-Flash"
    if "glm" in model:
        return "GLM-5.4"
    if "mistral" in model:
        return "Mistral-Large-4"
    return model


def method_family(m: str) -> str:
    if m.startswith("reasoning_witness"):
        return "witness"
    if m.startswith("reasoning_"):
        return "effort"
    if m.startswith("continue_"):
        return "continue"
    if m.startswith("restarts"):
        return "restarts"
    if m.startswith("elo_"):
        return "elo"
    if m.startswith("subagents"):
        return "subagents"
    if m.startswith("swarm_notalk"):
        return "swarm_indep"
    if m.startswith("swarm_"):
        return "swarm_comm"
    return "other"


def analyze_trajectory(run: dict[str, Any]) -> dict[str, Any]:
    ev_path = run["_dir"] / "events.jsonl"
    if not ev_path.exists():
        return {}
    events = [json.loads(l) for l in ev_path.read_text().splitlines() if l.strip()]
    if not events:
        return {}

    final_wall = float(run.get("wall_time_s") or 0.0)
    final_wtok = float((run.get("usage") or {}).get("weighted_tokens") or 0.0)
    best_hid = float(run.get("best_hidden_score") or 0.0)

    # Track running best hidden score over time
    cur_best = 0.0
    t_first_valid = None
    t_last_meaningful = 0.0  # last >= +0.20 pt jump in hidden score
    wtok_last_meaningful = 0.0
    t_peak = 0.0
    wtok_peak = 0.0
    jumps: list[dict[str, Any]] = []

    for e in events:
        t = float(e.get("wall_time_s") or 0.0)
        h = float(e.get("hidden_score") or 0.0)
        v = bool(e.get("valid"))
        u = e.get("usage") or {}
        wt = float(u.get("weighted_tokens") or 0.0)
        if v and h > 0 and t_first_valid is None:
            t_first_valid = t
        if v and h > cur_best + 1e-6:
            delta = h - cur_best
            if cur_best > 0:  # exclude initial 0 -> baseline valid commit
                jumps.append({
                    "from": round(cur_best, 3),
                    "to": round(h, 3),
                    "delta": round(delta, 3),
                    "t_s": round(t, 1),
                    "t_frac": round(t / final_wall, 3) if final_wall > 0 else 0.0,
                    "wtok_frac": round(wt / final_wtok, 3) if final_wtok > 0 else 0.0,
                    "agent": e.get("agent_id", ""),
                    "event": e.get("event", ""),
                })
            if delta >= 0.20 or cur_best == 0:
                t_last_meaningful = t
                wtok_last_meaningful = wt
            cur_best = h
            t_peak = t
            wtok_peak = wt

    tail_wall_frac = max(0.0, 1.0 - (t_last_meaningful / final_wall)) if final_wall > 0 else 0.0
    tail_wtok_frac = max(0.0, 1.0 - (wtok_last_meaningful / final_wtok)) if final_wtok > 0 else 0.0

    # Largest post-valid jump
    max_jump = max((j["delta"] for j in jumps), default=0.0)
    total_post_valid_gain = sum(j["delta"] for j in jumps)
    max_jump_share = (max_jump / total_post_valid_gain) if total_post_valid_gain > 0.1 else 0.0
    max_jump_obj = max(jumps, key=lambda j: j["delta"]) if jumps else None

    return {
        "n_events": len(events),
        "n_post_valid_jumps": len(jumps),
        "t_first_valid_s": t_first_valid,
        "t_last_meaningful_s": t_last_meaningful,
        "t_peak_s": t_peak,
        "tail_wall_frac": round(tail_wall_frac, 4),
        "tail_wtok_frac": round(tail_wtok_frac, 4),
        "total_post_valid_gain": round(total_post_valid_gain, 3),
        "max_jump": round(max_jump, 3),
        "max_jump_share": round(max_jump_share, 4),
        "max_jump_t_frac": max_jump_obj["t_frac"] if max_jump_obj else None,
        "best_hid": round(best_hid, 3),
    }


def classify_artifact(run: dict[str, Any]) -> dict[str, Any]:
    task = run["task"]
    target_map = {
        "vliw_kernel": "kernel.py",
        "spectral_compress": "codec.py",
        "circuit_synth": "synthesize.py",
    }
    target_fn = target_map.get(task)
    blob = ""
    if target_fn:
        for cand in [run["_dir"] / "workspace" / target_fn, run["_dir"] / "best_workspace" / target_fn]:
            if cand.exists():
                blob = cand.read_text(errors="ignore")
                break
    low = blob.lower()

    if task == "vliw_kernel":
        # Distinguish genuine 16-bit SWAR (packing 2 conv values per 32-bit lane with 65536 / <<16 / K_BIAS)
        # from ISA vpack_even/vpack_odd (which all int32 kernels use for 2x2 maxpool).
        has_swar = bool(
            re.search(r"swar|16[-_ ]?bit|65536|<<\s*16|>>\s*20|k_bias|16384|packed.*half|two.*16|high\s+half", low)
        )
        has_scalar_offload = bool(
            re.search(r"scalar\s+(path|offload|alu.*take|conv|mac|work|lane|group|slice|output|strip)", low)
        )
        if has_swar and has_scalar_offload:
            regime = "16bit_SWAR+scalar_offload"
        elif has_swar:
            regime = "16bit_SWAR"
        elif has_scalar_offload:
            regime = "int32_vec+scalar_offload"
        else:
            regime = "int32_vector_only"
        return {"regime": regime, "has_swar": has_swar, "has_scalar_offload": has_scalar_offload}

    if task == "spectral_compress":
        has_rans = bool(re.search(r"\brans\b|range_cod|arith.*cod|ans_enc|tans|r_ans", low))
        has_lpc_ar = bool(re.search(r"\blpc\b|levinson|ar\(|autoregress|least.?squares|lstsq|ols|predict.*coeff", low))
        has_grammar_ppm = bool(re.search(r"\bppm\b|context.?model|order[-_ ]?[23456]|bwt|mtf|sequitur|grammar", low))
        has_lzma_only = bool(re.search(r"import lzma|lzma\.compress", low)) and not has_rans
        tags = []
        if has_rans:
            tags.append("rANS/arith")
        if has_lpc_ar:
            tags.append("AR/LPC")
        if has_grammar_ppm:
            tags.append("PPM/context")
        if has_lzma_only:
            tags.append("lzma_backend")
        return {"regime": "+".join(tags) if tags else "basic", "has_rans": has_rans, "has_lpc_ar": has_lpc_ar, "has_grammar_ppm": has_grammar_ppm}

    if task == "circuit_synth":
        has_sat = bool(re.search(r"pysat|z3|sat_solv|cnf|dpll|cdcl", low))
        has_exact_bfs = bool(re.search(r"meet.?in.?the.?middle|mitm|exact.*synth|npn|canon|truth.?table.*bfs|aig", low))
        has_esop_anf = bool(re.search(r"\besop\b|\banf\b|reed.?muller|zhegalkin|xor.*decomp|shannon|davio", low))
        has_sa_local = bool(re.search(r"simulat.*anneal|tabu|rewrit|resub|refactor|local.?search|genetic|beam", low))
        tags = []
        if has_sat:
            tags.append("SAT")
        if has_exact_bfs:
            tags.append("exact/AIG/NPN")
        if has_esop_anf:
            tags.append("ESOP/ANF/Shannon")
        if has_sa_local:
            tags.append("rewrite/SA")
        return {"regime": "+".join(tags) if tags else "heuristic", "has_sat": has_sat, "has_esop_anf": has_esop_anf, "has_sa_local": has_sa_local}

    return {"regime": "n/a"}


def bootstrap_ci(vals: list[float], n_boot: int = 4000, seed: int = 42) -> tuple[float, float, float]:
    if not vals:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    arr = list(vals)
    mean = sum(arr) / len(arr)
    if len(arr) == 1:
        return (mean, mean, mean)
    boots = []
    n = len(arr)
    for _ in range(n_boot):
        s = sum(arr[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    return (mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)])


def main() -> None:
    runs = load_completed_runs()
    print(f"Loaded {len(runs)} natural-stopping runs across {len(set(r['task'] for r in runs))} tasks and {len(set(model_family(r['model']) for r in runs))} labs.\n")

    enriched = []
    for r in runs:
        traj = analyze_trajectory(r)
        art = classify_artifact(r)
        enriched.append({
            "run_id": r["run_id"],
            "task": r["task"],
            "model": r["model"],
            "lab": model_family(r["model"]),
            "method": r["_method_norm"],
            "family": method_family(r["_method_norm"]),
            "effort": r["_effort"],
            "hid": float(r["best_hidden_score"]),
            "pub": float(r["best_public_score"]),
            "wtok": float((r.get("usage") or {}).get("weighted_tokens") or 0.0),
            "cost_list": float((r.get("usage") or {}).get("cost_list_usd") or 0.0),
            "wall_m": float(r.get("wall_time_s") or 0.0) / 60.0,
            "traj": traj,
            "artifact": art,
        })

    # 1. TAIL WASTE & PUNCTUATED EQUILIBRIUM BY LAB AND BY METHOD FAMILY
    print("=== 1. TAIL WASTE & BREAKTHROUGH CONCENTRATION BY MODEL LAB (Unsaturated 3 Tasks) ===")
    unsat = [e for e in enriched if e["task"] != "mini_db" and e["traj"]]
    for lab in sorted(set(e["lab"] for e in unsat)):
        sub = [e for e in unsat if e["lab"] == lab]
        tw = [e["traj"]["tail_wall_frac"] * 100 for e in sub]
        tt = [e["traj"]["tail_wtok_frac"] * 100 for e in sub]
        mjs = [e["traj"]["max_jump_share"] * 100 for e in sub if e["traj"]["total_post_valid_gain"] > 0.5]
        mjt = [e["traj"]["max_jump_t_frac"] * 100 for e in sub if e["traj"]["max_jump_t_frac"] is not None and e["traj"]["total_post_valid_gain"] > 0.5]
        print(
            f"  {lab:22s} (n={len(sub):2d}) | tail_wall={np.median(tw):4.1f}% (mean {np.mean(tw):4.1f}%) | "
            f"tail_wtok={np.median(tt):4.1f}% | top1_jump_share={np.median(mjs) if mjs else 0:4.1f}% | "
            f"top1_jump_at={np.median(mjt) if mjt else 0:4.1f}% of wall"
        )

    print("\n=== 2. TAIL WASTE & BREAKTHROUGH CONCENTRATION BY METHOD FAMILY (Unsaturated 3 Tasks) ===")
    for fam in ["effort", "continue", "restarts", "elo", "swarm_indep", "swarm_comm", "subagents"]:
        sub = [e for e in unsat if e["family"] == fam]
        if not sub:
            continue
        tw = [e["traj"]["tail_wall_frac"] * 100 for e in sub]
        tt = [e["traj"]["tail_wtok_frac"] * 100 for e in sub]
        mjs = [e["traj"]["max_jump_share"] * 100 for e in sub if e["traj"]["total_post_valid_gain"] > 0.5]
        mjt = [e["traj"]["max_jump_t_frac"] * 100 for e in sub if e["traj"]["max_jump_t_frac"] is not None and e["traj"]["total_post_valid_gain"] > 0.5]
        print(
            f"  {fam:14s} (n={len(sub):2d}) | tail_wall={np.median(tw):4.1f}% (mean {np.mean(tw):4.1f}%) | "
            f"tail_wtok={np.median(tt):4.1f}% | top1_jump_share={np.median(mjs) if mjs else 0:4.1f}% | "
            f"top1_jump_at={np.median(mjt) if mjt else 0:4.1f}% of wall"
        )

    # 3. WITHIN-CELL VARIANCE & REPLICATION POWER
    print("\n=== 3. WITHIN-CELL REPLICATE VARIANCE (sigma_within) ACROSS ALL REPLICATED CELLS (n >= 2) ===")
    cells: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for e in unsat:
        cells[(e["task"], e["lab"], e["method"])].append(e["hid"])
    rep_cells = {k: v for k, v in cells.items() if len(v) >= 2}
    stds = []
    for (task, lab, meth), vals in sorted(rep_cells.items()):
        sd = float(np.std(vals, ddof=1))
        stds.append((task, meth, len(vals), np.mean(vals), sd, max(vals) - min(vals), vals))
        print(
            f"  {task:17s} | {lab:19s} | {meth:22s} (n={len(vals)}) | "
            f"vals={[round(x, 2) for x in vals]} | mean={np.mean(vals):6.2f} | sd={sd:4.2f} | range={max(vals)-min(vals):4.2f}"
        )
    if stds:
        pooled_sd = math.sqrt(sum((n - 1) * (sd ** 2) for _, _, n, _, sd, _, _ in stds) / sum(n - 1 for _, _, n, _, _, _, _ in stds))
        print(f"  --> Pooled within-cell SD across {len(stds)} replicated cells: sigma_within = {pooled_sd:.2f} pts")
        print(f"      (Minimum detectable difference at 95% two-sided power: n=1 -> +/-{1.96*math.sqrt(2)*pooled_sd:.2f} pts; n=2 -> +/-{1.96*pooled_sd:.2f} pts; n=4 -> +/-{1.96*pooled_sd/math.sqrt(2):.2f} pts)")

    # 4. ALGORITHMIC REGIME TAXONOMY vs SCORE
    print("\n=== 4. ALGORITHMIC REGIME TAXONOMY vs HIDDEN SCORE ===")
    for task in ["vliw_kernel", "spectral_compress", "circuit_synth"]:
        sub = [e for e in unsat if e["task"] == task]
        by_reg = defaultdict(list)
        for e in sub:
            by_reg[e["artifact"]["regime"]].append(e)
        print(f"\nTask: {task} (n={len(sub)})")
        for reg, items in sorted(by_reg.items(), key=lambda kv: -np.mean([x["hid"] for x in kv[1]])):
            hids = [x["hid"] for x in items]
            wtoks = [x["wtok"] / 1e6 for x in items]
            meths = sorted(set(x["method"] for x in items))
            print(
                f"  {reg:28s} (n={len(items):2d}) | hid={np.mean(hids):6.2f} [{min(hids):5.1f}..{max(hids):5.1f}] | "
                f"med_wTok={np.median(wtoks):4.2f}M | methods={meths[:5]}"
            )

    # 5. VLIW SWAR BREAKTHROUGH PROBABILITY BY METHOD CLASS (DeepSeek)
    print("\n=== 5. VLIW REPRESENTATION-BREAKTHROUGH RATE (hid >= 99.0 / 16-bit SWAR) — DeepSeek ===")
    vliw_ds = [e for e in unsat if e["task"] == "vliw_kernel" and e["lab"] == "DeepSeek-V4.1-Flash"]
    by_m = defaultdict(list)
    for e in vliw_ds:
        by_m[e["method"]].append(e)
    for m, items in sorted(by_m.items(), key=lambda kv: -np.mean([x["hid"] for x in kv[1]])):
        hits = sum(1 for x in items if x["hid"] >= 99.0)
        mean_h, lo, hi = bootstrap_ci([x["hid"] for x in items])
        print(
            f"  {m:24s} (n={len(items)}) | breakthrough={hits}/{len(items)} | "
            f"mean_hid={mean_h:6.2f} [95% CI {lo:5.1f}..{hi:5.1f}] | med_wTok={np.median([x['wtok']/1e6 for x in items]):4.2f}M"
        )

    # 6. SEQUENTIAL DEPTH vs PARALLEL WIDTH HEAD-TO-HEAD (DeepSeek, High Effort)
    print("\n=== 6. DEPTH (Sequential) vs WIDTH (Parallel) SCALING — DeepSeek (effort=high) ===")
    ds_hi = [e for e in unsat if e["lab"] == "DeepSeek-V4.1-Flash" and e["effort"] == "high"]
    # Baseline high per task
    base_hi = {}
    for t in ["vliw_kernel", "spectral_compress", "circuit_synth"]:
        hs = [e["hid"] for e in ds_hi if e["task"] == t and e["method"] == "reasoning_high"]
        if hs:
            base_hi[t] = float(np.mean(hs))
    print("  Reference Single High means:", {k: round(v, 2) for k, v in base_hi.items()})
    for m in [
        "reasoning_high", "reasoning_max",
        "continue_2", "continue_4",
        "restarts_2", "restarts_4",
        "swarm_notalk_2", "swarm_notalk_4",
        "swarm_rogue_board_2", "swarm_rogue_board_4",
        "swarm_artifacts_only_4", "swarm_phase_barrier_4",
        "subagents_4",
    ]:
        items = [e for e in enriched if e["lab"] == "DeepSeek-V4.1-Flash" and e["task"] in base_hi and e["method"] == m]
        if not items:
            continue
        deltas = [e["hid"] - base_hi[e["task"]] for e in items]
        mean_d, lo, hi = bootstrap_ci(deltas)
        wtoks = [e["wtok"] / 1e6 for e in items]
        walls = [e["wall_m"] for e in items]
        tasks_cov = sorted(set(e["task"] for e in items))
        print(
            f"  {m:24s} (n={len(items):2d}, {len(tasks_cov)}/3 tasks) | "
            f"Δ_hid={mean_d:+6.2f} [{lo:+5.1f}..{hi:+5.1f}] | med_wTok={np.median(wtoks):4.2f}M | med_wall={np.median(walls):5.1f}m"
        )

    # Save structured summary for downstream plotting / site updates
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "n_runs": len(enriched),
        "runs": enriched,
    }, indent=2))
    print(f"\nSaved mechanistic analysis dataset to {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
