"""Multidimensional Test-Time Compute (TTC) Field Analysis.

Maps every natural-stopping run into explicit structural coordinates:
  - E: Per-turn reasoning depth   (none=0, low=1, medium=1.5, high=2, max=3)
  - D: Sequential chain depth     (1, 2, 4)
  - M: Cross-step memory retention (single, continue, handoff, restart)
  - W: Parallel width             (1, 2, 4, 8)
  - C: Inter-agent coupling       (single, isolated, artifacts, phase_barrier, board, subagents)

Computes per-slice means, SDs, 95% bootstrap CIs, sample sizes (n),
spend/time efficiency, cross-axis interaction terms (substitutability vs
complementarity), and serial-vs-parallel iso-compute exchange rates.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_JSON = ROOT / "docs" / "data" / "benchmark_summary.json"
OUT_JSON = ROOT / "docs" / "data" / "ttc_field.json"
UNSAT_TASKS = ["vliw_kernel", "spectral_compress", "circuit_synth"]


def lab_family(model: str) -> str:
    if "deepseek" in model:
        return "DeepSeek-V4.1-Flash"
    if "glm" in model:
        return "GLM-5.4"
    if "mistral" in model:
        return "Mistral-Large-4"
    return model


def parse_coords(r: dict[str, Any]) -> dict[str, Any] | None:
    m = r["method"]
    eff = r.get("effort", "high")
    # Strip trailing _e<eff> for parsing
    base = m
    for suf in ("_enone", "_elow", "_emedium", "_ehigh", "_emax"):
        if base.endswith(suf):
            eff = suf[2:]
            base = base[: -len(suf)]
            break

    # Skip special one-off ablations from the clean core tensor (tracked separately)
    if any(k in base for k in ("witness", "elo_", "rebase", "hetero", "_het_", "subagents_fork", "subagents_race", "cascade")):
        return None

    E = eff
    D, M, W, C = 1, "single", 1, "single"
    if base.startswith("reasoning_"):
        E = base[len("reasoning_") :]
    elif base.startswith("continue_"):
        D = int(base.split("_")[1])
        M = "continue"
    elif base.startswith("restarts_handoff_"):
        D = int(base.split("_")[2])
        M = "handoff"
    elif base.startswith("restarts_"):
        D = int(base.split("_")[1])
        M = "restart"
    elif base.startswith("swarm_notalk_"):
        W = int(base.split("_")[2])
        C = "isolated"
    elif base.startswith("swarm_rogue_board_"):
        W = int(base.split("_")[3])
        C = "board"
    elif base.startswith("swarm_artifacts_only_"):
        W = int(base.split("_")[3])
        C = "artifacts"
    elif base.startswith("swarm_phase_barrier_"):
        W = int(base.split("_")[3])
        C = "phase_barrier"
    elif base.startswith("subagents_"):
        W = int(base.split("_")[1])
        C = "subagents"
    else:
        return None

    return {"E": E, "D": D, "M": M, "W": W, "C": C}


_T95 = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179}


def _t95(df: float) -> float:
    k = max(1, int(round(df)))
    return _T95[k] if k in _T95 else (1.96 + 2.4 / max(1.0, df))


def moderated_ci(vals: list[float], prior_sd: float, d0: int = 3) -> dict[str, float]:
    """Empirical-Bayes moderated 95% Student-t CI (limma-style variance shrinkage for small n)."""
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "mod_se": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    mu = float(np.mean(vals))
    s2 = float(np.var(vals, ddof=1)) if n > 1 else 0.0
    sd = math.sqrt(s2)
    df_eff = d0 + max(0, n - 1)
    s2_mod = (d0 * (prior_sd ** 2) + max(0, n - 1) * s2) / df_eff
    se_mod = math.sqrt(s2_mod / n)
    hw = _t95(df_eff) * se_mod
    return {
        "n": n,
        "mean": round(mu, 2),
        "sd": round(sd, 2),
        "mod_se": round(se_mod, 2),
        "ci_lo": round(mu - hw, 2),
        "ci_hi": round(mu + hw, 2),
    }


_PRIOR_SD: dict[str, float] = {"vliw_kernel": 2.5, "spectral_compress": 2.2, "circuit_synth": 3.2}


def summarize_cell(runs: list[dict[str, Any]]) -> dict[str, Any]:
    hids = [float(r["best_hidden"]) for r in runs]
    wtoks = [float(r["weighted_tokens"]) / 1e6 for r in runs]
    lists = [float(r["cost_list_usd"]) for r in runs]
    walls = [float(r["active_wall_min"]) for r in runs]
    task_name = runs[0]["task"] if runs else "vliw_kernel"
    st = moderated_ci(hids, _PRIOR_SD.get(task_name, 2.5))
    st.update({
        "vals": [round(v, 2) for v in sorted(hids)],
        "med_wtok_m": round(float(np.median(wtoks)), 3) if wtoks else 0.0,
        "med_list_usd": round(float(np.median(lists)), 2) if lists else 0.0,
        "med_wall_min": round(float(np.median(walls)), 1) if walls else 0.0,
        "confidence": "high" if len(runs) >= 4 else ("medium" if len(runs) >= 2 else "prototype_n1"),
    })
    return st


def main() -> None:
    raw = json.loads(SUMMARY_JSON.read_text())
    nat = [
        r for r in raw["wave2_runs"]
        if r.get("stop_reason") in ("natural", "natural_declined_continue")
        and r["task"] in UNSAT_TASKS
    ]

    ds_rows = []
    for r in nat:
        if lab_family(r["model"]) != "DeepSeek-V4.1-Flash":
            continue
        c = parse_coords(r)
        if c is None:
            continue
        ds_rows.append({**r, **c})

    print(f"Loaded {len(ds_rows)} core-tensor natural DeepSeek runs across 3 open-ended tasks.\n")

    # Compute pooled within-cell residual SD per task for Empirical-Bayes moderated t-CIs
    for t in UNSAT_TASKS:
        by_m: dict[str, list[float]] = defaultdict(list)
        for r in ds_rows:
            if r["task"] == t and float(r["best_hidden"]) > 40:
                by_m[r["method"]].append(float(r["best_hidden"]))
        ss = sum(sum((v - float(np.mean(vs))) ** 2 for v in vs) for vs in by_m.values() if len(vs) >= 2)
        df = sum(len(vs) - 1 for vs in by_m.values() if len(vs) >= 2)
        if df >= 3:
            _PRIOR_SD[t] = round(math.sqrt(ss / df), 3)

    def cell(task: str, **cond: Any) -> list[dict[str, Any]]:
        return [r for r in ds_rows if r["task"] == task and all(r[k] == v for k, v in cond.items())]

    out: dict[str, Any] = {"n_core_deepseek": len(ds_rows), "prior_sd": dict(_PRIOR_SD), "slices": {}}

    # SLICE 1: Reasoning Depth E (D=1, W=1)
    print("=== SLICE 1: PER-TURN REASONING DEPTH E (D=1, W=1) ===")
    s1 = {}
    for E in ["none", "low", "high", "max"]:
        s1[E] = {}
        line = [f"  E={E:4s} |"]
        for t in UNSAT_TASKS:
            st = summarize_cell(cell(t, E=E, D=1, W=1))
            s1[E][t] = st
            line.append(f"{t[:4]}: {st['mean']:5.1f} (n={st['n']}, {st['med_wtok_m']:.2f}M)")
        print("  ".join(line))
    out["slices"]["effort_E"] = s1

    # SLICE 2: Sequential Depth D x Memory Retention M (E=high, W=1)
    print("\n=== SLICE 2: SEQUENTIAL DEPTH (D) x MEMORY RETENTION (M) at E=high, W=1 ===")
    s2 = {}
    for M in ["continue", "handoff", "restart"]:
        s2[M] = {}
        for D in [2, 4]:
            key = f"{M}_D{D}"
            s2[M][str(D)] = {}
            line = [f"  M={M:8s} D={D} |"]
            for t in UNSAT_TASKS:
                st = summarize_cell(cell(t, E="high", D=D, M=M, W=1))
                s2[M][str(D)][t] = st
                if st["n"]:
                    line.append(f"{t[:4]}: {st['mean']:5.1f} (n={st['n']}, {st['med_wtok_m']:.2f}M, {st['med_wall_min']:.0f}m)")
                else:
                    line.append(f"{t[:4]}:   -                  ")
            print("  ".join(line))
    out["slices"]["depth_memory_DM"] = s2

    # SLICE 3: Parallel Width W x Coupling Topology C (E=high, D=1)
    print("\n=== SLICE 3: PARALLEL WIDTH (W) x COUPLING TOPOLOGY (C) at E=high, D=1 ===")
    s3 = {}
    for C in ["isolated", "board", "subagents", "artifacts", "phase_barrier"]:
        s3[C] = {}
        for W in [2, 4, 8]:
            rows_any = sum(len(cell(t, E="high", D=1, W=W, C=C)) for t in UNSAT_TASKS)
            if rows_any == 0 and (C in ("artifacts", "phase_barrier") or (C == "subagents" and W == 8)):
                continue
            s3[C][str(W)] = {}
            line = [f"  C={C:13s} W={W} |"]
            for t in UNSAT_TASKS:
                st = summarize_cell(cell(t, E="high", D=1, W=W, C=C))
                s3[C][str(W)][t] = st
                if st["n"]:
                    line.append(f"{t[:4]}: {st['mean']:5.1f} (n={st['n']}, {st['med_wtok_m']:.2f}M, {st['med_wall_min']:.0f}m)")
                else:
                    line.append(f"{t[:4]}:   -                  ")
            print("  ".join(line))
    out["slices"]["width_coupling_WC"] = s3

    # SLICE 4: Cross-Axis Interaction E x Scaffolding
    print("\n=== SLICE 4: CROSS-AXIS INTERACTION (E x Scaffolding) ===")
    s4 = {}
    for scaf_lbl, cond in [
        ("single", {"D": 1, "W": 1}),
        ("continue_2", {"D": 2, "M": "continue", "W": 1}),
        ("restarts_2", {"D": 2, "M": "restart", "W": 1}),
        ("isolated_4", {"D": 1, "W": 4, "C": "isolated"}),
    ]:
        s4[scaf_lbl] = {}
        for E in ["low", "high", "max"]:
            s4[scaf_lbl][E] = {}
            line = [f"  {scaf_lbl:11s} E={E:4s} |"]
            for t in UNSAT_TASKS:
                st = summarize_cell(cell(t, E=E, **cond))
                s4[scaf_lbl][E][t] = st
                if st["n"]:
                    line.append(f"{t[:4]}: {st['mean']:5.1f} (n={st['n']}, {st['med_wtok_m']:.2f}M)")
                else:
                    line.append(f"{t[:4]}:   -           ")
            print("  ".join(line))
    out["slices"]["effort_scaffolding_ES"] = s4

    # SLICE 5: Serial Depth (D=k, W=1) vs Parallel Width (D=1, W=k) Exchange Rate
    print("\n=== SLICE 5: SERIAL DEPTH (Restart D=k) vs PARALLEL WIDTH (Board/Iso W=k) at E=high ===")
    for k in [2, 4]:
        print(f"  --- Factor k={k} ---")
        for t in UNSAT_TASKS:
            ser = summarize_cell(cell(t, E="high", D=k, M="restart", W=1))
            iso = summarize_cell(cell(t, E="high", D=1, W=k, C="isolated"))
            brd = summarize_cell(cell(t, E="high", D=1, W=k, C="board"))
            sub = summarize_cell(cell(t, E="high", D=1, W=k, C="subagents"))
            print(
                f"    {t:17s} | Serial-Restart: {ser['mean']:5.1f} ({ser['med_wtok_m']:.2f}M, {ser['med_wall_min']:3.0f}m, n={ser['n']}) "
                f"| Iso: {iso['mean']:5.1f} ({iso['med_wtok_m']:.2f}M, {iso['med_wall_min']:3.0f}m, n={iso['n']}) "
                f"| Board: {brd['mean']:5.1f} ({brd['med_wtok_m']:.2f}M, {brd['med_wall_min']:3.0f}m, n={brd['n']}) "
                f"| Sub: {sub['mean']:5.1f} ({sub['med_wtok_m']:.2f}M, {sub['med_wall_min']:3.0f}m, n={sub['n']})"
            )

    # Coverage Scorecard: how many of the 57 core DeepSeek cells have n>=4 vs n=2..3 vs n=1 vs n=0
    cov = defaultdict(int)
    core_specs = []
    for t in UNSAT_TASKS:
        for E in ["none", "low", "high", "max"]:
            core_specs.append(len(cell(t, E=E, D=1, W=1)))
        for M in ["continue", "handoff", "restart"]:
            for D in [2, 4]:
                core_specs.append(len(cell(t, E="high", D=D, M=M, W=1)))
        for C in ["isolated", "board", "subagents"]:
            for W in [2, 4]:
                core_specs.append(len(cell(t, E="high", D=1, W=W, C=C)))
        for E in ["low", "max"]:
            for cond in [{"D": 2, "M": "continue", "W": 1}, {"D": 2, "M": "restart", "W": 1}, {"D": 1, "W": 4, "C": "isolated"}]:
                core_specs.append(len(cell(t, E=E, **cond)))
    for n in core_specs:
        if n >= 4: cov["n>=4 (high_conf)"] += 1
        elif n >= 2: cov["n=2..3 (moderate)"] += 1
        elif n == 1: cov["n=1 (prototype)"] += 1
        else: cov["n=0 (missing)"] += 1
    print(f"\n=== CORE MULTIDIMENSIONAL TENSOR COVERAGE ({len(core_specs)} cells across 3 tasks) ===")
    for k, v in sorted(cov.items()):
        print(f"  {k:22s}: {v:2d} / {len(core_specs)}")
    out["coverage"] = dict(cov)

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved multidimensional TTC field summary to {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
