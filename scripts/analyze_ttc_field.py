"""Multidimensional Test-Time Compute (TTC) Field Analysis.

Maps every natural-stopping run into explicit structural coordinates:
  - E: Per-turn reasoning depth   (none=0, low=1, medium=1.5, high=2, max=3)
  - D: Sequential chain depth     (1, 2, 4; "all" = one session per known item)
  - M: Cross-step memory retention (single, continue, handoff, restart, itemloop, workflow = scout -> loop [-> verify])
  - W: Parallel width             (1, 2, 4, 8)
  - C: Inter-agent coupling       (single, isolated, artifacts, phase_barrier, board, evo, subagents, ledger,
                                   ledger_adv = ledger with a skeptic gate)

Input: docs/data/site_runs.json (scripts/export_site_data.py), whose best_hidden is the hidden score of the artifact
the method itself SUBMITTED (final_hidden_score, after its own selection; prereg addendum 17), not the max hidden score
over all checkpoints and not the old max-public-checkpoint ("credited") score.

Computes per-slice means, SDs, 95% bootstrap CIs, sample sizes (n),
spend/time efficiency, cross-axis interaction terms (substitutability vs
complementarity), and serial-vs-parallel iso-compute exchange rates.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_JSON = ROOT / "docs" / "data" / "site_runs.json"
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
    elif base.startswith("itemloop_"):
        tail = base.split("_")[1]
        D = tail if tail == "all" else int(tail)
        M = "itemloop"
    elif base.startswith("restarts_handoff_"):
        D = int(base.split("_")[2])
        M = "handoff"
    elif base.startswith("restarts_"):
        D = int(base.split("_")[1])
        if D not in (2, 4):
            return None
        M = "restart"
    elif base.startswith("swarm_notalk_"):
        W = int(base.split("_")[2])
        C = "isolated"
    elif base.startswith("swarm_rogue_board_"):
        W = int(base.split("_")[3])
        C = "board"
    elif base.startswith("wf_scout_loop"):
        D = "scout_verify" if base == "wf_scout_loop_verify" else "scout_loop"
        M = "workflow"
    elif base.startswith("swarm_ledger_adv_"):
        W = int(r.get("n_agents") or base.split("_")[3])
        C = "ledger_adv"
    elif base.startswith("swarm_ledger_"):
        W = int(r.get("n_agents") or base.split("_")[2])
        C = "ledger"
    elif base.startswith("swarm_evo"):
        W = int(r.get("n_agents") or 4)
        C = "evo"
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


def pooled_residual_ci(
    vals: list[float],
    resids: np.ndarray,
    n_draws: int = 4000,
    seed: int = 42,
) -> dict[str, float]:
    """Pivotal pooled-residual bootstrap for the cell mean (calibrated 90% / 95% CIs at n=2..4).

    Resamples sampling error of an n-run mean directly from the task's empirical within-cell
    residuals (already sqrt(n/(n-1))-inflated). Centered on the cell's own mean so it borrows
    noise shape from the task without shifting location or collapsing when 2 runs land close.
    """
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "p05": 0.0, "p50": 0.0, "p95": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    val_arr = np.asarray(vals, dtype=float)
    xbar = float(np.mean(val_arr))
    sd = float(np.std(val_arr, ddof=1)) if n > 1 else 0.0
    M = len(resids)
    if M == 0:
        return {"n": n, "mean": round(xbar, 2), "sd": round(sd, 2), "p05": round(xbar, 2), "p50": round(xbar, 2), "p95": round(xbar, 2), "ci_lo": round(xbar, 2), "ci_hi": round(xbar, 2)}
    rng = np.random.default_rng(seed + abs(int(round(xbar * 100))) + n * 17)
    m = rng.choice(resids, size=(n_draws, n)).mean(axis=1)
    p05, p50, p95 = xbar - np.percentile(m, [95.0, 50.0, 5.0])
    lo95, hi95 = xbar - np.percentile(m, [97.5, 2.5])
    return {
        "n": n,
        "mean": round(xbar, 2),
        "sd": round(sd, 2),
        "p05": round(float(p05), 2),
        "p50": round(float(p50), 2),
        "p95": round(float(p95), 2),
        "ci_lo": round(float(lo95), 2),
        "ci_hi": round(float(hi95), 2),
    }


_PRIOR_SD: dict[str, float] = {"vliw_kernel": 2.5, "spectral_compress": 2.2, "circuit_synth": 3.2}
_TASK_RESIDS: dict[str, np.ndarray] = {}


def summarize_cell(runs: list[dict[str, Any]]) -> dict[str, Any]:
    hids = [float(r["best_hidden"]) for r in runs]
    wtoks = [float(r["weighted_tokens"]) / 1e6 for r in runs]
    lists = [float(r["cost_list_usd"]) for r in runs]
    walls = [float(r["active_wall_min"]) for r in runs]
    task_name = runs[0]["task"] if runs else "vliw_kernel"
    st = pooled_residual_ci(hids, _TASK_RESIDS.get(task_name, np.asarray([], dtype=float)))
    st.update({
        "vals": [round(v, 2) for v in sorted(hids)],
        "med_wtok_m": round(float(np.median(wtoks)), 3) if wtoks else 0.0,
        "med_list_usd": round(float(np.median(lists)), 2) if lists else 0.0,
        "med_wall_min": round(float(np.median(walls)), 1) if walls else 0.0,
        "confidence": "high" if len(runs) >= 4 else ("medium" if len(runs) >= 2 else "prototype_n1"),
    })
    return st


def main() -> None:
    global UNSAT_TASKS
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(UNSAT_TASKS))
    ap.add_argument("--out", default=str(OUT_JSON))
    ap.add_argument("--min-hidden", type=float, default=None,
                    help="inclusion floor on best_hidden, strict (default 40 for the original suite, none otherwise)")
    args = ap.parse_args()
    UNSAT_TASKS = list(args.tasks)
    out_json = Path(args.out)
    if not out_json.is_absolute():
        out_json = ROOT / out_json
    min_hidden = args.min_hidden if args.min_hidden is not None else (
        40.0 if set(UNSAT_TASKS) <= {"vliw_kernel", "spectral_compress", "circuit_synth"} else -1.0)
    for t in UNSAT_TASKS:
        _PRIOR_SD.setdefault(t, 5.0)
    raw = json.loads(SUMMARY_JSON.read_text())
    nat = [
        r for r in raw["runs"]
        if r.get("stop_reason") in ("natural", "natural_declined_continue")
        and r["task"] in UNSAT_TASKS
        and float(r.get("best_hidden", 0)) > min_hidden
    ]

    ds_rows = []
    for r in nat:
        if lab_family(r["model"]) != "DeepSeek-V4.1-Flash":
            continue
        c = parse_coords(r)
        if c is None:
            continue
        ds_rows.append({**r, **c})

    print(f"Loaded {len(ds_rows)} core-tensor natural DeepSeek runs across {len(UNSAT_TASKS)} tasks ({', '.join(UNSAT_TASKS)}).\n")

    # Compute empirical within-cell residual distribution R0 + pooled SD per task (excluding no-thinking collapse regime)
    for t in UNSAT_TASKS:
        by_m: dict[str, list[float]] = defaultdict(list)
        for r in ds_rows:
            if r["task"] == t and r["method"] != "reasoning_none":
                by_m[r["method"]].append(float(r["best_hidden"]))
        resids: list[float] = []
        ss, df = 0.0, 0
        for vs in by_m.values():
            if len(vs) >= 2:
                mu = float(np.mean(vs))
                scale = math.sqrt(len(vs) / (len(vs) - 1))
                resids.extend((v - mu) * scale for v in vs)
                ss += sum((v - mu) ** 2 for v in vs)
                df += len(vs) - 1
        _TASK_RESIDS[t] = np.asarray(resids, dtype=float)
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
    for M in ["continue", "handoff", "restart", "itemloop", "workflow"]:
        s2[M] = {}
        Ds = {"itemloop": [4, "all"], "workflow": ["scout_loop", "scout_verify"]}.get(M, [2, 4])
        for D in Ds:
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
    for C in ["isolated", "board", "evo", "subagents", "artifacts", "phase_barrier", "ledger", "ledger_adv"]:
        s3[C] = {}
        for W in [2, 4, 8]:
            rows_any = sum(len(cell(t, E="high", D=1, W=W, C=C)) for t in UNSAT_TASKS)
            if rows_any == 0 and (C in ("artifacts", "phase_barrier", "evo", "ledger", "ledger_adv")
                                  or (C == "subagents" and W == 8)):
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
    print(f"\n=== CORE MULTIDIMENSIONAL TENSOR COVERAGE ({len(core_specs)} cells across {len(UNSAT_TASKS)} tasks) ===")
    for k, v in sorted(cov.items()):
        print(f"  {k:22s}: {v:2d} / {len(core_specs)}")
    out["coverage"] = dict(cov)

    if len(UNSAT_TASKS) != 3 or set(UNSAT_TASKS) != {"vliw_kernel", "spectral_compress", "circuit_synth"}:
        out["tasks"] = list(UNSAT_TASKS)
    out_json.write_text(json.dumps(out, indent=2))
    print(f"\nSaved multidimensional TTC field summary to {out_json.relative_to(ROOT) if out_json.is_relative_to(ROOT) else out_json}")


if __name__ == "__main__":
    main()
