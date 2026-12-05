"""Deficit-first scheduler for the 66-cell DeepSeek multidimensional TTC tensor.

Counts existing natural-stopping DeepSeek runs across BOTH ds/deepseek-flash and
mv/deepseek-v4-1-flash-1017, then executes missing runs on cheap mv/deepseek-v4-1-flash-1017
strictly in ascending-n waves:
  1. All n=0 cells -> n=1
  2. All n=1 cells -> n=2
  3. All n=2 cells -> n=3
  4. All n=3 cells -> n=4 (and n=5 for reasoning:* baselines; W=8 stops at n=3)

Respects run_exp.py per-run file locks (.lock) so it safely coexists with any
already-running workers without duplicating work.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from run_exp import run_job
from ttc_autoresearch.inferhub import InferHubClient

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "results" / "runs"
TASKS = ["vliw_kernel", "spectral_compress", "circuit_synth"]
MODEL = "mv/deepseek-v4-1-flash-1017"
NAT_STOPS = {"natural", "natural_declined_continue"}

# All 26 method-effort coordinates x 3 tasks = 78 core tensor cells
# (method_spec, effort, target_n, priority_tier)
# Lower tier runs first within each ascending-n wave:
#   0 = effort baselines
#   1 = frontier methods (restarts, subagents, handoff, W=4 swarms)
#   2 = W=2/8, coupling ablations, Low/Max x restarts & swarms
#   3 = same-context continue (still replicated to n=4, behind frontier methods)
CELLS: list[tuple[str, str, int, int]] = [
    # Slice 1: Effort E (n=5 for low/high/max; n=2 floor check for none)
    ("reasoning:none", "none", 2, 2),
    ("reasoning:low", "low", 5, 0),
    ("reasoning:high", "high", 5, 0),
    ("reasoning:max", "max", 5, 0),
    # Slice 2: Depth x Memory (n=4)
    ("restarts:4", "high", 4, 1),
    ("restarts:2", "high", 4, 1),
    ("restarts_handoff:4", "high", 4, 1),
    ("restarts_handoff:2", "high", 4, 1),
    ("continue:2", "high", 4, 3),
    ("continue:4", "high", 4, 3),
    # Slice 3: Width x Coupling (n=4; W=8 n=3)
    ("subagents:4", "high", 4, 1),
    ("subagents:2", "high", 4, 1),
    ("swarm_notalk:4", "high", 4, 1),
    ("swarm_rogue_board:4", "high", 4, 1),
    ("swarm_notalk:2", "high", 4, 2),
    ("swarm_rogue_board:2", "high", 4, 2),
    ("swarm_notalk:8", "high", 3, 2),
    ("swarm_rogue_board:8", "high", 3, 2),
    ("swarm_artifacts_only:4", "high", 4, 2),
    ("swarm_phase_barrier:4", "high", 4, 2),
    # Slice 4: Low / Max x Scaffolding (n=4)
    ("restarts:2", "low", 4, 2),
    ("swarm_notalk:4", "low", 4, 2),
    ("restarts:2", "max", 4, 2),
    ("swarm_notalk:4", "max", 4, 2),
    ("continue:2", "low", 4, 3),
    ("continue:2", "max", 4, 3),
]


def method_slug(method_spec: str, effort: str) -> str:
    slug = method_spec.replace(":", "_")
    if not method_spec.startswith("reasoning:") and effort != "high":
        slug = f"{slug}_e{effort}"
    return slug


def _is_locked(run_dir: Path) -> bool:
    lf = run_dir / ".run.lock"
    if not lf.exists():
        return False
    try:
        with lf.open("r+") as f:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                return False
            except BlockingIOError:
                return True
    except OSError:
        return False


def scan_existing() -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], int], dict[tuple[str, str], set[int]]]:
    """Return (completed_nat_counts, inflight_counts, used_mv_reps) keyed by (task, method_slug)."""
    nat_counts: dict[tuple[str, str], int] = defaultdict(int)
    inflight_counts: dict[tuple[str, str], int] = defaultdict(int)
    mv_reps: dict[tuple[str, str], set[int]] = defaultdict(set)
    mv_slug = MODEL.replace("/", "__")

    for d in RUNS_DIR.iterdir():
        if not d.is_dir():
            continue
        parts = d.name.split("__")
        if len(parts) < 4 or not parts[-1].startswith("r") or not parts[-1][1:].isdigit():
            continue
        rep = int(parts[-1][1:])
        task = parts[0]
        if task not in TASKS:
            continue

        sf = d / "summary.json"
        if sf.exists():
            try:
                s = json.loads(sf.read_text())
            except Exception:
                s = {}
            model = s.get("model", "")
            if "deepseek" in model:
                prefix = f"{task}__{model.replace('/', '__')}__"
                if d.name.startswith(prefix):
                    mslug = d.name[len(prefix) : -(len(parts[-1]) + 2)]
                    stop = s.get("stop_reason", "")
                    hid = float(s.get("best_hidden_score", s.get("best_hidden", 0)) or 0)
                    if stop in NAT_STOPS and hid > 40:
                        nat_counts[(task, mslug)] += 1
                        if model == MODEL:
                            mv_reps[(task, mslug)].add(rep)
                        continue

        # Check live in-flight lock (mv/ or ds/ deepseek)
        if _is_locked(d) and "deepseek" in d.name:
            if f"__{mv_slug}__" in d.name:
                prefix = f"{task}__{mv_slug}__"
                mslug = d.name[len(prefix) : -(len(parts[-1]) + 2)]
                inflight_counts[(task, mslug)] += 1
                mv_reps[(task, mslug)].add(rep)

    return nat_counts, inflight_counts, mv_reps


def build_wave_queue(max_wave_n: int | None = None) -> list[tuple[int, int, str, str, str, int]]:
    """Build strictly ascending-n queue of (effective_n, tier, task, method_spec, effort, mv_rep)."""
    nat_counts, inflight_counts, mv_reps = scan_existing()
    jobs: list[tuple[int, int, str, str, str, int]] = []
    seen_specs: set[tuple[str, str]] = set()
    for method_spec, effort, target_n, tier in CELLS:
        if (method_spec, effort) in seen_specs:
            continue
        seen_specs.add((method_spec, effort))
        mslug = method_slug(method_spec, effort)
        for task in TASKS:
            cur_n = nat_counts[(task, mslug)] + inflight_counts[(task, mslug)]
            used = set(mv_reps[(task, mslug)])
            next_rep = 1
            for wave_n in range(cur_n, target_n):
                if max_wave_n is not None and wave_n > max_wave_n:
                    break
                while next_rep in used:
                    next_rep += 1
                used.add(next_rep)
                jobs.append((wave_n, tier, task, method_spec, effort, next_rep))
    jobs.sort(key=lambda j: (j[0], j[1], TASKS.index(j[2]), j[3], j[4], j[5]))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--max-wave-n", type=int, default=None, help="Stop after lifting cells from this n (e.g. 2 lifts n=0,1,2 -> n>=3)")
    ap.add_argument("--hourly-limit", type=float, default=6.0)
    ap.add_argument("--session-limit", type=float, default=8.0)
    ap.add_argument("--min-balance", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = build_wave_queue(args.max_wave_n)
    by_wave: dict[int, int] = defaultdict(int)
    for j in jobs:
        by_wave[j[0]] += 1
    print(f"Total deficit jobs queued: {len(jobs)} | breakdown by starting n: {dict(sorted(by_wave.items()))}")
    for j in jobs[:35]:
        print(f"  wave n={j[0]}->{j[0]+1} | {j[2]:17s} | {j[3]:22s} (eff={j[4]:4s}) | mv r{j[5]}")
    if len(jobs) > 35:
        print(f"  ... ({len(jobs) - 35} more)")
    if args.dry_run:
        return

    client = InferHubClient(
        hourly_limit_usd=args.hourly_limit,
        session_limit_usd=args.session_limit,
        min_balance_reserve_usd=args.min_balance,
    )
    print(f"InferHub key={client.key_name!r} | status={json.dumps(client.governor.sync_from_server(force=True))}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futs = [
            ex.submit(run_job, client, RUNS_DIR, task, MODEL, method_spec, rep, effort, False)
            for (_, _, task, method_spec, effort, rep) in jobs
        ]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception as e:
                print(f"[ERROR] {e}", flush=True)


if __name__ == "__main__":
    main()
