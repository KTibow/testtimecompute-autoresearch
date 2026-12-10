"""CLI runner for single experiments and structured benchmark sweeps."""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from ttc_autoresearch.evals.registry import TASKS, get_task
from ttc_autoresearch.harness.methods import (
    run_cascade,
    run_continue_nudge,
    run_elo_tool,
    run_elo_upfront,
    run_free_indep,
    run_reasoning_effort,
    run_itemloop,
    run_restarts,
    run_swarm,
    run_swarm_evo,
    run_swarm_ledger,
    run_subagents,
    run_wf_given_loop_verify,
    run_wf_scout_loop,
    run_wf_scout_loop_dry,
    run_wf_scout_loop_verify,
)
from ttc_autoresearch.inferhub import InferHubClient, SpendLimitExceeded


def dispatch_method(
    client: InferHubClient,
    task_name: str,
    model: str,
    method_spec: str,
    run_dir: Path,
    run_id: str,
    effort: str = "high",
    worker_model: str | None = None,
    worker_effort: str | None = None,
) -> dict[str, Any]:
    task = get_task(task_name)
    # Parse method_spec like:
    #   reasoning:none | reasoning:low | reasoning:high | reasoning:max
    #   continue:1 | continue:2 | continue:4 | continue:8
    #   restarts:2 | restarts:4 | restarts:8
    #   itemloop:all | itemloop:4   (scripted per-item fresh sessions; task must define work_items())
    #   elo_upfront:light | elo_upfront:medium | elo_upfront:heavy
    #   elo_tool:light | elo_tool:medium | elo_tool:heavy
    #   subagents:2 | subagents:4 | subagents:8
    #   swarm_notalk:2 | swarm_notalk:4 | swarm_notalk:8
    #   swarm_protocol:2 | swarm_protocol:4 | swarm_protocol:8
    #   swarm_msgboard:2 | swarm_msgboard:4 | swarm_msgboard:8
    #   swarm_rogue_board:2 | swarm_rogue_board:4 | swarm_rogue_board:8
    #   swarm_rogue_board_rebase:2 | swarm_rogue_board_rebase:4 | swarm_rogue_board_rebase:8
    #   swarm_evo:4 | swarm_evo:4:80:3200 | swarm_evo_seq:4   (island evolution; see run_swarm_evo)
    #   swarm_ledger:4 | swarm_ledger:4:3200 | swarm_ledger_seq:4   (lenses + verified ledger + synthesis)
    #   swarm_ledger_adv:4[:BUDGET_K]                              (+ skeptic gate on every finding)
    #   swarm_ledger_adv_svc:4[:BUDGET_K]                          (+ skeptics may run experiments)
    #   wf_scout:loop | wf_scout:verify | wf_scout:dry | wf_scout:dry:5   (scout -> per-item loop -> integrate)
    #   wf_given:verify   (itemloop:all over the task's work_items() + per-item adversarial verifier)
    if ":" not in method_spec:
        raise ValueError(f"Expected method:param, got {method_spec!r}")
    kind, param = method_spec.split(":", 1)

    if kind == "reasoning":
        return run_reasoning_effort(client, task, model, run_dir, run_id, effort=param)
    if kind == "reasoning_v2":
        # identical to reasoning:EFFORT (no context cap), separate run ids for benchmark v2 (prereg addendum 19b)
        return run_reasoning_effort(client, task, model, run_dir, run_id, effort=param, name_suffix="_v2")
    if kind == "reasoning_ctx":
        # reasoning_ctx:EFFORT:CAP_K  one agent with the shared context policy (cap in thousands of tokens)
        eff, cap = param.split(":", 1)
        return run_reasoning_effort(client, task, model, run_dir, run_id, effort=eff,
                                    max_context_tokens=int(float(cap) * 1000))
    if kind == "reasoning_witness":
        eff, target = param.split(":", 1)
        return run_reasoning_effort(client, task, model, run_dir, run_id, effort=eff, witness_score=float(target))
    if kind == "continue":
        return run_continue_nudge(client, task, model, run_dir, run_id, effort=effort, n_continues=int(param))
    if kind == "restarts":
        return run_restarts(client, task, model, run_dir, run_id, effort=effort, n_sessions=int(param))
    if kind == "itemloop":
        return run_itemloop(client, task, model, run_dir, run_id, effort=effort, n_shards=0 if param == "all" else int(param))
    if kind == "wf_scout":
        mode, _, rounds = param.partition(":")
        if mode == "loop":
            return run_wf_scout_loop(client, task, model, run_dir, run_id, effort=effort)
        if mode == "verify":
            return run_wf_scout_loop_verify(client, task, model, run_dir, run_id, effort=effort)
        if mode == "dry":
            return run_wf_scout_loop_dry(
                client, task, model, run_dir, run_id, effort=effort, max_dry_rounds=int(rounds) if rounds else 3
            )
        raise ValueError(f"Unknown wf_scout mode: {param!r} (expected loop | verify | dry[:ROUNDS])")
    if kind == "wf_given":
        if param != "verify":
            raise ValueError(f"Unknown wf_given mode: {param!r} (expected verify)")
        return run_wf_given_loop_verify(client, task, model, run_dir, run_id, effort=effort)
    if kind == "restarts_handoff":
        return run_restarts(
            client, task, model, run_dir, run_id, effort=effort, n_sessions=int(param), structured_handoff=True
        )
    if kind == "elo_upfront":
        return run_elo_upfront(client, task, model, run_dir, run_id, effort=effort, preset=param)
    if kind == "elo_tool":
        return run_elo_tool(client, task, model, run_dir, run_id, effort=effort, default_preset=param)
    if kind in ("subagents", "subagents_fork", "subagents_race", "subagents_delegate"):
        return run_subagents(
            client,
            task,
            model,
            run_dir,
            run_id,
            effort=effort,
            max_workers=int(param),
            worker_model=worker_model,
            worker_effort=worker_effort,
            fork_context=(kind == "subagents_fork"),
            reactive_control=(kind == "subagents_race"),
            delegate_only=(kind == "subagents_delegate"),
        )
    if kind == "free_indep":
        return run_free_indep(client, task, model, run_dir, run_id, n_agents=int(param), effort=effort)
    if kind in ("cascade", "cascade_race"):
        w_str, n_str = param.lower().split("x", 1)
        nw, wd = int(w_str), int(n_str)
        rk = max(1, (wd + 1) // 2) if kind == "cascade_race" else None
        return run_cascade(client, task, model, run_dir, run_id, effort=effort, n_waves=nw, width=wd, race_k=rk)
    if kind in ("swarm_evo", "swarm_evo_seq"):
        # swarm_evo:N[:CAP_K[:BUDGET_K]]  island evolution, e.g. swarm_evo:4 or swarm_evo:4:80:3200 (80k-token
        # context cap per epoch, 3.2M weighted-token budget). swarm_evo_seq runs the islands one at a time.
        parts = param.split(":")
        evo_kw: dict[str, Any] = {"n_islands": int(parts[0]), "parallel": kind == "swarm_evo"}
        if len(parts) > 1 and parts[1]:
            evo_kw["ctx_cap_tokens"] = int(float(parts[1]) * 1000)
        if len(parts) > 2 and parts[2]:
            evo_kw["token_budget"] = float(parts[2]) * 1000
        return run_swarm_evo(client, task, model, run_dir, run_id, effort=effort, **evo_kw)
    if kind in ("swarm_ledger", "swarm_ledger_seq", "swarm_ledger_adv", "swarm_ledger_adv_svc", "swarm_ledger_fp"):
        # swarm_ledger:N[:BUDGET_K]  structured swarm (see run_swarm_ledger), e.g. swarm_ledger:4 (natural stopping)
        # or swarm_ledger:4:3200 (3.2M weighted-token budget incl. synthesizer). _seq runs the agents one at a time.
        # swarm_ledger_adv:N[:BUDGET_K] adds the skeptic gate (prereg addendum 13).
        parts = param.split(":")
        led_kw: dict[str, Any] = {"n_agents": int(parts[0]), "parallel": kind != "swarm_ledger_seq"}
        if kind in ("swarm_ledger_adv", "swarm_ledger_adv_svc"):
            led_kw["adversarial_gate"] = True
        if kind == "swarm_ledger_adv_svc":  # skeptics may spend the shared probe budget (prereg addendum 15)
            led_kw["skeptic_service"] = True
        if kind == "swarm_ledger_fp":  # final pick spends one reserved harness-side public eval per candidate (add. 18)
            led_kw["final_pick"] = "harness"
        if len(parts) > 1 and parts[1]:
            led_kw["token_budget"] = float(parts[1]) * 1000
        return run_swarm_ledger(client, task, model, run_dir, run_id, effort=effort, **led_kw)
    if kind.startswith("swarm_"):
        arch = kind[len("swarm_"):]
        if arch.endswith("_witness"):
            arch = arch[:-len("_witness")]
            n_str, target = param.split(":", 1)
            return run_swarm(
                client, task, model, run_dir, run_id,
                architecture=arch, n_agents=int(n_str), effort=effort, witness_score=float(target),
            )
        return run_swarm(client, task, model, run_dir, run_id, architecture=arch, n_agents=int(param), effort=effort)
    raise ValueError(f"Unknown method kind: {kind!r}")


def _mem_available_mb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 1 << 30


def wait_start_gate(poll_s: float = 30.0) -> None:
    """Shared-machine courtesy gate before each run STARTS (never mid-run), agreed with the other sessions on minibot:
    wait while the shared heavy-step lock (env TTC_HEAVY_LOCK, e.g. ~/.cache/minibot-heavy.lock) is held by someone,
    and while MemAvailable is below env TTC_START_MIN_AVAIL_MB (default 3000). The lock is only probed (taken and
    released at once), because experiment runs last hours and must not starve other sessions' short heavy steps.
    Setting both env vars to empty/0 disables the gate."""
    # Default ON for this machine's shared lock (so already-queued sweeps honour it at their next run start);
    # TTC_HEAVY_LOCK="" / TTC_START_MIN_AVAIL_MB=0 turn either check off.
    lock_path = os.environ.get("TTC_HEAVY_LOCK", str(Path.home() / ".cache" / "minibot-heavy.lock"))
    min_mb = int(os.environ.get("TTC_START_MIN_AVAIL_MB", "3000") or 0)
    if not lock_path and not min_mb:
        return
    said = False
    while True:
        busy = ""
        if min_mb and _mem_available_mb() < min_mb:
            busy = f"MemAvailable {_mem_available_mb()} MB < {min_mb} MB"
        elif lock_path:
            lp = Path(lock_path).expanduser()
            lp.parent.mkdir(parents=True, exist_ok=True)
            with lp.open("a") as fh:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except BlockingIOError:
                    busy = f"heavy lock {lp} held"
        if not busy:
            return
        if not said:
            print(f"[WAIT] start gate: {busy}", flush=True)
            said = True
        time.sleep(poll_s)


def run_job(
    client: InferHubClient,
    out_root: Path,
    task_name: str,
    model: str,
    method_spec: str,
    rep: int,
    effort: str,
    force: bool = False,
    worker_model: str | None = None,
    worker_effort: str | None = None,
) -> dict[str, Any]:
    model_slug = model.replace("/", "__")
    method_slug = method_spec.replace(":", "_")
    if not method_spec.startswith("reasoning:") and effort != "high":
        method_slug = f"{method_slug}_e{effort}"
    if worker_model:
        wm_slug = worker_model.replace("/", "_").replace(",", "+")[:36]
        method_slug = f"{method_slug}_wm_{wm_slug}"
    if worker_effort:
        method_slug = f"{method_slug}_we{worker_effort}"
    run_id = f"{task_name}__{model_slug}__{method_slug}__r{rep}"
    run_dir = out_root / run_id
    summary_file = run_dir / "summary.json"
    if summary_file.exists() and not force:
        s = json.loads(summary_file.read_text())
        if s.get("stop_reason") in ("natural", "natural_declined_continue", "context_cap"):
            print(f"[SKIP] {run_id} (pub={s['best_public_score']:.1f}, hid={s['best_hidden_score']:.1f})", flush=True)
            return s
    wait_start_gate()
    # Check spend/balance BEFORE creating run_dir or initializing a git jail
    client.governor.check_allowed(wait_on_hourly=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (run_dir / ".run.lock").open("w")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        print(f"[LOCKED] {run_id} (already running in another worker)", flush=True)
        return {}
    try:
        summary_file = run_dir / "summary.json"
        if summary_file.exists() and not force:
            s = json.loads(summary_file.read_text())
            if s.get("stop_reason") in ("natural", "natural_declined_continue", "context_cap"):
                print(f"[SKIP] {run_id} (pub={s['best_public_score']:.1f}, hid={s['best_hidden_score']:.1f})", flush=True)
                return s

        print(f"[START] {run_id}", flush=True)
        t0 = time.monotonic()
        s = dispatch_method(
            client,
            task_name,
            model,
            method_spec,
            run_dir,
            run_id,
            effort=effort,
            worker_model=worker_model,
            worker_effort=worker_effort,
        )
        dt = time.monotonic() - t0
        u = s["usage"]
        print(
            f"[DONE]  {run_id} | pub={s['best_public_score']:.1f} hid={s['best_hidden_score']:.1f} "
            f"| t={s['wall_time_s']:.1f}s (raw {dt:.1f}s) | wtok={u['weighted_tokens']/1e3:.1f}k "
            f"out={u['completion_tokens']/1e3:.1f}k | cost=${u['cost_actual_usd']:.5f} (list=${u['cost_list_usd']:.4f}) "
            f"| calls={s['llm_calls']} stop={s['stop_reason']}",
            flush=True,
        )
        return s
    finally:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mv/deepseek-v4-1-flash-1017")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS.keys()))
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--worker-model", default=None, help="Optional subagent worker model (or comma-separated pool)")
    ap.add_argument("--worker-effort", default=None, help="Optional subagent worker reasoning effort")
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--hourly-limit", type=float, default=0.75)
    ap.add_argument("--session-limit", type=float, default=1.50)
    ap.add_argument("--min-balance", type=float, default=1.50)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    client = InferHubClient(
        hourly_limit_usd=args.hourly_limit,
        session_limit_usd=args.session_limit,
        min_balance_reserve_usd=args.min_balance,
    )
    print(f"InferHub key={client.key_name!r} | status={json.dumps(client.governor.sync_from_server(force=True))}", flush=True)

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    jobs = []
    for rep in range(1, args.reps + 1):
        for t in args.tasks:
            for m in args.methods:
                jobs.append((t, m, rep))

    print(f"Scheduled {len(jobs)} job(s) with parallel={args.parallel}", flush=True)
    results = []
    if args.parallel <= 1:
        for t, m, rep in jobs:
            try:
                results.append(
                    run_job(
                        client,
                        out_root,
                        t,
                        args.model,
                        m,
                        rep,
                        args.effort,
                        args.force,
                        args.worker_model,
                        args.worker_effort,
                    )
                )
            except SpendLimitExceeded as e:
                print(f"[STOPPED BY SPEND GOVERNOR] {e}", flush=True)
                break
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futs = {
                pool.submit(
                    run_job,
                    client,
                    out_root,
                    t,
                    args.model,
                    m,
                    rep,
                    args.effort,
                    args.force,
                    args.worker_model,
                    args.worker_effort,
                ): (t, m, rep)
                for t, m, rep in jobs
            }
            for f in concurrent.futures.as_completed(futs):
                t, m, rep = futs[f]
                try:
                    results.append(f.result())
                except SpendLimitExceeded as e:
                    print(f"[STOPPED BY SPEND GOVERNOR] {e}", flush=True)
                except Exception as e:
                    import traceback
                    print(f"[ERROR] {t} {m} r{rep}: {type(e).__name__}: {e}", flush=True)
                    traceback.print_exc()

    print("Final governor status:", json.dumps(client.governor.sync_from_server(force=True), indent=2), flush=True)


if __name__ == "__main__":
    main()
