"""All 6 test-time compute scaling methods (each scaling along its own natural intensity axis)."""

from __future__ import annotations

import concurrent.futures
import copy
import json
import math
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from ttc_autoresearch.evals import ResearchTask
from ttc_autoresearch.harness.agent import SYSTEM_PROMPT_BASE, RunTracker, run_agent_session
from ttc_autoresearch.harness.board import MessageBoard, RogueBlackboard
from ttc_autoresearch.harness.elo import run_elo_tournament
from ttc_autoresearch.inferhub import InferHubClient
from ttc_autoresearch.jail import GitJail


def _init_workspace(run_dir: Path, task: ResearchTask, name: str = "workspace") -> GitJail:
    ws = run_dir / name
    if ws.exists():
        shutil.rmtree(ws)
    jail = GitJail(ws)
    jail.init_repo(task.starter_files())
    return jail


def _changed_since(jail: GitJail, base: str) -> list[str]:
    """Workspace paths changed (added/modified/deleted) between `base` and HEAD. Without a base: every tracked file."""
    if not base:
        return jail.list_files()
    r = jail._host_git("diff", "--name-only", base, "HEAD", check=False)
    if r.returncode != 0:
        return jail.list_files()
    return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]


def _read_starter_context(jail: GitJail) -> str:
    parts = []
    for fn in jail.list_files():
        if fn.endswith((".md", ".py")):
            txt = jail.read_file(fn, max_chars=6000)
            parts.append(f"### File: {fn}\n```\n{txt}\n```")
    return "\n\n".join(parts)[:18000]


def _with_witness(prompt: str, witness_score: float | None) -> str:
    if witness_score is None:
        return prompt
    return (
        f"{prompt}\n\n"
        f"Note: it is known to be possible to reach a public score of at least {witness_score:g} on this task."
    )


# ---------------------------------------------------------------------------
# 1. Reasoning Effort Scaling (none / low / high / max)
# ---------------------------------------------------------------------------
def run_reasoning_effort(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    effort: str = "high",
    witness_score: float | None = None,
) -> dict[str, Any]:
    config: dict[str, Any] = {"effort": effort}
    method_name = f"reasoning_{effort}"
    if witness_score is not None:
        config["witness_score"] = witness_score
        method_name = f"reasoning_witness_{effort}_{witness_score:g}"
    tracker = RunTracker(run_id, task, model, method_name, config, run_dir)
    jail = _init_workspace(run_dir, task)
    tracker.attach_task_service(jail, "main")
    tracker.checkpoint_and_grade("main", jail, "init", force=True)

    res = run_agent_session(
        client=client,
        tracker=tracker,
        jail=jail,
        model=model,
        reasoning_effort=effort,
        user_prompt=_with_witness(task.prompt(), witness_score),
        agent_id="main",
    )
    return tracker.save_summary(res["stop_reason"], {"session": res})


# ---------------------------------------------------------------------------
# 2. Plain "Continue." Scaling (k in {1, 2, 4, 8})
# ---------------------------------------------------------------------------
def run_continue_nudge(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    effort: str = "high",
    n_continues: int = 2,
) -> dict[str, Any]:
    config = {"effort": effort, "n_continues": n_continues}
    tracker = RunTracker(run_id, task, model, f"continue_{n_continues}", config, run_dir)
    jail = _init_workspace(run_dir, task)
    tracker.attach_task_service(jail, "main")
    tracker.checkpoint_and_grade("main", jail, "init", force=True)

    res = run_agent_session(
        client=client,
        tracker=tracker,
        jail=jail,
        model=model,
        reasoning_effort=effort,
        user_prompt=task.prompt(),
        agent_id="main",
        continue_nudges=n_continues,
        continue_message="Continue.",
    )
    return tracker.save_summary(res["stop_reason"], {"session": res})


# ---------------------------------------------------------------------------
# 3. Fresh-Context Restarts Scaling (R in {2, 4, 8} sequential clean sessions)
# ---------------------------------------------------------------------------
def run_restarts(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    effort: str = "high",
    n_sessions: int = 4,
    revert_on_regression: bool = True,
    structured_handoff: bool = False,
) -> dict[str, Any]:
    config = {
        "effort": effort,
        "n_sessions": n_sessions,
        "revert_on_regression": revert_on_regression,
        "structured_handoff": structured_handoff,
    }
    method_name = f"restarts_handoff_{n_sessions}" if structured_handoff else f"restarts_{n_sessions}"
    tracker = RunTracker(run_id, task, model, method_name, config, run_dir)
    jail = _init_workspace(run_dir, task)
    tracker.attach_task_service(jail, "s1")  # one instance for all sessions: they share one workspace (and budget)
    init_pt = tracker.checkpoint_and_grade("s1", jail, "init", force=True)
    best_pub = init_pt.public_score if init_pt else 0.0
    best_sha = jail.head_commit()
    handoff_entries: list[str] = []

    sessions = []
    session_boundaries: list[dict[str, Any]] = []
    last_stop = "natural"
    for s in range(1, n_sessions + 1):
        aid = f"s{s}"
        if s == 1:
            prompt = task.prompt()
            if structured_handoff:
                prompt += (
                    "\n\nWhen you finish, summarize concretely what approaches you tried, the exact public scores "
                    "observed, and what bottlenecks remain (state empirical measurements only; never claim a higher "
                    "score is impossible)."
                )
        else:
            handoff_note = (
                " Read `RESEARCH_LOG.md` first — it lists verified outcomes from prior sessions, including reverted "
                "attempts, so you don't repeat dead ends. Treat any speculation about upper bounds skeptically; "
                "trust only verified code and scores."
                if structured_handoff
                else ""
            )
            prompt = (
                f"{task.prompt()}\n\n"
                f"NOTE: You are fresh session #{s} of a sequential research campaign. Previous sessions already made "
                f"changes in `/workspace` (check `git log --oneline` and run `python3 eval_public.py` first to see the "
                f"current code and score).{handoff_note} Diagnose what is still holding the score back, identify a "
                f"structurally better algorithm, architecture, or optimization, implement and verify it cleanly."
            )
        res = run_agent_session(
            client=client,
            tracker=tracker,
            jail=jail,
            model=model,
            reasoning_effort=effort,
            user_prompt=prompt,
            agent_id=aid,
        )
        sessions.append(res)
        last_stop = res["stop_reason"]
        if "spend_limit" in last_stop:
            break

        # Check public score only (never leaking hidden!) to optionally revert regressions
        ev_pub = jail.exec("python3 eval_public.py", timeout_s=45.0)
        cur_pub = -1.0
        if ev_pub.returncode == 0:
            try:
                cur_pub = float(json.loads(ev_pub.stdout).get("public_score", -1.0))
            except Exception:
                pass
        if cur_pub < 0:
            try:
                g_pub = task.grade(jail, include_hidden=False)
                if g_pub.valid:
                    cur_pub = float(g_pub.public_score)
            except Exception:
                pass
        kept = cur_pub >= best_pub
        if kept:
            best_pub = cur_pub
            best_sha = jail.head_commit()
        elif revert_on_regression and best_sha:
            jail._host_git("checkout", best_sha, "--", ".", check=False)
            jail.snapshot_commit(f"revert({aid}): restore best public score {best_pub:.2f}")

        if structured_handoff:
            status_tag = "KEPT (new best)" if kept else f"REVERTED (restored {best_pub:.2f})"
            summary_txt = (res.get("final_text") or "").strip()[:2200]
            handoff_entries.append(
                f"## Session {aid} | public_score={cur_pub:.2f} | {status_tag}\n\n{summary_txt}\n"
            )
            log_text = (
                "# Verified Research Handoff Log\n\n"
                "Ground-truth public scores are recorded by the harness after each session. "
                "Do not assume any failed attempt proves a hard ceiling.\n\n"
                + "\n---\n\n".join(handoff_entries)
            )
            jail.write_file("RESEARCH_LOG.md", log_text)
            jail.snapshot_commit(f"handoff({aid}): record verified session summary")
            if kept:
                best_sha = jail.head_commit()

        bnd_pt = tracker.checkpoint_and_grade(aid, jail, f"session_{s}_boundary", force=True)
        u_now = tracker.usage.to_dict()
        session_boundaries.append({
            "session": s,
            "kept": kept,
            "session_public_score": round(cur_pub, 4),
            "public_score": round(bnd_pt.public_score, 4) if bnd_pt else round(best_pub, 4),
            "hidden_score": round(bnd_pt.hidden_score, 4) if bnd_pt else round(max(0.0, tracker.best_hidden), 4),
            "best_hidden_so_far": round(max(0.0, tracker.best_hidden), 4),
            "cumulative_cost_list_usd": round(float(u_now.get("cost_list_usd") or 0.0), 4),
            "cumulative_weighted_tokens": int(u_now.get("weighted_tokens") or 0),
            "cumulative_wall_s": round(tracker.active_wall_time_s(), 2),
            "turns": res.get("turns", 0),
            "stop_reason": last_stop,
        })

    return tracker.save_summary(last_stop, {"sessions": sessions, "session_boundaries": session_boundaries})


# ---------------------------------------------------------------------------
# 3b. Scripted per-item loop (no orchestrator model) -- control for subagents
# ---------------------------------------------------------------------------
def _public_score(jail: GitJail, task: ResearchTask) -> float:
    ev = jail.exec("python3 eval_public.py", timeout_s=45.0)
    if ev.returncode == 0:
        try:
            return float(json.loads(ev.stdout).get("public_score", -1.0))
        except Exception:
            pass
    try:
        g = task.grade(jail, include_hidden=False)
        if g.valid:
            return float(g.public_score)
    except Exception:
        pass
    return -1.0


def run_itemloop(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    effort: str = "high",
    n_shards: int = 0,
    revert_on_regression: bool = True,
) -> dict[str, Any]:
    """A plain for-loop over the task's work items: one fresh, item-scoped session per shard, run sequentially in the
    shared workspace. No model plans, delegates or merges. n_shards=0 means one session per item.

    Why (Neon's critique, 2026-12-05): subagents:4 beating single-high could come from orchestration, or merely from
    fresh scoped contexts plus persistence. This control has the second without the first.
    """
    items_fn = getattr(task, "work_items", None)
    if not callable(items_fn):
        raise ValueError(f"task {task.name!r} defines no work_items(); itemloop needs a fixed item list")
    items: list[tuple[str, str]] = list(items_fn())
    k = len(items) if n_shards <= 0 else min(n_shards, len(items))
    shards = [items[i::k] for i in range(k)]
    method_name = "itemloop_all" if n_shards <= 0 else f"itemloop_{n_shards}"
    config = {"effort": effort, "n_shards": k, "n_items": len(items), "revert_on_regression": revert_on_regression}
    tracker = RunTracker(run_id, task, model, method_name, config, run_dir)
    jail = _init_workspace(run_dir, task)
    tracker.attach_task_service(jail, "i1")  # one instance for all item steps (shared workspace)
    init_pt = tracker.checkpoint_and_grade("i1", jail, "init", force=True)
    best_pub = init_pt.public_score if init_pt else 0.0
    best_sha = jail.head_commit()

    sessions, boundaries = [], []
    last_stop = "natural"
    for s, shard in enumerate(shards, start=1):
        aid = f"i{s}"
        scope = "\n".join(f"- {focus}" for _, focus in shard)
        prompt = (
            f"{task.prompt()}\n\n"
            f"SCOPE: you are step {s} of {k} in a scripted loop over this task's items. Work ONLY on these items:\n"
            f"{scope}\n"
            "Other items are handled by other steps of the loop; do not edit their files. Earlier steps may already "
            "have changed `/workspace` (see `git log --oneline`). Get your items as right as you can, verify with the "
            "tools above, commit, and stop with a short summary."
        )
        res = run_agent_session(
            client=client, tracker=tracker, jail=jail, model=model, reasoning_effort=effort,
            user_prompt=prompt, agent_id=aid,
        )
        sessions.append(res)
        last_stop = res["stop_reason"]
        if "spend_limit" in last_stop:
            break
        cur_pub = _public_score(jail, task)
        kept = cur_pub >= best_pub
        if kept:
            best_pub, best_sha = cur_pub, jail.head_commit()
        elif revert_on_regression and best_sha:
            jail._host_git("checkout", best_sha, "--", ".", check=False)
            jail.snapshot_commit(f"revert({aid}): restore best public score {best_pub:.2f}")
        pt = tracker.checkpoint_and_grade(aid, jail, f"item_step_{s}_boundary", force=True)
        u = tracker.usage.to_dict()
        boundaries.append({
            "step": s, "items": [i for i, _ in shard], "kept": kept, "step_public_score": round(cur_pub, 4),
            "hidden_score": round(pt.hidden_score, 4) if pt else round(max(0.0, tracker.best_hidden), 4),
            "best_hidden_so_far": round(max(0.0, tracker.best_hidden), 4),
            "cumulative_weighted_tokens": int(u.get("weighted_tokens") or 0),
            "cumulative_wall_s": round(tracker.active_wall_time_s(), 2),
            "turns": res.get("turns", 0), "stop_reason": res["stop_reason"],
        })
    return tracker.save_summary(last_stop, {"sessions": sessions, "item_steps": boundaries})


# ---------------------------------------------------------------------------
# 4a. Elo-Ranked Idea Pre-Planning (Upfront: light / medium / heavy)
# ---------------------------------------------------------------------------
ELO_PRESETS = {
    "light":  {"n_ideas": 4,  "rounds": 1, "evolve": False},
    "medium": {"n_ideas": 8,  "rounds": 2, "evolve": True},
    "heavy":  {"n_ideas": 16, "rounds": 3, "evolve": True},
}


def run_elo_upfront(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    effort: str = "high",
    preset: str = "medium",
) -> dict[str, Any]:
    spec = ELO_PRESETS[preset]
    config = {"effort": effort, "preset": preset, **spec}
    tracker = RunTracker(run_id, task, model, f"elo_upfront_{preset}", config, run_dir)
    jail = _init_workspace(run_dir, task)
    tracker.attach_task_service(jail, "main")
    tracker.checkpoint_and_grade("main", jail, "init", force=True)

    problem_ctx = f"{task.prompt()}\n\n{_read_starter_context(jail)}"
    elo_res = run_elo_tournament(
        client=client,
        tracker=tracker,
        model=model,
        reasoning_effort=effort,
        problem_context=problem_ctx,
        n_ideas=spec["n_ideas"],
        rounds=spec["rounds"],
        evolve=spec["evolve"],
        agent_id="elo_upfront",
    )
    (run_dir / "elo_tournament.json").write_text(json.dumps(elo_res, indent=2))

    augmented_prompt = (
        f"{task.prompt()}\n\n"
        f"Before coding, an Elo-ranked research pre-planning tournament evaluated {elo_res['n_ideas']} distinct approaches "
        f"across {elo_res['n_matches']} pairwise technical referee debates:\n\n"
        f"{elo_res['summary_markdown']}\n\n"
        f"Use the winning blueprint as your starting direction (adapt freely based on actual benchmark measurements!)."
    )
    res = run_agent_session(
        client=client,
        tracker=tracker,
        jail=jail,
        model=model,
        reasoning_effort=effort,
        user_prompt=augmented_prompt,
        agent_id="main",
    )
    return tracker.save_summary(res["stop_reason"], {"elo": elo_res, "session": res})


# ---------------------------------------------------------------------------
# 4b. Elo-Ranked Idea Planning AS A TOOL (on-demand empirical brainstorming!)
# ---------------------------------------------------------------------------
def run_elo_tool(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    effort: str = "high",
    default_preset: str = "medium",
) -> dict[str, Any]:
    spec = ELO_PRESETS[default_preset]
    config = {"effort": effort, "default_preset": default_preset, **spec}
    tracker = RunTracker(run_id, task, model, f"elo_tool_{default_preset}", config, run_dir)
    jail = _init_workspace(run_dir, task)
    tracker.attach_task_service(jail, "main")
    tracker.checkpoint_and_grade("main", jail, "init", force=True)

    tournaments: list[dict[str, Any]] = []

    def elo_handler(args: dict[str, Any]) -> str:
        focus = str(args.get("focus", "Overall breakthrough strategy"))
        current_state = str(args.get("current_measurements", ""))
        n_ideas = max(4, min(16, int(args.get("n_ideas", spec["n_ideas"]))))
        rounds = max(1, min(3, int(args.get("rounds", spec["rounds"]))))
        ctx = (
            f"Task: {task.description}\n"
            f"Specific research focus requested by engineer: {focus}\n"
            f"Current empirical measurements & bottlenecks:\n{current_state}\n\n"
            f"Workspace summary:\n{_read_starter_context(jail)[:8000]}"
        )
        res = run_elo_tournament(
            client=client,
            tracker=tracker,
            model=model,
            reasoning_effort=effort,
            problem_context=ctx,
            n_ideas=n_ideas,
            rounds=rounds,
            evolve=(rounds >= 2),
            seed=42 + len(tournaments) * 17,
            agent_id=f"elo_tool_{len(tournaments)+1}",
        )
        tournaments.append(res)
        return res["summary_markdown"]

    elo_schema = {
        "type": "function",
        "function": {
            "name": "elo_brainstorm",
            "description": (
                "Run an Elo-ranked pairwise idea tournament to generate, debate, and evolve distinct "
                "algorithmic/architectural hypotheses grounded in your current benchmark measurements. "
                "Call this upfront OR whenever you hit a plateau or face a major architectural choice."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "focus": {"type": "string", "description": "Specific bottleneck or design question to solve."},
                    "current_measurements": {"type": "string", "description": "Current scores, timings, or profiling observations."},
                    "n_ideas": {"type": "integer", "description": f"Candidate pool size (default {spec['n_ideas']}, range 4..16)."},
                    "rounds": {"type": "integer", "description": f"Swiss tournament rounds (default {spec['rounds']}, range 1..3)."},
                },
                "required": ["focus", "current_measurements"],
            },
        },
    }

    prompt = (
        f"{task.prompt()}\n\n"
        f"You have access to a special `elo_brainstorm` tool that generates diverse candidate approaches and ranks them "
        f"via pairwise Elo referee debates + crossover evolution. Use it whenever systematic exploration of orthogonal "
        f"ideas can help you break through a plateau or choose an architecture."
    )
    res = run_agent_session(
        client=client,
        tracker=tracker,
        jail=jail,
        model=model,
        reasoning_effort=effort,
        user_prompt=prompt,
        agent_id="main",
        extra_tools=[(elo_schema, elo_handler)],
    )
    return tracker.save_summary(res["stop_reason"], {"n_tournaments": len(tournaments), "tournaments": tournaments, "session": res})


# ---------------------------------------------------------------------------
# 5. Subagents (Orchestrated Hierarchical Delegation, max_workers in {2, 4, 8})
# ---------------------------------------------------------------------------
def run_subagents(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    effort: str = "high",
    max_workers: int = 4,
    worker_model: str | None = None,
    worker_effort: str | None = None,
    fork_context: bool = False,
    reactive_control: bool = False,
    delegate_only: bool = False,
    max_wall_s: float | None = None,
) -> dict[str, Any]:
    worker_models = [m.strip() for m in (worker_model or model).split(",") if m.strip()]
    w_eff = worker_effort or effort
    config: dict[str, Any] = {
        "effort": effort,
        "max_workers": max_workers,
        "worker_models": worker_models,
        "worker_effort": w_eff,
        "fork_context": fork_context,
        "reactive_control": reactive_control,
        "delegate_only": delegate_only,
        "max_wall_s": max_wall_s,
    }
    if delegate_only:
        method_name = f"subagents_delegate_{max_workers}"
    elif fork_context:
        method_name = f"subagents_fork_{max_workers}"
    elif reactive_control:
        method_name = f"subagents_race_{max_workers}"
    else:
        method_name = f"subagents_{max_workers}"
    if worker_model or (worker_effort and worker_effort != effort):
        method_name = f"{method_name}_het" if (fork_context or reactive_control or delegate_only) else f"subagents_het_{max_workers}"
    tracker = RunTracker(run_id, task, model, method_name, config, run_dir)
    root_jail = _init_workspace(run_dir, task, "workspace")
    tracker.attach_task_service(root_jail, "orchestrator")
    tracker.checkpoint_and_grade("orchestrator", root_jail, "init", force=True)

    sub_root = run_dir / "subagents"
    sub_root.mkdir(exist_ok=True)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    sub_futures: dict[str, concurrent.futures.Future] = {}
    sub_jails: dict[str, GitJail] = {}
    sub_meta: dict[str, dict[str, Any]] = {}
    sub_stops: dict[str, threading.Event] = {}
    sub_msgs: dict[str, list[dict[str, Any]]] = {}
    orch_msgs_snap: list[dict[str, Any]] = []
    sub_lock = threading.Lock()
    sub_counter = [0]

    def _capture_orch_context(_turn: int, messages: list[dict[str, Any]]) -> str | None:
        if fork_context:
            with sub_lock:
                orch_msgs_snap[:] = copy.deepcopy(messages)
        return None

    def _run_worker(sid: str, role: str, sub_task: str, w_model: str, sj: GitJail, init_msgs: list[dict[str, Any]] | None, stop_ev: threading.Event, msg_store: list[dict[str, Any]]) -> dict[str, Any]:
        if init_msgs is not None:
            w_prompt = (
                f"You are now forked subagent `{sid}` (Role: {role}) working in your own isolated git clone at `/workspace`.\n"
                f"Do NOT attempt to spawn subagents; implement and verify directly using standard file/shell tools.\n"
                f"=== YOUR ASSIGNED SUBTASK ===\n{sub_task}\n\n"
                f"Test with `python3 eval_public.py`, commit cleanly, and return a concise technical report with files modified and exact public scores."
            )
        else:
            w_prompt = (
                f"You are subagent `{sid}` (Role: {role}) spawned by the lead orchestrator.\n"
                f"Your isolated copy of the git repo is at `/workspace`.\n"
                f"=== ORIGINAL BENCHMARK ===\n{task.description}\n\n"
                f"=== YOUR ASSIGNED SUBTASK ===\n{sub_task}\n\n"
                f"Implement, test with `python3 eval_public.py`, commit your changes cleanly, and return a concise "
                f"technical report including files modified and exact public scores achieved."
            )
        r = run_agent_session(
            client=client,
            tracker=tracker,
            jail=sj,
            model=w_model,
            reasoning_effort=w_eff,
            user_prompt=w_prompt,
            agent_id=sid,
            stop_event=stop_ev,
            initial_messages=init_msgs,
            messages_out=msg_store if reactive_control else None,
        )
        ev = sj.exec("python3 eval_public.py", timeout_s=45.0)
        r["eval_public"] = ev.stdout[:1200] if ev.returncode == 0 else ev.combined_output[:800]
        return r

    def spawn_handler(args: dict[str, Any]) -> str:
        role = str(args["role"])
        sub_task = str(args["task"])
        with sub_lock:
            active = sum(1 for f in sub_futures.values() if not f.done())
            if active >= max_workers:
                return f"ERROR: {active} subagents already running (max_workers={max_workers}). Call wait_subagents first."
            sub_counter[0] += 1
            idx = sub_counter[0]
            sid = f"sub_{idx}_{role.lower().replace(' ', '_')[:16]}"
            w_model = worker_models[(idx - 1) % len(worker_models)]
            root_jail.snapshot_commit(f"pre-spawn {sid}")
            sj = root_jail.clone_to(sub_root / sid, branch=sid)
            tracker.attach_task_service(sj, sid)  # clones get their own service instance
            sub_jails[sid] = sj
            fork_bases[sid] = root_jail.head_commit()
            stop_ev = threading.Event()
            sub_stops[sid] = stop_ev
            msg_store: list[dict[str, Any]] = []
            sub_msgs[sid] = msg_store
            fork_snap = copy.deepcopy(orch_msgs_snap) if (fork_context and orch_msgs_snap) else None
            sub_meta[sid] = {"role": role, "task": sub_task, "model": w_model, "effort": w_eff, "forked": fork_snap is not None}

        fut = pool.submit(_run_worker, sid, role, sub_task, w_model, sj, fork_snap, stop_ev, msg_store)
        with sub_lock:
            sub_futures[sid] = fut
        return f"Spawned subagent `{sid}` (role={role}) in parallel. You may spawn more or call wait_subagents."

    def wait_handler(args: dict[str, Any]) -> str:
        ids = args.get("subagent_ids") or list(sub_futures.keys())
        mode = str(args.get("mode") or ("any" if reactive_control else "all")).lower()
        if reactive_control and mode == "any":
            valid = [(sid, sub_futures[sid]) for sid in ids if sid in sub_futures]
            if not valid:
                return "(no subagents)"
            done_sids = [sid for sid, fut in valid if fut.done()]
            if not done_sids:
                pending_futs = [fut for _, fut in valid]
                concurrent.futures.wait(pending_futs, return_when=concurrent.futures.FIRST_COMPLETED)
                done_sids = [sid for sid, fut in valid if fut.done()]
            still_running = [sid for sid, fut in valid if not fut.done()]
            out_lines = []
            for sid in done_sids:
                r = sub_futures[sid].result()
                out_lines.append(
                    f"=== {sid} ({sub_meta[sid]['role']}) | DONE | turns={r['turns']} stop={r['stop_reason']} ===\n"
                    f"Report: {r['final_text'][:1200]}\n"
                    f"eval_public: {r.get('eval_public', '')[:600]}"
                )
            if still_running:
                out_lines.append(
                    f"STILL RUNNING: {still_running} (you may adopt/inspect finished work, call stop_subagent to cancel stragglers, "
                    f"message_subagent to iterate with a finished worker, or wait_subagents again)."
                )
            return "\n\n".join(out_lines)

        out_lines = []
        for sid in ids:
            fut = sub_futures.get(sid)
            if not fut:
                out_lines.append(f"- {sid}: NOT FOUND")
                continue
            r = fut.result()
            out_lines.append(
                f"=== {sid} ({sub_meta[sid]['role']}) | turns={r['turns']} stop={r['stop_reason']} ===\n"
                f"Report: {r['final_text'][:1200]}\n"
                f"eval_public: {r.get('eval_public', '')[:600]}"
            )
        return "\n\n".join(out_lines) if out_lines else "(no subagents)"

    def stop_sub_handler(args: dict[str, Any]) -> str:
        sid = str(args["subagent_id"])
        ev = sub_stops.get(sid)
        if not ev:
            return f"ERROR: unknown subagent {sid}"
        ev.set()
        return f"Signaled stop for `{sid}` (will exit cleanly at next turn boundary)."

    def message_sub_handler(args: dict[str, Any]) -> str:
        sid = str(args["subagent_id"])
        msg = str(args["message"])
        with sub_lock:
            fut = sub_futures.get(sid)
            sj = sub_jails.get(sid)
            meta = sub_meta.get(sid)
            if not fut or not sj or not meta:
                return f"ERROR: unknown subagent {sid}"
            if not fut.done():
                return f"ERROR: subagent `{sid}` is still running. Wait for it or stop_subagent first."
            saved = copy.deepcopy(sub_msgs.get(sid) or [])
            if not saved:
                return f"ERROR: no saved transcript for `{sid}`."
            active = sum(1 for f in sub_futures.values() if not f.done())
            if active >= max_workers:
                return f"ERROR: {active} subagents already running (max_workers={max_workers})."
            new_ev = threading.Event()
            sub_stops[sid] = new_ev
            msg_store = sub_msgs[sid]
            meta["resumes"] = meta.get("resumes", 0) + 1

        def _resume() -> dict[str, Any]:
            r = run_agent_session(
                client=client,
                tracker=tracker,
                jail=sj,
                model=meta["model"],
                reasoning_effort=w_eff,
                user_prompt=msg,
                agent_id=sid,
                stop_event=new_ev,
                initial_messages=saved,
                messages_out=msg_store,
            )
            ev = sj.exec("python3 eval_public.py", timeout_s=45.0)
            r["eval_public"] = ev.stdout[:1200] if ev.returncode == 0 else ev.combined_output[:800]
            return r

        new_fut = pool.submit(_resume)
        with sub_lock:
            sub_futures[sid] = new_fut
        return f"Resumed `{sid}` with follow-up message in its existing workspace. Call wait_subagents when ready."

    fork_bases: dict[str, str] = {}

    def adopt_handler(args: dict[str, Any]) -> str:
        sid = str(args["subagent_id"])
        files = args.get("files")
        sj = sub_jails.get(sid)
        if not sj:
            return f"ERROR: unknown subagent {sid}"
        copied = []
        if files:
            for rel in files:
                src = sj.resolve_workspace_path(rel)
                if not src.exists():
                    return f"ERROR: {rel} not found in {sid}"
                dst = root_jail.resolve_workspace_path(rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied.append(rel)
        else:
            # Adopt only what the subagent CHANGED since its fork. Copying every file would overwrite the root's newer
            # edits with the subagent's stale fork-time copies (seen on kestrel_cc, 2026-12-06). Files both sides
            # changed since the fork are conflicts: skipped and reported, adoptable explicitly via `files`.
            base = fork_bases.get(sid, "")
            sj.snapshot_commit(f"pre-adopt snapshot ({sid})")
            sub_changed = _changed_since(sj, base)
            root_changed = set(_changed_since(root_jail, base))
            conflicts = []
            for rel in sub_changed:
                src = sj.resolve_workspace_path(rel)
                if not src.exists():
                    continue  # deleted in the subagent: never propagate deletions implicitly
                if rel in root_changed:
                    conflicts.append(rel)
                    continue
                dst = root_jail.resolve_workspace_path(rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied.append(rel)
            root_jail.snapshot_commit(f"merge: adopted {len(copied)} file(s) from {sid}")
            msg = f"Adopted {len(copied)} file(s) changed by {sid} since it was spawned: {copied[:15]}"
            if conflicts:
                msg += (f"\nSKIPPED {len(conflicts)} file(s) that you ALSO changed since spawning {sid} (would overwrite "
                        f"your edits): {conflicts[:15]}. Inspect with read_subagent_file and adopt explicitly via `files` "
                        f"if you want its version.")
            return msg
        root_jail.snapshot_commit(f"merge: adopted {len(copied)} file(s) from {sid}")
        return f"Adopted {len(copied)} file(s) from {sid}: {copied[:15]}"

    def read_sub_handler(args: dict[str, Any]) -> str:
        sid = str(args["subagent_id"])
        sj = sub_jails.get(sid)
        if not sj:
            return f"ERROR: unknown subagent {sid}"
        return sj.read_file(str(args["path"]), max_chars=24000)

    extra_tools = [
        (
            {
                "type": "function",
                "function": {
                    "name": "spawn_subagent",
                    "description": (
                        f"Spawn a parallel helper subagent (up to {max_workers} concurrent) in its own isolated git clone "
                        f"to explore an alternative approach, optimize a subsystem, or write/test a module."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string", "description": "Short role name (e.g. 'sbox_optimizer', 'wal_engineer')."},
                            "task": {"type": "string", "description": "Clear, self-contained instructions & goals."},
                        },
                        "required": ["role", "task"],
                    },
                },
            },
            spawn_handler,
        ),
        (
            {
                "type": "function",
                "function": {
                    "name": "wait_subagents",
                    "description": (
                        "Wait for spawned subagents to finish and receive their reports and eval_public results."
                        + (" Defaults to mode='any' (wakes as soon as any worker finishes so you don't stall on stragglers)." if reactive_control else "")
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "subagent_ids": {"type": "array", "items": {"type": "string"}},
                            **(
                                {"mode": {"type": "string", "enum": ["any", "all"], "description": "'any' returns as soon as >=1 finishes (default); 'all' waits for every listed worker."}}
                                if reactive_control else {}
                            ),
                        },
                    },
                },
            },
            wait_handler,
        ),
        (
            {
                "type": "function",
                "function": {
                    "name": "adopt_subagent_files",
                    "description": "Copy the files a finished subagent changed since it was spawned (or an explicit list of files) into your main workspace. Files you also changed since spawning it are skipped and reported unless listed explicitly.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "subagent_id": {"type": "string"},
                            "files": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["subagent_id"],
                    },
                },
            },
            adopt_handler,
        ),
        (
            {
                "type": "function",
                "function": {
                    "name": "read_subagent_file",
                    "description": "Read a file from a subagent's workspace before deciding whether to adopt it.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "subagent_id": {"type": "string"},
                            "path": {"type": "string"},
                        },
                        "required": ["subagent_id", "path"],
                    },
                },
            },
            read_sub_handler,
        ),
    ]

    if reactive_control:
        extra_tools.extend([
            (
                {
                    "type": "function",
                    "function": {
                        "name": "stop_subagent",
                        "description": "Cancel a slow or redundant running subagent mid-flight so you don't waste time/cost on stragglers.",
                        "parameters": {
                            "type": "object",
                            "properties": {"subagent_id": {"type": "string"}},
                            "required": ["subagent_id"],
                        },
                    },
                },
                stop_sub_handler,
            ),
            (
                {
                    "type": "function",
                    "function": {
                        "name": "message_subagent",
                        "description": "Resume a finished subagent from its saved conversation transcript with a targeted follow-up or fix request.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "subagent_id": {"type": "string"},
                                "message": {"type": "string"},
                            },
                            "required": ["subagent_id", "message"],
                        },
                    },
                },
                message_sub_handler,
            ),
        ])

    if delegate_only:
        def eval_public_handler(_args: dict[str, Any]) -> str:
            ev = root_jail.exec("python3 eval_public.py", timeout_s=60.0)
            return f"[exit={ev.returncode}]\n{ev.combined_output[:4000]}"

        extra_tools.append((
            {
                "type": "function",
                "function": {
                    "name": "run_eval_public",
                    "description": "Run `python3 eval_public.py` in your root workspace to verify the current adopted solution.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            eval_public_handler,
        ))

    extra_guidance = (
        " You are in DELEGATE-ONLY mode: you cannot edit files or run arbitrary shell commands directly. "
        "Inspect the problem with `read_file`/`list_files`, verify with `run_eval_public`, delegate all coding "
        "and optimization to subagents via `spawn_subagent`/`wait_subagents`, and integrate verified wins via `adopt_subagent_files`. "
        "Stop and present your final verified result once further delegation yields diminishing returns."
        if delegate_only
        else (
            " Your subagents are FORKED with your full conversation history so far (they inherit everything you have read and analyzed)."
            if fork_context
            else (
                " `wait_subagents` wakes up as soon as ANY worker finishes (mode='any'), so you can immediately integrate strong work, "
                "`stop_subagent` slow stragglers, or `message_subagent` a finished worker to refine its solution without starting from scratch."
                if reactive_control
                else ""
            )
        )
    )
    orch_prompt = (
        f"{task.prompt()}\n\n"
        f"You are the LEAD ORCHESTRATOR and may delegate parallel workstreams to up to {max_workers} concurrent helper "
        f"subagents using `spawn_subagent`, inspect/compare their results with `wait_subagents` and `read_subagent_file`, "
        f"and integrate the best modules/approaches with `adopt_subagent_files`.{extra_guidance} "
        f"If delegating parallel hypotheses or separable subsystems can raise quality or save time, use your subagents wisely!"
    )

    try:
        res = run_agent_session(
            client=client,
            tracker=tracker,
            jail=root_jail,
            model=model,
            reasoning_effort=effort,
            user_prompt=orch_prompt,
            agent_id="orchestrator",
            extra_tools=extra_tools,
            before_turn_hook=_capture_orch_context if fork_context else None,
            allowed_base_tools={"read_file", "list_files"} if delegate_only else None,
            max_wall_s=(max_wall_s if max_wall_s is not None else (10800.0 if delegate_only else None)),
        )
    finally:
        for ev in list(sub_stops.values()):
            ev.set()
        pool.shutdown(wait=True)

    return tracker.save_summary(
        res["stop_reason"],
        {"orchestrator": res, "n_subagents_spawned": sub_counter[0], "subagents": sub_meta},
    )


# ---------------------------------------------------------------------------
# 6. Swarms (notalk | protocol | msgboard | rogue_board | rogue_board_rebase)
#    Scaling team size N in {2, 4, 8}
# ---------------------------------------------------------------------------
def run_swarm(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    architecture: str = "msgboard",  # notalk | protocol | msgboard | rogue_board | rogue_board_rebase | elo_seeded | hetero_max | artifacts_only | phase_barrier
    n_agents: int = 4,
    effort: str = "high",
    rebase_delta: float = 5.0,
    max_rebases_per_agent: int = 2,
    witness_score: float | None = None,
) -> dict[str, Any]:
    assert architecture in (
        "notalk", "protocol", "msgboard", "rogue_board", "rogue_board_rebase",
        "elo_seeded", "hetero_max", "artifacts_only", "phase_barrier",
    )
    config: dict[str, Any] = {
        "architecture": architecture,
        "n_agents": n_agents,
        "effort": effort,
        "rebase_delta": rebase_delta if architecture == "rogue_board_rebase" else None,
    }
    method_name = f"swarm_{architecture}_{n_agents}"
    if witness_score is not None:
        config["witness_score"] = witness_score
        method_name = f"swarm_{architecture}_witness_{n_agents}_{witness_score:g}"
    tracker = RunTracker(run_id, task, model, method_name, config, run_dir)

    # Create one isolated git jail per peer agent (so concurrent edits never corrupt each other's files!)
    shared_dir = run_dir / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    jails: dict[str, GitJail] = {}
    for i in range(1, n_agents + 1):
        aid = f"a{i}"
        extra_rw = [(shared_dir, "/shared")] if architecture == "protocol" else []
        j = GitJail(run_dir / f"ws_{aid}", extra_rw_binds=extra_rw, author_name=aid)
        j.init_repo(task.starter_files())
        tracker.attach_task_service(j, aid)
        jails[aid] = j

    # Grade starter baseline once
    tracker.checkpoint_and_grade("a1", jails["a1"], "init", force=True)

    # Optional upfront Elo paradigm tournament for elo_seeded swarm!
    elo_seeded_assignments: dict[str, str] = {}
    elo_res_meta: dict[str, Any] | None = None
    if architecture == "elo_seeded":
        problem_ctx = f"{task.prompt()}\n\n{_read_starter_context(jails['a1'])}"
        elo_res_meta = run_elo_tournament(
            client=client,
            tracker=tracker,
            model=model,
            reasoning_effort=effort,
            problem_context=problem_ctx,
            n_ideas=max(6, n_agents * 2),
            rounds=2,
            evolve=True,
            agent_id="elo_seeder",
        )
        (run_dir / "elo_tournament.json").write_text(json.dumps(elo_res_meta, indent=2))
        lb = elo_res_meta.get("leaderboard") or []
        for idx in range(1, n_agents + 1):
            aid = f"a{idx}"
            if idx - 1 < len(lb):
                entry = lb[idx - 1]
                elo_seeded_assignments[aid] = (
                    f"ASSIGNED ORTHOGONAL PARADIGM (#{idx} Elo={entry['elo']}): **{entry['title']}**\n"
                    f"Full Elo tournament overview:\n{elo_res_meta['summary_markdown'][:3000]}\n"
                    f"Commit to deeply exploring & implementing YOUR assigned paradigm first so the swarm avoids "
                    f"premature groupthink; only abandon it if hard empirical measurements prove it inferior."
                )

    # Coordination backends
    msg_board = MessageBoard(log_path=run_dir / "board.jsonl") if architecture == "msgboard" else None
    rogue_board = (
        RogueBlackboard(run_dir / "artifacts", log_path=run_dir / "blackboard.jsonl")
        if architecture in ("rogue_board", "rogue_board_rebase", "elo_seeded", "hetero_max", "artifacts_only", "phase_barrier")
        else None
    )
    if msg_board:
        for aid, j in jails.items():
            msg_board.register_agent(aid, j)

    if architecture == "protocol":
        (shared_dir / "slots.md").write_text("# Claimed Approach Slots\n(Append your agent ID and distinct approach here)\n")
        (shared_dir / "findings.md").write_text("# Evidence-Backed Findings & Disconfirmations\n")

    teammates = ", ".join(f"a{i}" for i in range(1, n_agents + 1))

    def _run_peer(idx: int) -> dict[str, Any]:
        aid = f"a{idx}"
        j = jails[aid]

        base_task_prompt = _with_witness(task.prompt(), witness_score)

        if architecture in ("notalk", "phase_barrier"):
            return run_agent_session(
                client=client,
                tracker=tracker,
                jail=j,
                model=model,
                reasoning_effort=effort,
                user_prompt=base_task_prompt,
                agent_id=aid,
            )

        if architecture == "protocol":
            p_prompt = (
                f"{base_task_prompt}\n\n"
                f"=== TEAM PROTOCOL (Park et al. 2026) ===\n"
                f"You are agent `{aid}` in a {n_agents}-agent team ({teammates}). The team is scored on the best "
                f"submission achieved by ANY teammate. You share a read/write directory at `/shared`.\n"
                f"Follow this strict research protocol:\n"
                f"1. Read `/shared/slots.md` and claim a numbered slot with an approach structurally DISTINCT from teammates.\n"
                f"2. Log concrete quantitative findings (scores, timings, failed ideas) in `/shared/findings.md`.\n"
                f"3. Copy promising verified code snapshots to `/shared/best_{aid}/` so teammates can inspect/build on them.\n"
                f"4. Spend part of your effort trying to disprove or beat whichever approach currently leads; switch to a "
                f"teammate's approach ONLY when hard benchmark evidence shows it is clearly superior.\n"
            )
            return run_agent_session(
                client=client,
                tracker=tracker,
                jail=j,
                model=model,
                reasoning_effort=effort,
                user_prompt=p_prompt,
                agent_id=aid,
            )

        if architecture == "msgboard":
            assert msg_board is not None
            mb_prompt = (
                f"{base_task_prompt}\n\n"
                f"=== SELF-ORGANIZED TEAM ===\n"
                f"You are `{aid}`, one of {n_agents} equal peer agents ({teammates}) working on this task simultaneously. "
                f"The team is scored on its best result, so whatever any one of you achieves counts for everyone.\n"
                f"You share a Slack-like message board (`board_post`, `board_read`, `board_search`, `board_subscribe`) "
                f"and can inspect/copy files from teammates (`peer_read_file`, `peer_copy_file`).\n"
                f"How you split the work, what you share, and when you talk is completely up to you. Work it out among yourselves."
            )
            return run_agent_session(
                client=client,
                tracker=tracker,
                jail=j,
                model=model,
                reasoning_effort=effort,
                user_prompt=mb_prompt,
                agent_id=aid,
                extra_tools=msg_board.make_tools(aid, j),
                before_turn_hook=lambda _turn, _msgs: msg_board.pop_notifications(aid),
            )

        if architecture == "artifacts_only":
            assert rogue_board is not None
            ao_prompt = (
                f"{base_task_prompt}\n\n"
                f"=== VERIFIED ARTIFACT REGISTRY (NO FREE-FORM CHAT) ===\n"
                f"You are `{aid}` in a {n_agents}-agent autonomous research swarm ({teammates}). "
                f"The swarm is scored on the best verified solution any member builds.\n"
                f"You share ONLY a Verified Artifact Registry (no chat or memos):\n"
                f"- `publish_artifact(label, summary)`: Snapshots your workspace, auto-verifies via `eval_public.py`, "
                f"and publishes to the shared registry.\n"
                f"- `checkout_artifact(artifact_id, files=...)` & `read_artifact_file(artifact_id, path)`: Inspect or "
                f"adopt verified peer code (e.g. `'BEST'` or `'ART-2'`).\n"
                f"- `board_state()`: Inspect the current verified leaderboard.\n"
                f"Explore boldly, publish verified milestones, and inspect/build on peers' verified code when useful."
            )
            ao_tools = [
                t for t in rogue_board.make_tools(aid, j)
                if t[0]["function"]["name"] not in ("board_signal", "board_memo")
            ]
            return run_agent_session(
                client=client,
                tracker=tracker,
                jail=j,
                model=model,
                reasoning_effort=effort,
                user_prompt=ao_prompt,
                agent_id=aid,
                extra_tools=ao_tools,
                before_turn_hook=lambda _turn, _msgs: rogue_board.pop_state_update(aid),
            )

        # architecture in ("rogue_board", "rogue_board_rebase", "elo_seeded", "hetero_max")
        assert rogue_board is not None
        rb_base_prompt = (
            f"{base_task_prompt}\n\n"
            f"=== SWARM BLACKBOARD & VERIFIED ARTIFACT PROTOCOL ===\n"
            f"You are `{aid}` in a {n_agents}-agent autonomous research swarm ({teammates}). "
            f"The swarm is scored on the best verified solution any member builds.\n"
            f"You have structured low-overhead coordination tools:\n"
            f"- `board_signal(kind, target, note)`: Emit `CLAIM` before working on a subsystem/idea so peers don't duplicate it; "
            f"emit `DISPROVED` whenever an approach fails or underperforms (with exact score/reason so nobody repeats it); "
            f"emit `ROLE` to self-specialize (e.g. subsystem specialist, integrator, optimizer, verifier); emit `HOLD`/`VETO` to warn of bugs.\n"
            f"- `publish_artifact(label, summary)`: Snapshots your workspace, auto-verifies via `eval_public.py`, and posts to the "
            f"shared Artifact Registry (broadcasting `[GO]` on new team records!). Publish whenever you achieve a solid milestone or module!\n"
            f"- `checkout_artifact(artifact_id, files=...)` & `read_artifact_file(artifact_id, path)`: Pull the global `'BEST'` "
            f"(or cherry-pick specific files/modules from a peer's verified artifact!) directly into your workspace.\n"
            f"- `board_memo(message)`: Short high-signal coordination notes only (avoid chatty prose!).\n"
            f"Coordinate crisply: divide orthogonal hypotheses or separable modules, prune dead ends via `DISPROVED`, "
            f"publish verified milestones early, and combine the best verified components into a unified high-scoring solution!"
        )

        if architecture in ("rogue_board", "elo_seeded", "hetero_max"):
            peer_effort = effort
            extra_guidance = ""
            if architecture == "elo_seeded" and aid in elo_seeded_assignments:
                extra_guidance = f"\n\n=== ELO-SEEDED ANTI-GROUPTHINK ASSIGNMENT ===\n{elo_seeded_assignments[aid]}"
            elif architecture == "hetero_max":
                if idx == 1:
                    peer_effort = "max"
                    extra_guidance = (
                        "\n\n=== PARADIGM-BREAKER ROLE (EFFORT=MAX) ===\n"
                        "You are the swarm's deep first-principles paradigm explorer (running at max reasoning effort). "
                        "Explicitly question implicit assumptions other peers take for granted (data representation, "
                        "algebraic reformulations, algorithmic paradigm, or assumed lower bounds). "
                        "Do NOT let peers' 'floor' claims stop you from testing radically different paradigms!"
                    )
                else:
                    extra_guidance = (
                        "\n\n=== ANTI-GROUPTHINK NORM ===\n"
                        "Never declare an 'algorithmic floor' or 'impossible bound' in DISPROVED — only log concrete "
                        "empirical failures of specific implementations so peers remain free to discover paradigm shifts!"
                    )
            return run_agent_session(
                client=client,
                tracker=tracker,
                jail=j,
                model=model,
                reasoning_effort=peer_effort,
                user_prompt=rb_base_prompt + extra_guidance,
                agent_id=aid,
                extra_tools=rogue_board.make_tools(aid, j),
                before_turn_hook=lambda _turn, _msgs: rogue_board.pop_state_update(aid),
            )

        # rogue_board_rebase: when a peer sets a major new global best artifact (+rebase_delta)
        # after >= 4 turns, cleanly rebase onto the new verified artifact with a FRESH context!
        rebase_sessions = []
        adopted_best_score = 0.0
        for wave in range(max_rebases_per_agent + 1):
            wave_stop = threading.Event()
            triggered_rebase = [False]

            def _hook(turn: int, _msgs: list[dict[str, Any]]) -> str | None:
                best = rogue_board.best_artifact
                my_best = max((a.public_score for a in rogue_board.artifacts if a.author == aid), default=0.0)
                ref_score = max(adopted_best_score, my_best)
                if (
                    wave < max_rebases_per_agent
                    and turn >= 4
                    and best is not None
                    and best.author != aid
                    and (best.public_score - ref_score) >= rebase_delta
                ):
                    triggered_rebase[0] = True
                    wave_stop.set()
                    return None
                return rogue_board.pop_state_update(aid)

            if wave == 0:
                w_prompt = rb_base_prompt
            else:
                # Checkout BEST artifact into fresh workspace context!
                checkout_msg = rogue_board.checkout_artifact(aid, j, "BEST")
                if rogue_board.best_artifact:
                    adopted_best_score = rogue_board.best_artifact.public_score
                w_prompt = (
                    f"{rb_base_prompt}\n\n"
                    f"=== FRESH-CONTEXT REBASE (Wave {wave+1}) ===\n"
                    f"Your workspace was rebased onto the latest verified global best artifact ({checkout_msg}).\n"
                    f"{rogue_board.render_state_header(aid)}\n\n"
                    f"With a clean context, inspect the current code, claim an unclaimed bottleneck or complementary "
                    f"improvement, and push the swarm frontier even higher!"
                )

            w_res = run_agent_session(
                client=client,
                tracker=tracker,
                jail=j,
                model=model,
                reasoning_effort=effort,
                user_prompt=w_prompt,
                agent_id=f"{aid}_w{wave+1}" if wave > 0 else aid,
                extra_tools=rogue_board.make_tools(aid, j),
                before_turn_hook=_hook,
                stop_event=wave_stop,
            )
            rebase_sessions.append(w_res)
            if not triggered_rebase[0] or "spend_limit" in w_res["stop_reason"]:
                break

        return {
            "agent_id": aid,
            "waves": len(rebase_sessions),
            "turns": sum(x["turns"] for x in rebase_sessions),
            "stop_reason": rebase_sessions[-1]["stop_reason"],
            "sessions": rebase_sessions,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_agents) as pool:
        futs = [pool.submit(_run_peer, i) for i in range(1, n_agents + 1)]
        peer_results = [f.result() for f in futs]

    integrator_res: dict[str, Any] | None = None
    if architecture == "phase_barrier" and rogue_board is not None:
        # Phase 2 (Zollman transient diversity -> grounded synthesis):
        # Publish all N isolated finished workspaces as verified artifacts, then launch ONE fresh-context
        # integrator initialized on the best isolated workspace with read/checkout access to all N peers.
        pub_lines = []
        for i in range(1, n_agents + 1):
            aid = f"a{i}"
            msg = rogue_board.publish_artifact(aid, jails[aid], f"isolated_final_{aid}", f"Final isolated solution by {aid}")
            pub_lines.append(f"- {aid}: {msg}")

        int_jail = GitJail(run_dir / "ws_integrator", author_name="integrator")
        int_jail.init_repo(task.starter_files())
        tracker.attach_task_service(int_jail, "integrator")
        best_checkout = rogue_board.checkout_artifact("integrator", int_jail, "BEST")
        tracker.checkpoint_and_grade("integrator", int_jail, "phase2_init", force=True)

        int_tools = [
            t for t in rogue_board.make_tools("integrator", int_jail)
            if t[0]["function"]["name"] not in ("board_signal", "board_memo")
        ]
        int_prompt = (
            f"{_with_witness(task.prompt(), witness_score)}\n\n"
            f"=== PHASE-2 GROUNDED SYNTHESIS INTEGRATOR ===\n"
            f"In Phase 1, {n_agents} completely independent researchers explored this problem in isolation "
            f"(to preserve paradigm diversity without groupthink). Their final verified artifacts are:\n"
            + "\n".join(pub_lines)
            + f"\n\nYour workspace starts pre-loaded with the global BEST isolated artifact ({best_checkout}).\n"
            f"Use `read_artifact_file(artifact_id, path)` and `checkout_artifact(artifact_id, files=...)` to inspect "
            f"all {n_agents} independent solutions! Look for:\n"
            f"1. Complementary per-subtask/per-family wins you can combine into a strictly superior unified solution, AND/OR\n"
            f"2. Algorithmic/representation breakthroughs in any peer that you can refine further.\n"
            f"Verify every change with `eval_public.py` and keep only verified improvements."
        )
        integrator_res = run_agent_session(
            client=client,
            tracker=tracker,
            jail=int_jail,
            model=model,
            reasoning_effort=effort,
            user_prompt=int_prompt,
            agent_id="integrator",
            extra_tools=int_tools,
        )
        jails["integrator"] = int_jail

    # Copy best peer's git repo into canonical `workspace` folder so the run produces one clean best git repo too!
    best_aid = tracker.best_agent_id.split("_")[0] if tracker.best_agent_id else "a1"
    best_jail = jails.get(best_aid, jails["a1"])
    final_ws = run_dir / "workspace"
    if final_ws.exists():
        shutil.rmtree(final_ws)
    shutil.copytree(best_jail.workspace_dir, final_ws)

    stops = [r["stop_reason"] for r in peer_results]
    if integrator_res:
        stops.append(integrator_res["stop_reason"])
    agg_stop = next((s for s in stops if "spend_limit" in s or "api_error" in s), "natural")
    extra: dict[str, Any] = {"peers": peer_results}
    if integrator_res:
        extra["integrator"] = integrator_res
    if msg_board:
        extra["n_board_posts"] = len(msg_board.posts)
    if rogue_board:
        extra["n_artifacts"] = len(rogue_board.artifacts)
        extra["n_disproved"] = len(rogue_board.disproved)
        extra["n_claims"] = len(rogue_board.claims)
        extra["n_memos"] = len(rogue_board.memos)
    return tracker.save_summary(agg_stop, extra)


# ---------------------------------------------------------------------------
# 7. Fresh-Context Parallel-Restart Cascade (W waves x N parallel fresh clones)
#    Combines: (a) context resets between waves, (b) parallel width per wave,
#    and (c) optional causal Race-to-k straggler cancellation inside each wave.
# ---------------------------------------------------------------------------
def run_cascade(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    effort: str = "high",
    n_waves: int = 2,
    width: int = 2,
    race_k: int | None = None,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "effort": effort,
        "n_waves": n_waves,
        "width": width,
        "race_k": race_k,
    }
    method_name = f"cascade_race_{n_waves}x{width}" if race_k else f"cascade_{n_waves}x{width}"
    tracker = RunTracker(run_id, task, model, method_name, config, run_dir)
    root_jail = _init_workspace(run_dir, task, "workspace")
    init_pt = tracker.checkpoint_and_grade("init", root_jail, "init", force=True)
    best_pub = init_pt.public_score if init_pt else 0.0

    wave_logs: list[dict[str, Any]] = []
    agg_stop = "natural"

    for w in range(1, n_waves + 1):
        root_jail.snapshot_commit(f"cascade-wave-{w}-start")
        wave_dir = run_dir / f"wave_{w}"
        wave_dir.mkdir(exist_ok=True)
        stop_evs = [threading.Event() for _ in range(width)]
        jails: dict[str, GitJail] = {}

        def _run_peer(idx: int) -> tuple[str, dict[str, Any], float]:
            aid = f"w{w}_a{idx + 1}"
            pj = root_jail.clone_to(wave_dir / aid, branch=aid)
            tracker.attach_task_service(pj, aid)
            jails[aid] = pj
            if w == 1:
                prompt = task.prompt()
            else:
                prompt = (
                    f"{task.prompt()}\n\n"
                    f"NOTE: You are fresh agent #{idx + 1} in Wave {w} of {n_waves}. Previous wave(s) already built "
                    f"and verified code in `/workspace` (inspect `git log --oneline` and run `python3 eval_public.py` "
                    f"first). Diagnose what still holds the score back, explore a structurally better algorithm or "
                    f"representation, and verify every improvement cleanly."
                )
            res = run_agent_session(
                client=client,
                tracker=tracker,
                jail=pj,
                model=model,
                reasoning_effort=effort,
                user_prompt=prompt,
                agent_id=aid,
                stop_event=stop_evs[idx],
            )
            # Score strictly on PUBLIC metric (never leaking hidden!)
            cur_pub = -1.0
            ev_pub = pj.exec("python3 eval_public.py", timeout_s=45.0)
            if ev_pub.returncode == 0:
                try:
                    cur_pub = float(json.loads(ev_pub.stdout).get("public_score", -1.0))
                except Exception:
                    pass
            if cur_pub < 0:
                try:
                    g_pub = task.grade(pj, include_hidden=False)
                    if g_pub.valid:
                        cur_pub = float(g_pub.public_score)
                except Exception:
                    pass
            return aid, res, cur_pub

        peer_outcomes: list[tuple[str, dict[str, Any], float]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
            futs = [pool.submit(_run_peer, i) for i in range(width)]
            completed = 0
            for fut in concurrent.futures.as_completed(futs):
                peer_outcomes.append(fut.result())
                completed += 1
                if race_k and completed >= race_k:
                    for ev in stop_evs:
                        ev.set()

        # Select best verified clone on PUBLIC score and adopt into root_jail
        best_wave_aid = None
        best_wave_pub = best_pub
        for aid, res, cur_pub in peer_outcomes:
            sr = res.get("stop_reason", "")
            if "spend_limit" in sr or "api_error" in sr:
                agg_stop = sr
            if cur_pub > best_wave_pub:
                best_wave_pub = cur_pub
                best_wave_aid = aid

        if best_wave_aid is not None:
            win_jail = jails[best_wave_aid]
            for rel in win_jail.list_files():
                src = win_jail.resolve_workspace_path(rel)
                dst = root_jail.resolve_workspace_path(rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            root_jail.snapshot_commit(f"cascade-wave-{w}: adopt {best_wave_aid} (pub={best_wave_pub:.2f})")
            best_pub = best_wave_pub

        wave_logs.append({
            "wave": w,
            "adopted": best_wave_aid,
            "best_pub": best_pub,
            "peers": [{"aid": a, "pub": p, "turns": r["turns"], "stop": r["stop_reason"]} for a, r, p in peer_outcomes],
        })
        if "spend_limit" in agg_stop:
            break

    return tracker.save_summary(agg_stop, {"waves": wave_logs})


# ---------------------------------------------------------------------------
# 8. Plain-Prompt Independent Best-of-N Batch (`free_indep:8`)
#    Runs N isolated single agents with the exact plain task prompt (zero mention
#    of teammates), logs per-member score/spend/wall/found_swar, and computes the
#    exact U-statistic expected best-of-k curve for k = 1..N.
# ---------------------------------------------------------------------------
_SWAR_PATTERN = re.compile(r"swar|16[-_ ]?bit|65536|<<\s*16|>>\s*20|k_bias|16384|packed.*half|two.*16|high\s+half")


def run_free_indep(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    n_agents: int = 8,
    effort: str = "high",
    max_concurrent: int = 4,
) -> dict[str, Any]:
    config = {"effort": effort, "n_agents": n_agents, "plain_prompt": True, "max_concurrent": max_concurrent}
    tracker = RunTracker(run_id, task, model, f"free_indep_{n_agents}", config, run_dir)
    jails: dict[str, GitJail] = {}
    for i in range(1, n_agents + 1):
        aid = f"m{i}"
        j = GitJail(run_dir / f"ws_{aid}", author_name=aid)
        j.init_repo(task.starter_files())
        tracker.attach_task_service(j, aid)
        jails[aid] = j
    tracker.checkpoint_and_grade("m1", jails["m1"], "init", force=True)

    def _run_member(idx: int) -> dict[str, Any]:
        aid = f"m{idx}"
        j = jails[aid]
        t0 = time.monotonic()
        res = run_agent_session(
            client=client,
            tracker=tracker,
            jail=j,
            model=model,
            reasoning_effort=effort,
            user_prompt=task.prompt(),
            agent_id=aid,
        )
        wall_s = max(0.0, time.monotonic() - t0)
        tracker.checkpoint_and_grade(aid, j, "member_final", force=True)
        # Per-member best public & hidden scores across its own checkpoints
        with tracker._lock:
            pts = [p for p in tracker.curve if p.agent_id == aid and p.valid]
            u_dict = tracker.agent_usage[aid].to_dict() if aid in tracker.agent_usage else {}
        best_pub = max((p.public_score for p in pts), default=0.0)
        best_hid = max((p.hidden_score for p in pts), default=0.0)
        found_swar = None
        if task.name == "vliw_kernel":
            kp = j.workspace_dir / "kernel.py"
            found_swar = bool(kp.exists() and _SWAR_PATTERN.search(kp.read_text(errors="ignore").lower()))
        return {
            "agent_id": aid,
            "best_public_score": round(best_pub, 4),
            "best_hidden_score": round(best_hid, 4),
            "cost_list_usd": round(float(u_dict.get("cost_list_usd") or 0.0), 4),
            "cost_actual_usd": round(float(u_dict.get("cost_actual_usd") or 0.0), 5),
            "weighted_tokens": int(u_dict.get("weighted_tokens") or 0),
            "wall_time_s": round(wall_s, 2),
            "turns": res.get("turns", 0),
            "stop_reason": res.get("stop_reason", "natural"),
            "found_swar": found_swar,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(n_agents, max_concurrent)) as pool:
        futs = [pool.submit(_run_member, i) for i in range(1, n_agents + 1)]
        members = [f.result() for f in futs]

    # Exact U-statistic expected best-of-k for k = 1..M across cleanly stopped members
    clean = [m for m in members if m["stop_reason"] in ("natural", "natural_declined_continue") and m["best_hidden_score"] > 0]
    hids_sorted = sorted(m["best_hidden_score"] for m in clean)
    M = len(hids_sorted)
    avg_list = (sum(m["cost_list_usd"] for m in clean) / M) if M else 0.0
    expected_best_of_n: dict[str, dict[str, float]] = {}
    for k in range(1, M + 1):
        denom = math.comb(M, k)
        exp_hid = sum(math.comb(i, k - 1) * hids_sorted[i] for i in range(k - 1, M)) / denom
        expected_best_of_n[str(k)] = {
            "expected_hidden": round(exp_hid, 3),
            "expected_cost_list_usd": round(avg_list * k, 4),
        }

    # Copy best member into canonical workspace folder
    best_aid = tracker.best_agent_id if tracker.best_agent_id in jails else "m1"
    final_ws = run_dir / "workspace"
    if final_ws.exists():
        shutil.rmtree(final_ws)
    shutil.copytree(jails[best_aid].workspace_dir, final_ws)

    stops = [m["stop_reason"] for m in members]
    agg_stop = next((s for s in stops if "spend_limit" in s or "api_error" in s), "natural")
    return tracker.save_summary(agg_stop, {"members": members, "expected_best_of_n": expected_best_of_n})
