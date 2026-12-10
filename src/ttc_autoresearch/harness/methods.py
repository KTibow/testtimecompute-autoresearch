"""All 6 test-time compute scaling methods (each scaling along its own natural intensity axis)."""

from __future__ import annotations

import concurrent.futures
import copy
import hashlib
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
from ttc_autoresearch.harness.board import FindingsLedger, MessageBoard, RogueBlackboard
from ttc_autoresearch.harness.elo import run_elo_tournament
from ttc_autoresearch.inferhub import InferHubClient
from ttc_autoresearch.jail import GitJail, truncate_output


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
    max_context_tokens: int | None = None,
    name_suffix: str = "",
) -> dict[str, Any]:
    config: dict[str, Any] = {"effort": effort}
    method_name = f"reasoning_{effort}{name_suffix}"
    if name_suffix:
        config["benchmark_version"] = name_suffix.lstrip("_")
    if max_context_tokens:
        # Same context policy for every model (benchmark v2, prereg addendum 19b): wrap-up note at 80%, clean stop at
        # the cap, so models with smaller windows are not silently lost before writing their deliverable.
        config["max_context_tokens"] = max_context_tokens
        method_name += f"_ctx{max_context_tokens // 1000}k"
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
        max_context_tokens=max_context_tokens,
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


def _harness_public(jail: GitJail, task: ResearchTask) -> float:
    """Public score computed by the harness (task.grade without hidden), NOT drawing on any in-jail evaluation budget.
    Used only by methods that explicitly spend a reserved evaluation per candidate on their final pick."""
    try:
        g = task.grade(jail, include_hidden=False)
        if g.valid:
            return float(g.public_score)
    except Exception:
        pass
    return -1.0


def _itemloop_prompt(task: ResearchTask, s: int, k: int, focuses: list[str]) -> str:
    scope = "\n".join(f"- {focus}" for focus in focuses)
    return (
        f"{task.prompt()}\n\n"
        f"SCOPE: you are step {s} of {k} in a scripted loop over this task's items. Work ONLY on these items:\n"
        f"{scope}\n"
        "Other items are handled by other steps of the loop; do not edit their files. Earlier steps may already "
        "have changed `/workspace` (see `git log --oneline`). Get your items as right as you can, verify with the "
        "tools above, commit, and stop with a short summary."
    )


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
        prompt = _itemloop_prompt(task, s, k, [focus for _, focus in shard])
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
# 3c. Dynamic workflows: scout -> per-item loop [-> adversarial verifier] [-> completeness critic until dry] -> integrate
# ---------------------------------------------------------------------------
# Mirrors the Workflow-tool design patterns: a model discovers the work list (scout), deterministic code pipelines over
# it, and optional quality loops (adversarial verify, loop-until-dry, final integration). Every session is a fresh
# context in ONE shared workspace, run sequentially; after each session the harness keeps or reverts the workspace by
# PUBLIC score only (same rule as run_itemloop). Hidden scores are only recorded, never used for control flow.
WORKLIST_FILE = "WORKLIST.json"
WORKLIST_MORE_FILE = "WORKLIST_MORE.json"
WORKLIST_MAX_BYTES = 200_000
WHOLE_TASK_ITEM = ("whole_task", "the whole task")


def _norm_desc(desc: str) -> str:
    return " ".join(desc.split()).lower()


def _read_ws_text(jail: GitJail, rel: str, max_bytes: int = WORKLIST_MAX_BYTES) -> str | None:
    """Read a model-written workspace file from the host, bounded. None if absent / not a regular file / a symlink /
    escapes the workspace; returns max_bytes+1 bytes for oversize files so the parser rejects them."""
    raw = jail.workspace_dir / rel
    try:
        if raw.is_symlink() or not raw.is_file():
            return None
        p = jail.resolve_workspace_path(rel)
        with p.open("rb") as f:
            return f.read(max_bytes + 1).decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None


def _parse_worklist(
    raw: str | None,
    *,
    max_items: int = 40,
    max_desc_chars: int = 600,
    existing: list[tuple[str, str]] | None = None,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Validate a model-written work list (never raises). Accepts a JSON array of {"id", "description"} objects (or
    bare description strings), or an object wrapping one under "items"/"worklist"/"work_items". Ids are sanitised to
    [A-Za-z0-9_.-] (<=48 chars; missing ids get "itemN"), descriptions whitespace-collapsed and cut to max_desc_chars.
    Entries repeating an id or (normalised) description already in `existing` or earlier in the list are dropped; at
    most max_items are kept. Returns (new items, parse info); the caller decides what an empty result means."""
    existing = list(existing or [])
    info: dict[str, Any] = {"valid": False, "error": None, "n_raw": 0, "n_kept": 0, "n_dup": 0, "n_bad": 0,
                            "truncated": False}
    if raw is None:
        info["error"] = "missing"
        return [], info
    if len(raw.encode("utf-8", errors="replace")) > WORKLIST_MAX_BYTES:
        info["error"] = "too_large"
        return [], info
    try:
        data: Any = json.loads(raw)
    except Exception as e:
        info["error"] = f"bad_json: {type(e).__name__}"
        return [], info
    if isinstance(data, dict):
        for key in ("items", "worklist", "work_items"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        info["error"] = "not_a_list"
        return [], info
    info["valid"] = True
    info["n_raw"] = len(data)
    seen_ids = {i.lower() for i, _ in existing}
    seen_desc = {_norm_desc(d) for _, d in existing}
    out: list[tuple[str, str]] = []
    for entry in data:
        if isinstance(entry, str):
            iid_raw, desc = None, entry
        elif isinstance(entry, dict):
            iid_raw = entry.get("id")
            desc = entry.get("description")
            if not isinstance(desc, str):
                desc = entry.get("desc") or entry.get("title")
        else:
            info["n_bad"] += 1
            continue
        if not isinstance(desc, str) or not desc.strip():
            info["n_bad"] += 1
            continue
        desc = " ".join(desc.split())[:max_desc_chars]
        iid = ""
        if isinstance(iid_raw, (str, int)) and not isinstance(iid_raw, bool):
            iid = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(iid_raw)).strip("-.")[:48]
        if (iid and iid.lower() in seen_ids) or _norm_desc(desc) in seen_desc:
            info["n_dup"] += 1
            continue
        if len(out) >= max_items:
            info["truncated"] = True
            break
        if not iid:
            n = len(existing) + len(out) + 1
            iid = f"item{n}"
            while iid.lower() in seen_ids:
                n += 1
                iid = f"item{n}"
        out.append((iid, desc))
        seen_ids.add(iid.lower())
        seen_desc.add(_norm_desc(desc))
    info["n_kept"] = len(out)
    return out, info


def _scout_prompt(task: ResearchTask, max_items: int) -> str:
    return (
        f"{task.prompt()}\n\n"
        "WORKFLOW STEP: SCOUT. You are the first step of a scripted workflow. Do NOT implement anything yet. Explore "
        "`/workspace` (README, code, checkers, `python3 eval_public.py`) and split this task into a work list: write "
        f"`/workspace/{WORKLIST_FILE}` containing a JSON array of objects "
        '{"id": "<short-unique-slug>", "description": "<what this item covers: files, behaviour, how to check it>"}. '
        "Together the items must complete the whole task. Make them independently workable: after you, each item is "
        "handed, in list order, to a separate fresh agent that sees only the task prompt and its one item, in this "
        f"same workspace. Use between 3 and {max_items} items (at most {max_items}); put shared foundation work first "
        "if later items depend on it. Commit the file and stop with a one-line summary."
    )


def _verifier_prompt(task: ResearchTask, s: int, k: int, iid: str, focus: str) -> str:
    return (
        f"{task.prompt()}\n\n"
        f"SCOPE: you are the adversarial VERIFIER for item `{iid}` (step {s} of {k} in a scripted loop over this "
        f"task's items). The item:\n- {focus}\n"
        "An earlier step just attempted this item in `/workspace` (see `git log --oneline` and `git show`). Assume "
        "that attempt is wrong. Try to break it: find inputs or cases where it fails, using the tools available (the "
        "public evaluator, the task's checkers, your own tests). If you find a failure, fix it and commit; if you "
        "cannot find one, change nothing. Work ONLY on this item; do not touch other items or their files. Stop with "
        "a short summary of what you tested and what, if anything, you fixed."
    )


def _critic_prompt(task: ResearchTask, rnd: int, max_new: int, eval_out: str, git_log: str) -> str:
    return (
        f"{task.prompt()}\n\n"
        f"WORKFLOW STEP: COMPLETENESS CRITIC (round {rnd}). Every item in `{WORKLIST_FILE}` has already been attempted "
        "by a scripted loop of fresh agents, one item each. Do NOT implement anything; your job is to find what is "
        f"still MISSING or UNFINISHED. Read `{WORKLIST_FILE}`, the git log and the public evaluator output (below; "
        "re-run `python3 eval_public.py` and inspect files as needed). Then write "
        f"`/workspace/{WORKLIST_MORE_FILE}`: a JSON array of NEW work items "
        '{"id": "<short-unique-slug>", "description": "<what exactly remains and how to check it>"} for parts of the '
        "task no item covered, or items whose attempt is unfinished or broken (give those a NEW id such as "
        "`<old id>-fix` and say exactly what remains). Entries repeating an existing id or description are ignored. "
        f"Write `[]` if nothing is missing. At most {max_new} entries. Commit and stop with a one-line summary.\n\n"
        f"Public evaluator output (run by the harness just now):\n```\n{eval_out}\n```\n\n"
        f"`git log --oneline` (latest 40):\n```\n{git_log}\n```"
    )


def _integrate_prompt(task: ResearchTask) -> str:
    return (
        f"{task.prompt()}\n\n"
        "WORKFLOW STEP: INTEGRATE (final step). All items of this task were attempted by earlier steps of a scripted "
        f"loop, one fresh agent per item (see `{WORKLIST_FILE}` and `git log --oneline`). Run the public evaluator, "
        "fix anything broken or inconsistent across items, commit, and stop with a short summary."
    )


def _run_workflow(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    method_name: str,
    item_source: str,
    verify: bool,
    until_dry: bool,
    integrate: bool,
    effort: str = "high",
    max_items: int = 40,
    max_dry_rounds: int = 3,
    max_new_per_round: int = 15,
    revert_on_regression: bool = True,
) -> dict[str, Any]:
    if item_source not in ("scout", "given"):
        raise ValueError(f"item_source must be 'scout' or 'given', got {item_source!r}")
    given: list[tuple[str, str]] = []
    if item_source == "given":
        items_fn = getattr(task, "work_items", None)
        if not callable(items_fn):
            raise ValueError(f"task {task.name!r} defines no work_items(); {method_name} needs a fixed item list")
        given = list(items_fn())
    config: dict[str, Any] = {
        "effort": effort, "item_source": item_source, "verify": verify, "until_dry": until_dry,
        "integrate": integrate, "max_items": max_items, "revert_on_regression": revert_on_regression,
    }
    if until_dry:
        config.update(max_dry_rounds=max_dry_rounds, max_new_per_round=max_new_per_round)
    tracker = RunTracker(run_id, task, model, method_name, config, run_dir)
    jail = _init_workspace(run_dir, task)
    first_aid = "scout" if item_source == "scout" else "i1"
    tracker.attach_task_service(jail, first_aid)  # one instance for all sessions (shared workspace)
    init_pt = tracker.checkpoint_and_grade(first_aid, jail, "init", force=True)
    st: dict[str, Any] = {"best_pub": init_pt.public_score if init_pt else 0.0, "best_sha": jail.head_commit(),
                          "last_stop": "natural", "stopped": False}
    sessions: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []

    def step(aid: str, role: str, prompt: str, item: str | None = None, capture: str | None = None) -> str | None:
        """One fresh session, then keep-or-revert by public score. Returns the `capture` workspace file as read right
        after the session (before any revert). Sets st['stopped'] on a spend limit."""
        u0 = tracker.usage.to_dict()
        pre_sha = jail.head_commit()
        pre_best = st["best_pub"]
        res = run_agent_session(
            client=client, tracker=tracker, jail=jail, model=model, reasoning_effort=effort,
            user_prompt=prompt, agent_id=aid,
        )
        sessions.append(res)
        st["last_stop"] = res["stop_reason"]
        u1 = tracker.usage.to_dict()
        rec: dict[str, Any] = {
            "agent_id": aid, "role": role, "item": item, "stop_reason": res["stop_reason"],
            "turns": res.get("turns", 0),
            "weighted_tokens": int((u1.get("weighted_tokens") or 0) - (u0.get("weighted_tokens") or 0)),
            "completion_tokens": int((u1.get("completion_tokens") or 0) - (u0.get("completion_tokens") or 0)),
        }
        steps.append(rec)
        captured = _read_ws_text(jail, capture) if capture else None
        if "spend_limit" in res["stop_reason"]:
            st["stopped"] = True
            rec["spend_limited"] = True
            return captured
        jail.snapshot_commit(f"{aid}: session end")
        changed = _changed_since(jail, pre_sha)
        cur_pub = _public_score(jail, task)
        kept = cur_pub >= st["best_pub"]
        if kept:
            st["best_pub"], st["best_sha"] = cur_pub, jail.head_commit()
        elif revert_on_regression and st["best_sha"]:
            jail._host_git("checkout", st["best_sha"], "--", ".", check=False)
            jail.snapshot_commit(f"revert({aid}): restore best public score {st['best_pub']:.2f}")
        pt = tracker.checkpoint_and_grade(aid, jail, f"{role}_{aid}_boundary", force=True)
        u = tracker.usage.to_dict()
        rec.update({
            "changed": bool(changed), "n_changed_files": len(changed), "changed_files": changed[:40],
            "kept": kept, "reverted": (not kept) and revert_on_regression,
            "best_public_before": round(pre_best, 4), "step_public_score": round(cur_pub, 4),
            "hidden_score": round(pt.hidden_score, 4) if pt else round(max(0.0, tracker.best_hidden), 4),
            "best_hidden_so_far": round(max(0.0, tracker.best_hidden), 4),
            "cumulative_weighted_tokens": int(u.get("weighted_tokens") or 0),
            "cumulative_wall_s": round(tracker.active_wall_time_s(), 2),
        })
        return captured

    items: list[tuple[str, str]] = []  # (id, description) of every item ever scheduled, in order
    focus_of: dict[str, str] = {}      # given items: the task's own focus string (identical to run_itemloop)

    def bookkeep(label: str) -> None:
        """Harness-owned files: rewrite the cumulative WORKLIST.json and clear WORKLIST_MORE.json, then commit. The
        public score is unaffected, so the bookkeeping commit becomes the new revert target."""
        try:
            more = jail.workspace_dir / WORKLIST_MORE_FILE
            if more.is_symlink() or more.is_file():
                more.unlink()
            wl = jail.workspace_dir / WORKLIST_FILE
            if wl.is_symlink():
                wl.unlink()
            jail.write_file(WORKLIST_FILE, json.dumps([{"id": i, "description": d} for i, d in items], indent=2) + "\n")
        except (OSError, ValueError):
            return
        before = jail.head_commit()
        if jail.snapshot_commit(f"harness: {label}") != before:
            st["best_sha"] = jail.head_commit()

    n_steps = 0

    def do_item(iid: str, desc: str) -> None:
        nonlocal n_steps
        n_steps += 1
        focus = focus_of.get(iid) or f"item `{iid}`: {desc}"
        step(f"i{n_steps}", "item", _itemloop_prompt(task, n_steps, len(items), [focus]), item=iid)
        if verify and not st["stopped"]:
            step(f"v{n_steps}", "verifier", _verifier_prompt(task, n_steps, len(items), iid, focus), item=iid)

    # 1. Work list: scouted by a model and validated by code, or given by the task.
    worklist_source = item_source
    scout_info: dict[str, Any] | None = None
    if item_source == "scout":
        raw = step("scout", "scout", _scout_prompt(task, max_items), capture=WORKLIST_FILE)
        if not st["stopped"]:
            items, scout_info = _parse_worklist(raw, max_items=max_items)
            if not items:
                items, worklist_source = [WHOLE_TASK_ITEM], "fallback"
            bookkeep("canonical worklist from scout")
    else:
        items = list(given)
        focus_of = {iid: focus for iid, focus in given}

    # 2. Loop: one fresh scoped session per item (+ an adversarial verifier session per item).
    for iid, desc in list(items):
        if st["stopped"]:
            break
        do_item(iid, desc)

    # 3. Completeness critic until dry: stop after two consecutive rounds with nothing new, or at the round cap.
    dry_rounds: list[dict[str, Any]] = []
    dry_stop = None
    if until_dry and not st["stopped"]:
        empty_streak = 0
        dry_stop = "round_cap"
        for rnd in range(1, max_dry_rounds + 1):
            bookkeep(f"worklist before critic round {rnd}")
            ev = jail.exec("python3 eval_public.py", timeout_s=45.0)
            eval_out = (ev.combined_output or "")[:3000]
            git_log = jail._host_git("log", "--oneline", "-n", "40", check=False).stdout[:4000]
            raw = step(f"critic{rnd}", "critic", _critic_prompt(task, rnd, max_new_per_round, eval_out, git_log),
                       capture=WORKLIST_MORE_FILE)
            if st["stopped"]:
                dry_stop = "spend_limit"
                break
            new, info = _parse_worklist(raw, max_items=max_new_per_round, existing=items)
            dry_rounds.append({"round": rnd, "n_new": len(new),
                               "new_items": [{"id": i, "description": d} for i, d in new], "parse": info})
            if not new:
                empty_streak += 1
                if empty_streak >= 2:
                    dry_stop = "two_empty_rounds"
                    break
                continue
            empty_streak = 0
            items.extend(new)
            for iid, desc in new:
                if st["stopped"]:
                    break
                do_item(iid, desc)
            if st["stopped"]:
                dry_stop = "spend_limit"
                break

    # 4. Integrate: one final fresh session across all items.
    if integrate and not st["stopped"]:
        bookkeep("final worklist before integrate")
        step("integrate", "integrate", _integrate_prompt(task))

    verifiers = [
        {"agent_id": s["agent_id"], "item": s["item"], "changed": s.get("changed"),
         "kept": (s.get("kept") if s.get("changed") else None), "stop_reason": s["stop_reason"],
         "weighted_tokens": s["weighted_tokens"]}
        for s in steps if s["role"] == "verifier"
    ]
    n_added = sum(r["n_new"] for r in dry_rounds)
    extra = {
        "sessions": sessions,
        "steps": steps,
        "worklist_source": worklist_source,
        "worklist": [{"id": i, "description": d} for i, d in items],
        "worklist_size": len(items),
        "initial_worklist_size": len(items) - n_added,
        "scout_parse": scout_info,
        "dry_rounds": dry_rounds,
        "dry_items_added_per_round": [r["n_new"] for r in dry_rounds],
        "dry_stop": dry_stop,
        "verifiers": verifiers,
    }
    return tracker.save_summary(st["last_stop"], extra)


def run_wf_scout_loop(client: InferHubClient, task: ResearchTask, model: str, run_dir: Path, run_id: str, *,
                      effort: str = "high", **kw: Any) -> dict[str, Any]:
    """wf_scout:loop -- scout writes WORKLIST.json; code loops one fresh session per item; one integrate session."""
    return _run_workflow(client, task, model, run_dir, run_id, method_name="wf_scout_loop", item_source="scout",
                         verify=False, until_dry=False, integrate=True, effort=effort, **kw)


def run_wf_scout_loop_verify(client: InferHubClient, task: ResearchTask, model: str, run_dir: Path, run_id: str, *,
                             effort: str = "high", **kw: Any) -> dict[str, Any]:
    """wf_scout:verify -- as wf_scout:loop, plus a fresh adversarial verifier session after every item session."""
    return _run_workflow(client, task, model, run_dir, run_id, method_name="wf_scout_loop_verify",
                         item_source="scout", verify=True, until_dry=False, integrate=True, effort=effort, **kw)


def run_wf_scout_loop_dry(client: InferHubClient, task: ResearchTask, model: str, run_dir: Path, run_id: str, *,
                          effort: str = "high", max_dry_rounds: int = 3, **kw: Any) -> dict[str, Any]:
    """wf_scout:dry -- as wf_scout:loop, plus completeness-critic rounds (WORKLIST_MORE.json) looping over new items
    until two consecutive rounds add nothing or max_dry_rounds critic rounds ran; then integrate."""
    name = "wf_scout_loop_dry" if max_dry_rounds == 3 else f"wf_scout_loop_dry{max_dry_rounds}"
    return _run_workflow(client, task, model, run_dir, run_id, method_name=name, item_source="scout",
                         verify=False, until_dry=True, integrate=True, effort=effort, max_dry_rounds=max_dry_rounds,
                         **kw)


def run_wf_given_loop_verify(client: InferHubClient, task: ResearchTask, model: str, run_dir: Path, run_id: str, *,
                             effort: str = "high", **kw: Any) -> dict[str, Any]:
    """wf_given:verify -- itemloop:all over the task's GIVEN work_items() (identical item prompts) plus the per-item
    adversarial verifier; no scout and no integrate session, so it differs from itemloop:all only by the verifiers."""
    return _run_workflow(client, task, model, run_dir, run_id, method_name="wf_given_loop_verify",
                         item_source="given", verify=True, until_dry=False, integrate=False, effort=effort, **kw)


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


# ---------------------------------------------------------------------------
# 9. Island evolution (`swarm_evo:N`): AlphaEvolve/ShinkaEvolve-style islands adapted to coding agents
# ---------------------------------------------------------------------------
# Task-agnostic, mutually different strategy priors (one per island, cycled when N > len). They say HOW to work,
# never what the answer is, so they apply to any task.
EVO_PRIORS: list[tuple[str, str]] = [
    ("spec_first",
     "SPEC/INVARIANTS FIRST. Before editing solution code, read the task materials, existing code and evaluator "
     "closely and pin down the exact contract: inputs, outputs, invariants, edge cases and how scoring works. Then "
     "implement directly against that contract, systematically, preferring correctness and completeness over "
     "cleverness."),
    ("empirical_prober",
     "EMPIRICAL PROBER. Do not trust your reading of the code or docs alone. Before changing solution code, write "
     "small throwaway experiments (scripts, one-off runs, inspecting failing cases and actual outputs) that measure "
     "how the system really behaves, and let what you observe decide each change."),
    ("hill_climber",
     "MINIMAL HILL-CLIMBER. Make the smallest change that raises the public evaluator's score, run the evaluator "
     "after every change, and keep only changes that verifiably help. Go after the cheapest remaining failures or "
     "losses first; avoid large rewrites."),
    ("contrarian",
     "CONTRARIAN. Name to yourself the most obvious approach a typical engineer would take here, then deliberately "
     "pursue a structurally different one (different algorithm, representation, decomposition or order of attack), "
     "and focus on the parts others would likely neglect. Only fall back to the obvious approach where measurements "
     "show yours is clearly worse."),
    ("breadth_first",
     "BREADTH FIRST. Aim for partial credit on every part of the problem before deepening any one part: survey all "
     "the ways the evaluator awards score, get a basic working answer for each, then improve the weakest areas."),
    ("rebuild_weakest",
     "REBUILD THE WEAKEST PART. Find the component or code path responsible for the most lost score and consider "
     "replacing it with a cleaner, more general design instead of patching it; verify the replacement does not "
     "regress anything else."),
]

_EVO_SKIP_KEYS = {"public_score", "all_ok", "passed", "total", "import_error", "error", "valid"}


def _public_eval(jail: GitJail, task: ResearchTask) -> tuple[float, dict[str, Any]]:
    """Like `_public_score`, but also returns the parsed public-evaluator JSON (for per-slice comparisons)."""
    ev = jail.exec("python3 eval_public.py", timeout_s=45.0)
    if ev.returncode == 0:
        lines = ev.stdout.strip().splitlines()
        for txt in (ev.stdout, lines[-1] if lines else ""):
            try:
                obj = json.loads(txt)
            except Exception:
                continue
            if isinstance(obj, dict) and "public_score" in obj:
                try:
                    return float(obj["public_score"]), obj
                except (TypeError, ValueError):
                    break
    try:
        g = task.grade(jail, include_hidden=False)
        if g.valid:
            return float(g.public_score), {}
    except Exception:
        pass
    return -1.0, {}


def _score_slices(obj: dict[str, Any]) -> dict[str, float]:
    """Generic per-slice breakdown of a public-evaluator JSON. Understands the shapes our tasks emit:
    {"families": {"x": "3/5"}}, {"sections": {...}}, numeric dicts, row lists [{"name"/"id": .., "score"/"ok": ..}],
    and name lists such as {"failing": [..]} (keyed with '!' so a name missing on one side means 'passing')."""
    out: dict[str, float] = {}
    for k, v in obj.items():
        if k in _EVO_SKIP_KEYS:
            continue
        if isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, (bool, int, float)):
                    out[f"{k}.{kk}"] = float(vv)
                elif isinstance(vv, str):
                    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*", vv)
                    if m:
                        den = float(m.group(2))
                        out[f"{k}.{kk}"] = float(m.group(1)) / den if den else 0.0
        elif isinstance(v, list):
            if v and all(isinstance(x, str) for x in v):
                for name in v:
                    out[f"{k}!{name}"] = 0.0
            else:
                for idx, row in enumerate(v):
                    if not isinstance(row, dict):
                        continue
                    name = row.get("name", row.get("id", row.get("case", idx)))
                    val = row.get("score")
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        out[f"{k}.{name}"] = float(val)
                    elif "ok" in row:
                        out[f"{k}.{name}"] = float(bool(row["ok"]))
    return out


def _slice_wins(donor: dict[str, float], receiver: dict[str, float]) -> list[str]:
    """Slices on which `donor` is strictly better than `receiver` (slices missing on one side are skipped, except
    name-list slices, where absence means passing)."""
    wins = []
    for key in sorted(set(donor) | set(receiver)):
        neg = "!" in key
        if not neg and (key not in donor or key not in receiver):
            continue
        d = donor.get(key, 1.0)
        r = receiver.get(key, 1.0)
        if d > r + 1e-9:
            wins.append(key)
    return wins


def _diff_numstat(jail: GitJail, a: str, b: str) -> tuple[int, list[str]]:
    """(changed lines, changed files) between two commits; a binary file counts as 2 lines."""
    r = jail._host_git("diff", "--numstat", a, b, check=False)
    lines, files = 0, []
    for ln in r.stdout.splitlines():
        parts = ln.split("\t")
        if len(parts) < 3:
            continue
        add, rem = parts[0], parts[1]
        files.append(parts[2])
        lines += (int(add) if add.isdigit() else 1) + (int(rem) if rem.isdigit() else 1)
    return lines, files


def _added_lines(diff_text: str) -> set[str]:
    out = set()
    for ln in diff_text.splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            s = ln[1:].strip()
            if len(s) >= 4:
                out.add(s)
    return out


def _bounded_diff(full_diff: str, max_chars: int) -> tuple[str, bool, list[str]]:
    """Keep whole per-file chunks (smallest first, original order) while they fit: (text, truncated, omitted files)."""
    if len(full_diff) <= max_chars:
        return full_diff, False, []
    chunks = [c for c in re.split(r"(?=^diff --git )", full_diff, flags=re.M) if c.strip()]
    keep_idx, omitted, used = set(), [], 0
    for i in sorted(range(len(chunks)), key=lambda i: len(chunks[i])):
        if used + len(chunks[i]) <= max_chars:
            keep_idx.add(i)
            used += len(chunks[i])
        else:
            m = re.match(r"diff --git a/(\S+)", chunks[i])
            omitted.append(m.group(1) if m else "?")
    return "".join(chunks[i] for i in sorted(keep_idx)), True, omitted


def _jaccard(a: set[str], b: set[str]) -> float | None:
    u = a | b
    return round(len(a & b) / len(u), 4) if u else None


def run_swarm_evo(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    effort: str = "high",
    n_islands: int = 4,
    ctx_cap_tokens: int = 80_000,
    token_budget: float = 3_200_000.0,
    migrate_every: int = 2,
    max_migrant_chars: int = 12_000,
    novelty_min_lines: int = 4,
    dup_patience: int = 2,
    stall_patience: int = 4,
    max_rounds: int = 20,
    epoch_max_wall_s: float | None = 2700.0,
    parallel: bool = True,
) -> dict[str, Any]:
    """`swarm_evo_islands`: island evolution with short fresh-context epochs, public-score selection and migration.

    Why (docs/data/swarm_research_hydrogen_2026-12-06.md, B.1 + "Rank 1"): our swarms lost because all agents start
    identically, ignore voluntary coordination, run one long session each (context inertia) and nothing recombines
    partial progress. Here the HARNESS does all coordination; agents only ever see the task plus harness-built notes.

    Design (every knob is a parameter):
    - Islands: `n_islands` (default 4) git clones (`clone_to`) of the canonical `workspace` (`_init_workspace`), each
      seeded with a different task-agnostic strategy prior from EVO_PRIORS (spec-first, empirical prober, minimal
      hill-climber, contrarian, then breadth-first, rebuild-weakest; cycled if N > 6). An island keeps its prior for
      the whole run so lineages stay distinct.
    - Epochs: each island runs a sequence of SHORT fresh sessions: `run_agent_session(max_context_tokens=
      ctx_cap_tokens)` (default 80k, well below the ~200-400k natural stopping point) warns at 80% and then stops with
      stop_reason `context_cap`; sessions may also stop naturally earlier. `epoch_max_wall_s` (default 2700 s) is a
      per-epoch safety wall cap.
    - Synchronous rounds: every round runs one epoch on every active island, in threads if `parallel` (default) else
      one after another (for the 7 GB machine). Migrants are chosen from the archive as it stood at the round's start,
      so both modes make the same decisions; the cost is that a parallel round waits for its slowest island.
    - Selection: after each epoch the harness (not the agent) scores the island head with the PUBLIC evaluator
      (`_public_eval`). Kept if the score strictly improves, or ties AND the diff vs the parent is not a near-duplicate
      (>= `novelty_min_lines`=4 changed lines: neutral drift is kept as a possible stepping stone). Otherwise
      (regression, failed eval, or a tie with a near-duplicate diff = novelty rejection) the island is restored to its
      parent with `git restore --source=<parent>` (which also drops files the epoch added) plus a revert commit, so the
      next epoch always starts from the island's own best commit. The island's best is published as `refs/evo/best`.
    - Archive: one entry per epoch (island, epoch, round, parent/head commits, public score, kept + reason, changed
      lines/files vs parent, diff hash, behavioural fingerprint = hash of the per-slice public breakdown, epoch
      weighted tokens, stop reason, migrant offered/donor/selection rule, which of the migrant's files the epoch
      touched and how many of the migrant's added lines it adopted). Written to `evo_archive.jsonl` and the summary.
    - Stagnation: an island retires after `dup_patience` (2) consecutive near-duplicate epochs that did not improve
      (novelty-rejected: nothing new to try) or
      `stall_patience` (4) consecutive epochs without a strict public improvement. Retired islands are not re-seeded.
    - Migration/crossover: on island epochs e with e % `migrate_every` == 0 (default 2: epochs 2, 4, ...), the prompt
      carries ONE migrant: the donor island's lineage diff (base -> donor best), fetched into the receiver repo as
      branch `migrant_<donor>` so the agent can `git show`/`git diff` it, and inlined bounded to `max_migrant_chars`
      (12k; whole file chunks smallest-first, omitted files listed). Donors are islands with a contribution
      (best != base). The global champion (best public island) is never the donor when another candidate exists
      (ShinkaEvolve). Among the rest, prefer donors not yet offered to this receiver at their current best commit,
      then the one winning the most public slices vs the receiver ("slice_advantage"), else the highest public score
      ("best_non_champion"). The agent is asked to port/reconcile it without regressing; the result is verified by the
      public evaluator like any change. `migrate_every=0` disables migration.
    - Budget/stopping (matched compute): stop when total weighted tokens (`tracker.usage.weighted_tokens`, the metric
      used for all methods) reach `token_budget` (default 3.2M, ~4x the median single-agent reasoning_high run of
      ~0.8M), checked before every epoch and between turns of running epochs (`before_turn_hook` sets a shared stop
      event, so overshoot is at most one LLM call per running island); or when all islands are retired; or after
      `max_rounds` (20, safety net); or on a spend limit. The top-level stop_reason is "natural" for the normal
      endings (so run_exp treats the run as complete); the detailed reason is `extra.evo_stop`.
    - Final artifact: the island with the best PUBLIC score (ties: earliest round to reach it, then lowest index) is
      `git reset --hard` into the canonical `workspace` and graded last, so `final_public_score`/`final_hidden_score`
      describe the public-selected artifact. `best_hidden_score` keeps the tracker's oracle semantics (max hidden over
      every checkpoint of every island) and is NOT what this method ships; `extra.selected` restates the pick.
    - Telemetry: archive above, per-island summary, pairwise Jaccard overlap of files touched (all epochs, and kept
      lineage only) across islands, and migration counts (offered / touched migrant files / adopted lines / kept /
      improved / offered the champion).
    """
    priors = [EVO_PRIORS[i % len(EVO_PRIORS)] for i in range(n_islands)]
    config: dict[str, Any] = {
        "effort": effort, "n_islands": n_islands, "ctx_cap_tokens": ctx_cap_tokens, "token_budget": token_budget,
        "migrate_every": migrate_every, "max_migrant_chars": max_migrant_chars,
        "novelty_min_lines": novelty_min_lines, "dup_patience": dup_patience, "stall_patience": stall_patience,
        "max_rounds": max_rounds, "epoch_max_wall_s": epoch_max_wall_s, "parallel": parallel,
        "priors": [p[0] for p in priors],
    }
    method_name = f"swarm_evo_islands_{n_islands}"
    if ctx_cap_tokens != 80_000:
        method_name += f"_c{ctx_cap_tokens / 1000:g}k"
    if token_budget != 3_200_000.0:
        method_name += f"_b{token_budget / 1000:g}k"
    tracker = RunTracker(run_id, task, model, method_name, config, run_dir)
    root = _init_workspace(run_dir, task, "workspace")
    tracker.attach_task_service(root, "root")
    tracker.checkpoint_and_grade("init", root, "init", force=True)
    base_sha = root.head_commit()
    base_pub, base_obj = _public_eval(root, task)

    isl_root = run_dir / "islands"
    isl_root.mkdir(exist_ok=True)
    islands: list[dict[str, Any]] = []
    for i in range(1, n_islands + 1):
        name = f"isl{i}"
        j = root.clone_to(isl_root / name, branch=name)
        tracker.attach_task_service(j, name)  # each island its own service instance (clones never inherit one)
        j._host_git("update-ref", "refs/evo/best", base_sha, check=False)
        islands.append({
            "name": name, "idx": i, "jail": j, "prior": priors[i - 1],
            "best_sha": base_sha, "best_pub": base_pub, "best_obj": base_obj, "best_round": 0,
            "epochs": 0, "dup_streak": 0, "stall_streak": 0, "retired": None,
            "touched": set(), "history": [], "offered": set(),
        })
    by_name = {isl["name"]: isl for isl in islands}

    archive: list[dict[str, Any]] = []
    archive_lock = threading.Lock()
    archive_path = run_dir / "evo_archive.jsonl"
    stop_ev = threading.Event()

    def _wtok() -> float:
        with tracker._lock:
            return float(tracker.usage.weighted_tokens)

    def _champion() -> dict[str, Any]:
        return max(islands, key=lambda s: (s["best_pub"], -s["best_round"], -s["idx"]))

    def _choose_migrant(rec: dict[str, Any]) -> dict[str, Any] | None:
        cands = [d for d in islands if d is not rec and d["best_sha"] != base_sha]
        if not cands:
            return None
        champ = _champion()
        pool = [d for d in cands if d is not champ] or cands
        pool = [d for d in pool if (d["name"], d["best_sha"]) not in rec["offered"]] or pool
        rec_slices = _score_slices(rec["best_obj"])
        wins = {d["name"]: _slice_wins(_score_slices(d["best_obj"]), rec_slices) for d in pool}
        by_slices = max(pool, key=lambda d: (len(wins[d["name"]]), d["best_pub"], -d["idx"]))
        if wins[by_slices["name"]]:
            donor, rule = by_slices, "slice_advantage"
        else:
            donor = max(pool, key=lambda d: (d["best_pub"], -d["idx"]))
            rule = "best_non_champion" if donor is not champ else "champion_only_candidate"
        rj: GitJail = rec["jail"]
        branch = f"migrant_{donor['name']}"
        rj._host_git("fetch", "--no-tags", str(donor["jail"].workspace_dir),
                     f"+refs/evo/best:refs/heads/{branch}", check=False)
        full = rj._host_git("diff", base_sha, branch, check=False).stdout
        stat = rj._host_git("diff", "--stat", base_sha, branch, check=False).stdout
        text, truncated, omitted = _bounded_diff(full, max_migrant_chars)
        rec["offered"].add((donor["name"], donor["best_sha"]))
        return {
            "donor": donor["name"], "donor_sha": donor["best_sha"], "donor_public": donor["best_pub"], "rule": rule,
            "slice_wins": wins[donor["name"]], "branch": branch, "diff": text, "stat": stat,
            "truncated": truncated, "omitted_files": omitted, "chars": len(full),
            "files": set(_diff_numstat(rj, base_sha, branch)[1]), "added": _added_lines(full),
            "champion": champ["name"],
        }

    def _epoch_prompt(rec: dict[str, Any], migrant: dict[str, Any] | None) -> str:
        parts = [
            task.prompt(),
            "",
            f"=== EVOLUTIONARY ISLAND {rec['name']} (of {n_islands}), EPOCH {rec['epochs'] + 1} ===",
            "You are one short session in a harness-run evolutionary search. Each session has a limited context "
            f"budget (about {ctx_cap_tokens} tokens); you will be told when it is nearly used up. When you stop, the "
            "harness scores `/workspace` with the public evaluator: the result is KEPT if the public score does not "
            "drop and REVERTED to this island's best otherwise. So commit working increments early, never leave the "
            "code broken, and end with a short summary of what you changed, the verified score, and what to try next.",
            "",
            f"YOUR ISLAND'S STRATEGY (follow it; other islands follow different ones): {rec['prior'][1]}",
            "",
            f"Current state: `/workspace` holds this island's best version so far (public score {rec['best_pub']:.2f}; "
            "see `git log --oneline`).",
        ]
        if rec["history"]:
            parts.append("Recent epochs on this island (harness-verified):")
            for h in rec["history"][-3:]:
                parts.append(
                    f"- epoch {h['epoch']}: public {h['public_score']:.2f} vs parent {h['parent_public']:.2f} -> "
                    f"{'KEPT' if h['kept'] else 'REVERTED'} ({h['reason']}); files: {', '.join(h['files'][:8]) or 'none'}"
                    f"; its notes: {h['note'][:400]!r}"
                )
        if migrant is not None:
            why = (f"it beats yours on {len(migrant['slice_wins'])} public slice(s), e.g. "
                   f"{', '.join(migrant['slice_wins'][:6])}" if migrant["rule"] == "slice_advantage"
                   else "it is a strong alternative lineage")
            parts += [
                "",
                f"=== MIGRANT FROM ISLAND {migrant['donor']} (public score {migrant['donor_public']:.2f}) ===",
                f"Another island, working with a different strategy, reached the version below; {why}. Port or "
                "reconcile the ideas from it that would help YOUR version, without regressing what yours already does "
                "well. Do not just replace your work with it. Its full tree is in your repo as branch "
                f"`{migrant['branch']}` (e.g. `git diff {base_sha[:12]} {migrant['branch']} -- <file>`, "
                f"`git show {migrant['branch']}:<file>`). Its changes relative to the starter code:",
                f"```\n{migrant['stat'][-2000:]}\n```",
                f"```diff\n{migrant['diff']}\n```",
            ]
            if migrant["truncated"]:
                parts.append(f"(Diff truncated; omitted files: {', '.join(migrant['omitted_files'][:20])}; view them via git.)")
        return "\n".join(parts)

    def _run_epoch(rec: dict[str, Any], rnd: int, migrant: dict[str, Any] | None) -> dict[str, Any]:
        j: GitJail = rec["jail"]
        n_e = rec["epochs"] + 1
        aid = f"{rec['name']}_e{n_e}"
        parent_sha, parent_pub = rec["best_sha"], rec["best_pub"]
        parent_head = j.head_commit()

        def _budget_hook(_turn: int, _msgs: list[dict[str, Any]]) -> str | None:
            if _wtok() >= token_budget:
                stop_ev.set()
            return None

        msgs: list[dict[str, Any]] = []
        res = run_agent_session(
            client=client, tracker=tracker, jail=j, model=model, reasoning_effort=effort,
            user_prompt=_epoch_prompt(rec, migrant), agent_id=aid,
            before_turn_hook=_budget_hook, stop_event=stop_ev, messages_out=msgs,
            max_context_tokens=ctx_cap_tokens, max_wall_s=epoch_max_wall_s,
        )
        # A capped epoch has no closing summary: fall back to its last non-empty assistant text for the island notes.
        note = (res.get("final_text") or "").strip() or next(
            (str(m.get("content") or "").strip() for m in reversed(msgs)
             if m.get("role") == "assistant" and str(m.get("content") or "").strip()), "")
        head = j.snapshot_commit(f"evo({aid}): epoch end")
        pub, obj = _public_eval(j, task)
        diff_lines, files = _diff_numstat(j, parent_head, head)
        diff_text = j._host_git("diff", parent_head, head, check=False).stdout
        near_dup = diff_lines < novelty_min_lines
        if pub > parent_pub:
            kept, reason = True, "improved"
        elif pub == parent_pub and not near_dup:
            kept, reason = True, "neutral_novel"
        elif pub == parent_pub:
            kept, reason = False, "near_duplicate"
        else:
            kept, reason = False, ("eval_failed" if (pub == -1.0 and not obj) else "regressed")
        if kept:
            rec["best_sha"], rec["best_obj"] = head, obj
            if pub > parent_pub:
                rec["best_pub"], rec["best_round"] = pub, rnd
            j._host_git("update-ref", "refs/evo/best", head, check=False)
        elif head != parent_head:
            j._host_git("restore", f"--source={parent_sha}", "--staged", "--worktree", ".", check=False)
            j.snapshot_commit(f"evo-revert({aid}): {reason}, restore island best {parent_pub:.2f}")
        rec["epochs"] = n_e
        rec["touched"].update(files)
        rec["dup_streak"] = rec["dup_streak"] + 1 if reason == "near_duplicate" else 0
        rec["stall_streak"] = 0 if pub > parent_pub else rec["stall_streak"] + 1
        pt = tracker.checkpoint_and_grade(aid, j, "epoch_boundary", force=True)
        with tracker._lock:
            u = tracker.agent_usage.get(aid)
            ep_wtok = round(u.weighted_tokens, 1) if u else 0.0
        slices = _score_slices(obj)
        entry: dict[str, Any] = {
            "island": rec["name"], "prior": rec["prior"][0], "epoch": n_e, "round": rnd, "agent_id": aid,
            "parent_sha": parent_sha, "head_sha": head, "parent_public": parent_pub, "public_score": pub,
            "kept": kept, "reason": reason, "diff_lines": diff_lines, "files": files,
            "diff_hash": hashlib.sha1(diff_text.encode()).hexdigest()[:12],
            "behaviour_fp": hashlib.sha1(
                json.dumps(sorted((k, round(v, 4)) for k, v in slices.items())).encode()).hexdigest()[:12],
            "n_slices": len(slices), "weighted_tokens": ep_wtok, "stop_reason": res.get("stop_reason", ""),
            "turns": res.get("turns", 0),
            "hidden_after_telemetry_only": round(pt.hidden_score, 4) if pt else None,
            "migrant": None, "note": note[:600],
        }
        if migrant is not None:
            entry["migrant"] = {
                "donor": migrant["donor"], "donor_public": migrant["donor_public"], "rule": migrant["rule"],
                "champion_at_offer": migrant["champion"], "n_slice_wins": len(migrant["slice_wins"]),
                "chars": migrant["chars"], "truncated": migrant["truncated"],
                "files_touched": sorted(set(files) & migrant["files"]),
                "lines_adopted": len(_added_lines(diff_text) & migrant["added"]),
            }
        rec["history"].append(entry)
        if rec["dup_streak"] >= dup_patience:
            rec["retired"] = f"near_duplicate_x{rec['dup_streak']}"
        elif rec["stall_streak"] >= stall_patience:
            rec["retired"] = f"no_improvement_x{rec['stall_streak']}"
        with archive_lock:
            archive.append(entry)
            with archive_path.open("a") as f:
                f.write(json.dumps(entry) + "\n")
        return res

    evo_stop, agg_stop, rounds_run = "max_rounds", "natural", 0
    for rnd in range(1, max_rounds + 1):
        active = [s for s in islands if s["retired"] is None]
        if not active:
            evo_stop = "all_islands_stagnant"
            break
        if stop_ev.is_set() or _wtok() >= token_budget:
            evo_stop = "budget"
            break
        rounds_run = rnd
        plans = []
        for rec in active:
            due = migrate_every > 0 and (rec["epochs"] + 1) % migrate_every == 0
            plans.append((rec, _choose_migrant(rec) if due else None))
        results: list[dict[str, Any]] = []
        if parallel and len(plans) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(plans)) as pool:
                futs = [pool.submit(_run_epoch, rec, rnd, mig) for rec, mig in plans]
                results = [f.result() for f in futs]
        else:
            for rec, mig in plans:
                if stop_ev.is_set() or _wtok() >= token_budget:
                    break
                results.append(_run_epoch(rec, rnd, mig))
        spend = next((r["stop_reason"] for r in results if "spend_limit" in str(r.get("stop_reason", ""))), None)
        if spend:
            evo_stop, agg_stop = "spend_limit", spend
            break
    if evo_stop == "max_rounds" and (stop_ev.is_set() or _wtok() >= token_budget):
        evo_stop = "budget"

    # Final artifact: best PUBLIC island, reset into the canonical workspace and graded last.
    win = _champion()
    root._host_git("fetch", "--no-tags", str(win["jail"].workspace_dir), "+refs/evo/best:refs/heads/evo_selected",
                   check=False)
    root._host_git("reset", "--hard", win["best_sha"], check=False)
    final_pt = tracker.checkpoint_and_grade("final", root, f"final_selected_{win['name']}", force=True)

    archive.sort(key=lambda e: (e["round"], e["island"]))
    names = [s["name"] for s in islands]
    kept_files = {s["name"]: set(_diff_numstat(s["jail"], base_sha, s["best_sha"])[1]) for s in islands}
    pairs_all: dict[str, float | None] = {}
    pairs_kept: dict[str, float | None] = {}
    for a_i in range(len(names)):
        for b_i in range(a_i + 1, len(names)):
            a, b = names[a_i], names[b_i]
            pairs_all[f"{a}-{b}"] = _jaccard(by_name[a]["touched"], by_name[b]["touched"])
            pairs_kept[f"{a}-{b}"] = _jaccard(kept_files[a], kept_files[b])

    def _mean(d: dict[str, float | None]) -> float | None:
        vals = [v for v in d.values() if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    mig_eps = [e for e in archive if e["migrant"]]
    extra = {
        "evo_stop": evo_stop,
        "rounds": rounds_run,
        "budget": {"token_budget": token_budget, "weighted_tokens_used": round(_wtok(), 1)},
        "base_public": base_pub,
        "selected": {
            "island": win["name"], "prior": win["prior"][0], "commit": win["best_sha"],
            "public_score": win["best_pub"],
            "hidden_score": round(final_pt.hidden_score, 4) if final_pt else None,
            "note": "chosen by public score only; best_hidden_score is the tracker's oracle max over all islands",
        },
        "islands": [{
            "island": s["name"], "prior": s["prior"][0], "best_public": s["best_pub"], "best_sha": s["best_sha"],
            "epochs": s["epochs"], "kept": sum(1 for h in s["history"] if h["kept"]),
            "improved": sum(1 for h in s["history"] if h["reason"] == "improved"),
            "retired": s["retired"], "files_touched": sorted(s["touched"]),
            "files_kept": sorted(kept_files[s["name"]]),
        } for s in islands],
        "overlap_jaccard": {
            "touched_all": pairs_all, "mean_touched_all": _mean(pairs_all),
            "kept_lineage": pairs_kept, "mean_kept_lineage": _mean(pairs_kept),
        },
        "migration": {
            "offered": len(mig_eps),
            "touched_migrant_files": sum(1 for e in mig_eps if e["migrant"]["files_touched"]),
            "adopted_lines": sum(1 for e in mig_eps if e["migrant"]["lines_adopted"] > 0),
            "kept": sum(1 for e in mig_eps if e["kept"]),
            "improved": sum(1 for e in mig_eps if e["reason"] == "improved"),
            "offered_champion": sum(1 for e in mig_eps if e["migrant"]["donor"] == e["migrant"]["champion_at_offer"]),
        },
        "archive": archive,
    }
    return tracker.save_summary(agg_stop, extra)


# ---------------------------------------------------------------------------
# 10. Structured swarm: diverse lenses + harness-verified findings ledger + synthesis
# ---------------------------------------------------------------------------
LEDGER_MOUNT = "/ledger"
PEERS_MOUNT = "/peers"

# (key, title, text). Task-agnostic research lenses (never task-specific hints); each names a starting "territory".
LEDGER_LENSES: list[tuple[str, str, str]] = [
    ("shift_auditor", "DISTRIBUTION / SHIFT AUDITOR",
     "Before modelling or changing solution code, compare what the task gives you across datasets, conditions, input "
     "families and evaluator slices (for example training vs validation vs deployment or unlabelled data, different "
     "input categories, different sections of the public evaluator). Measure where distributions, coverage or "
     "behaviour differ and which of those differences matter for the score. Your starting territory: the inputs and "
     "how they differ."),
    ("error_forensicist", "ERROR FORENSICIST",
     "Start from the worst outcomes: run the public evaluator and the current solution, collect the largest errors, "
     "failing cases, residuals and edge cases, and study them individually (group them, look for what they share) "
     "until you can explain their cause; then fix causes, not symptoms. Your starting territory: the failures."),
    ("mechanism_prober", "MECHANISM / STRUCTURE PROBER",
     "Design small controlled experiments that change one factor at a time (synthetic or hand-picked inputs, "
     "ablations, minimal programs or probes) to isolate cause and effect and to expose hidden variables, rules or "
     "structure that the documentation does not state. Plan experiments before running them; if they consume a "
     "limited shared resource, save every result to a file and never re-measure what is already known. Your starting "
     "territory: the underlying mechanism."),
    ("skeptic_synthesiser", "SKEPTIC-SYNTHESISER",
     "Start by building a reliable way to check claims (held-out splits, leave-one-group-out, counterfactual or "
     "ablation checks) and use it to stress-test the current solution and every finding in the ledger, posting "
     "confirmations and refutations as findings; then integrate the findings that survive into one coherent "
     "solution. Your starting territory: verification and integration."),
]


def _service_usage(tracker: RunTracker) -> dict[str, Any]:
    """Generic snapshot of the run's task services: requests per agent (HostService base stats) plus run-level
    counters whose name mentions a budget or starts with run_/board_ (shared-budget tasks expose these)."""
    with tracker._svc_lock:
        svcs = list(tracker._services)
    per_agent: dict[str, int] = {}
    shared: dict[str, float] = {}
    for svc in svcs:
        try:
            st = svc.stats()
        except Exception:
            continue
        aid = str(st.get("agent_id", ""))
        per_agent[aid] = per_agent.get(aid, 0) + int(st.get("requests", 0) or 0)
        for k, v in st.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and (
                    "budget" in k or k.startswith(("run_", "board_"))):
                shared[k] = max(shared.get(k, v), v)
    return {"requests_by_agent": per_agent, "run_counters": shared}


def _ledger_status(tracker: RunTracker, ledger: FindingsLedger, agent_ids: list[str],
                   token_budget: float | None) -> str:
    counts = ledger.counts_by_agent()
    parts = [f"[swarm status] Ledger: {sum(counts.values())} verified findings (by researcher: "
             + ", ".join(f"{a} {counts.get(a, 0)}" for a in agent_ids) + ")."]
    usage = _service_usage(tracker)
    if usage["requests_by_agent"]:
        reqs = ", ".join(f"{a} {usage['requests_by_agent'].get(a, 0)}" for a in agent_ids)
        line = f"Task-service requests so far this run: {reqs}"
        if usage["run_counters"]:
            line += " (run-level counters: " + ", ".join(
                f"{k}={v:g}" for k, v in sorted(usage["run_counters"].items())) + ")"
        parts.append(line + ". Check the ledger before spending more of a shared budget.")
    if token_budget:
        with tracker._lock:
            used = float(tracker.usage.weighted_tokens)
        parts.append(f"Team token budget: {used / token_budget:.0%} used.")
    return " ".join(parts)


def _ledger_agent_prompt(task: ResearchTask, aid: str, idx: int, n: int, lens: tuple[str, str, str], repeat: int,
                         timeout_s: float, status: str, known: str) -> str:
    _key, title, text = lens
    parts = [
        task.prompt(),
        "",
        f"=== STRUCTURED SWARM: you are researcher {aid} ({idx} of {n}), lens: {title} ===",
        f"{n} researchers work on this task at the same time, each in a private copy of the workspace and each with a "
        "DIFFERENT research lens, so that together you cover the problem instead of all exploring the same part. The "
        "team's result is the best public score reached by any researcher, or by a final synthesizer that integrates "
        "the team's verified findings into one solution after everyone has stopped.",
        "",
        f"YOUR LENS: {text}",
    ]
    if repeat:
        parts.append(f"(You are researcher #{repeat + 1} with this lens: deliberately pick a different starting point "
                     "and different sub-questions than the other researcher(s) with the same lens.)")
    parts += [
        "",
        "SHARED VERIFIED-FINDINGS LEDGER (run by the harness):",
        "- `post_finding(claim, evidence_script)`: publish a finding your teammates and the synthesizer should know: "
        "a fact about the data, system or evaluator; a mechanism or hidden rule; the cause of a class of failures; "
        "the measured effect of a change; or a dead end. The harness runs `evidence_script` (Python 3) on a READ-ONLY "
        f"view of your current /workspace (up to {timeout_s:g}s, no network, no task services, scratch files only in "
        "/tmp); the finding is accepted only if the script exits 0 and prints the quantitative evidence (numbers). So "
        "save measurements (e.g. experiment or probe results) to files in your workspace first, then post a script "
        "that recomputes the evidence from them. Post each substantive finding as soon as you have verified it; "
        "several small precise findings beat one vague summary, and negative results are valuable too.",
        f"- Teammates' accepted findings are delivered to you automatically as they appear; `read_findings()` shows "
        f"the whole ledger, which is also mirrored read-only at {LEDGER_MOUNT}/FINDINGS.md (evidence scripts in "
        f"{LEDGER_MOUNT}/scripts/; each ran in its poster's workspace).",
        "- Before any costly or budgeted experiment, check the ledger: do not re-measure what is already "
        "established, and build on teammates' findings instead of rediscovering them.",
        "",
        "Start in your lens's territory and stay with it until it stops paying off; after that, do whatever helps the "
        "team most. Improve the solution in your own workspace as you learn (verify with `python3 eval_public.py`, "
        "commit working increments, never leave it broken). When further work yields diminishing returns, stop with "
        "a short summary: what you found, what you changed, and your verified score.",
    ]
    if status:
        parts += ["", status]
    if known:
        parts += ["", "Findings already in the ledger:", known]
    return "\n".join(parts)


def run_swarm_ledger(
    client: InferHubClient,
    task: ResearchTask,
    model: str,
    run_dir: Path,
    run_id: str,
    *,
    n_agents: int = 4,
    effort: str = "high",
    token_budget: float | None = None,
    synth_reserve_frac: float = 0.2,
    parallel: bool = True,
    evidence_timeout_s: float = 60.0,
    status_every: int = 8,
    max_synth_ledger_chars: int = 40_000,
    synthesize: bool = True,
    adversarial_gate: bool = False,
    skeptic_max_tokens: float = 60_000,
    skeptic_service: bool = False,
    final_pick: str = "jail",
) -> dict[str, Any]:
    """`swarm_ledger` ("structured swarm"): diverse lenses + harness-verified findings ledger + final synthesis.

    Why (docs/data/swarm_research_hydrogen_2026-12-06.md B, Ranks 2-3; research_tasks_hydrogen_2026-12-07.md
    "Winning Swarm Design"): our board swarms ran 4 identical agents over the same space, never used the voluntary
    CLAIM tool, and on a shared-budget task burned the run's whole probe budget re-probing the same region. Here
    diversity, verification and propagation are enforced by the harness, not left to the agents.

    Design (every knob is a parameter):
    - Agents: `n_agents` (default 4) clones (`clone_to`) of the canonical `workspace`, run in parallel threads
      (`parallel=False` -> one after another, for the 7 GB machine; later agents then start with the ledger so far
      in their prompt). Each gets a distinct task-agnostic LENS from LEDGER_LENSES (shift auditor, error forensicist,
      mechanism prober, skeptic-synthesiser; cycled when N > 4, with a "pick a different starting point" note for
      repeats). Natural stopping, no turn caps. Every jail gets `tracker.attach_task_service`.
    - Ledger (board.FindingsLedger): tool `post_finding(claim, evidence_script)`; the harness pipes the script to
      `python3 -` in the poster's jail with readonly_workspace=True (`evidence_timeout_s`=60 s; no network and no task
      service, so evidence cannot spend a shared probe budget), and accepts iff exit 0 and stripped stdout >= 10 chars
      containing a digit. Claims 15-1500 chars, scripts <= 20k chars, stored output <= 3000 chars. Near-duplicate
      claims (token-set Jaccard >= 0.8 vs any accepted claim) are rejected. Every post (accepted or rejected + reason)
      is logged to `ledger.jsonl` and the summary. `read_findings()` returns the full ledger.
    - Unforgeable propagation: the ledger lives in host memory and is mirrored to `<run_dir>/ledger/` (FINDINGS.md +
      scripts/F-NNN.py) which every jail mounts READ-ONLY at /ledger; nothing agents write is ever read back. Before
      each LLM turn, `before_turn_hook` injects teammates' newly accepted findings (claim + last 8 output lines, <= 600
      chars each) plus a status line: ledger counts per agent, task-service requests per agent and any run-level
      budget counters from the services' stats (`_service_usage`), token budget use. A status-only line is also
      injected every `status_every` (8) turns. The prompt tells agents to read the ledger before costly/budgeted
      experiments and to start in their lens's territory.
    - Budget (optional, default None = natural stopping): when set, agents stop once weighted tokens reach
      `token_budget * (1 - synth_reserve_frac)` (shared stop event, checked before every turn) and the synthesizer
      stops at `token_budget`.
    - Synthesis: after all agents stop (unless a spend limit hit, or the budget is already exhausted), the best agent
      by PUBLIC score (ties: lowest index) is cloned into `synth/`; a fresh SYNTHESIZER session (no post tool, has
      `read_findings`) gets every agent's lens/public score/closing notes, the full ledger (<= `max_synth_ledger_chars`;
      the rest is at /ledger) and all agents' final workspaces mounted read-only at /peers/<id>, and is asked to
      integrate every verified finding and verify with the public evaluator.
    - Final artifact: the synthesizer if its public score >= the best agent's (ties go to the synthesizer, which
      started from that agent and integrated verified findings), else the best agent; never hidden scores. It is
      fetched into the canonical `workspace` (`git reset --hard`) and graded last, so final_* scores describe it.
    - Telemetry (`extra`): per-agent lens, weighted tokens, turns, stop reason, public score, posts/accepted, findings
      seen (fid + via prompt/hook/read_findings), injections, files touched; the whole ledger; synthesizer result and
      whether it improved the public score; selection; pairwise Jaccard of files touched across agents; service usage.
    - Adversarial gate (`adversarial_gate=True`, method `swarm_ledger_adv`; prereg addendum 13): after a finding's
      evidence passes, the poster's workspace is committed and cloned into `skeptics/<sid>` and a fresh, UNGRADED
      skeptic session (same model/effort, no task service so it cannot spend a shared probe budget, nothing it does
      is graded or selectable) gets the claim, script and output and must look for a simpler or different
      explanation (confounder, mix/selection, proxy, artifact, noise, evidence not testing the claim). It ends by
      calling `verdict(refuted, alternative, test_script)`. A refutation counts only if the harness re-runs
      `test_script` read-only in the skeptic's workspace and it exits 0 printing numbers; then the finding is
      rejected and listed as Disputed (with the alternative) for everyone. No verdict, a failed test, or
      refuted=false -> accepted. Each skeptic is capped at `skeptic_max_tokens` weighted tokens; skeptic tokens
      count toward the run's usage and `token_budget`. Reviews are in extra["skeptic_reviews"].
      `skeptic_service=True` (method `swarm_ledger_adv_svc`; prereg addendum 15) instead attaches the task service to
      each skeptic jail, so skeptics can run experiments drawn from the run's SAME shared probe budget.
    - `final_pick="harness"` (method `swarm_ledger_fp`; prereg addendum 18): the final selection scores each candidate
      (every agent + the synthesizer) with ONE harness-side public evaluation instead of the in-jail evaluator, which
      may have no budget left. Meant to be paired with a task variant that reserves those evaluations from the agents
      (e.g. catalyst_lab_r5), so the run's total public evaluations stay the same.
    """
    lenses = [LEDGER_LENSES[i % len(LEDGER_LENSES)] for i in range(n_agents)]
    config: dict[str, Any] = {
        "n_agents": n_agents, "effort": effort, "token_budget": token_budget,
        "synth_reserve_frac": synth_reserve_frac if token_budget else None, "parallel": parallel,
        "evidence_timeout_s": evidence_timeout_s, "status_every": status_every,
        "max_synth_ledger_chars": max_synth_ledger_chars, "synthesize": synthesize,
        "lenses": [ln[0] for ln in lenses],
        "adversarial_gate": adversarial_gate,
        "skeptic_max_tokens": skeptic_max_tokens if adversarial_gate else None,
        "skeptic_service": skeptic_service if adversarial_gate else None,
        "final_pick": final_pick,
    }
    if final_pick not in ("jail", "harness"):
        raise ValueError(f"final_pick must be 'jail' or 'harness', got {final_pick!r}")
    pick_public = (lambda j: _harness_public(j, task)) if final_pick == "harness" else (lambda j: _public_score(j, task))
    method_name = ("swarm_ledger_adv_svc_" if adversarial_gate and skeptic_service else
                   "swarm_ledger_adv_" if adversarial_gate else
                   "swarm_ledger_fp_" if final_pick == "harness" else "swarm_ledger_") + f"{n_agents}" + (
        "" if parallel else "_seq")
    if token_budget:
        method_name += f"_b{token_budget / 1000:g}k"
    tracker = RunTracker(run_id, task, model, method_name, config, run_dir)

    ledger_dir = run_dir / "ledger"
    if ledger_dir.exists():
        shutil.rmtree(ledger_dir)
    skeptic_reviews: list[dict[str, Any]] = []
    sk_lock = threading.Lock()
    sk_count = [0]

    def _skeptic_gate(author: str, claim: str, script: str, output: str, poster_jail: GitJail) -> tuple[bool, str]:
        if stop_ev.is_set():
            return True, "skeptic skipped (swarm stopping)"
        with sk_lock:
            sk_count[0] += 1
            sid = f"sk{sk_count[0]}-{author}"
        poster_jail.snapshot_commit(f"swarm_ledger({author}): pre-skeptic snapshot")
        sj = poster_jail.clone_to(run_dir / "skeptics" / sid, branch=sid)  # clones never inherit a service
        sj.author_name = sid
        if skeptic_service:
            tracker.attach_task_service(sj, sid)  # experiments come out of the run's shared budget
        verdict: dict[str, Any] = {}
        local_stop = threading.Event()

        def _verdict(a: dict[str, Any]) -> str:
            refuted = bool(a.get("refuted"))
            alt = str(a.get("alternative") or "").strip()
            test = str(a.get("test_script") or "")
            rec: dict[str, Any] = {"refuted_claimed": refuted, "alternative": alt[:2000]}
            if refuted:
                if not alt or not test.strip():
                    return ("A refutation needs both `alternative` and a `test_script` that prints the numbers "
                            "supporting it. Call verdict again.")
                r = sj.exec("python3 -", timeout_s=evidence_timeout_s, max_output_chars=12_000,
                            readonly_workspace=True, stdin_text=test)
                out = (r.stdout or "").strip()
                rec["test_output"] = truncate_output(out, 3000)
                rec["test_ok"] = (not r.timed_out and r.returncode == 0 and len(out) >= 10
                                  and any(ch.isdigit() for ch in out))
                if not rec["test_ok"]:
                    rec["test_error"] = ("timed out" if r.timed_out else
                                         f"exit {r.returncode}: {(r.stderr or '')[-800:]}" if r.returncode else
                                         "printed no numbers")
            verdict.update(rec)
            local_stop.set()
            return "Verdict recorded. You are done; stop now."

        vtool = ({
            "type": "function",
            "function": {
                "name": "verdict",
                "description": "Finish your review. Call exactly once.",
                "parameters": {"type": "object", "properties": {
                    "refuted": {"type": "boolean", "description": (
                        "true only if you found an alternative explanation that accounts for the evidence at least "
                        "as well and your own test supports it")},
                    "alternative": {"type": "string", "description": "The alternative explanation, with its numbers."},
                    "test_script": {"type": "string", "description": (
                        "Python 3 that reproduces your test from files in /workspace and prints the numbers "
                        "(re-run by the harness read-only). Required if refuted.")},
                }, "required": ["refuted", "alternative"]},
            },
        }, _verdict)
        task_ctx = task.prompt()
        if len(task_ctx) > 8000:
            task_ctx = task_ctx[:8000] + "\n... (task description truncated)"
        sk_prompt = "\n".join([
            "=== SKEPTIC REVIEW ===",
            "You are an independent skeptic on a research team. A teammate wants to add the finding below to the "
            "team's verified ledger. Their evidence script already ran and printed the output shown, so the NUMBERS "
            "reproduce. Your job is to check whether the CLAIM follows from them.",
            "Look for a simpler or different explanation of the same evidence: a confounder or another variable that "
            "moves with the one blamed, a change in mix or selection (e.g. different composition of the data being "
            "compared), a proxy for some other mechanism, a measurement or logging artifact, noise or too few "
            "samples, or evidence that does not actually test what the claim says.",
            "/workspace is a copy of the teammate's workspace (data, code, saved results). Write and run your own "
            "analysis there. " + (
                "You CAN run live experiments through the task's service, but every run comes out of the team's "
                "shared budget: run only the few that decide between the claim and your alternative. "
                if skeptic_service else
                "You have no access to live experiments or services; use saved data only. ") +
            "Be quick and focused: you have a small budget.",
            "Finish by calling verdict(...) exactly once. Set refuted=true ONLY if your alternative explains the "
            "evidence at least as well AND your test_script supports it (the harness re-runs it). If the claim "
            "survives your checks, set refuted=false and say briefly what you checked.",
            "",
            "Task context (for orientation only; do not work on the task itself):",
            task_ctx,
            "",
            f"Finding posted by {author}:",
            claim,
            "",
            "Evidence script:",
            "```python", script[:8000], "```",
            "",
            "Evidence output:",
            "```", output[:3000], "```",
        ])

        def _sk_hook(_turn: int, _msgs: list[dict[str, Any]]) -> str | None:
            u = tracker.agent_usage.get(sid)
            if stop_ev.is_set() or (u is not None and float(u.weighted_tokens) >= skeptic_max_tokens):
                local_stop.set()
            return None

        res = run_agent_session(
            client=client, tracker=tracker, jail=sj, model=model, reasoning_effort=effort, user_prompt=sk_prompt,
            agent_id=sid, extra_tools=[vtool], before_turn_hook=_sk_hook, stop_event=local_stop,
            grade=False, attach_service=skeptic_service,
        )
        u = tracker.agent_usage.get(sid)
        refuted = bool(verdict.get("refuted_claimed") and verdict.get("test_ok"))
        review = {"sid": sid, "author": author, "claim": claim[:600], "refuted": refuted,
                  "verdict_given": bool(verdict), **verdict,
                  "weighted_tokens": round(float(u.weighted_tokens), 1) if u is not None else 0.0,
                  "turns": res.get("turns"), "stop_reason": res.get("stop_reason")}
        with sk_lock:
            skeptic_reviews.append(review)
        if refuted:
            return False, f"{verdict.get('alternative', '')}\nSkeptic's test output:\n{verdict.get('test_output', '')}"
        if not verdict:
            return True, f"skeptic {sid} gave no verdict"
        if verdict.get("refuted_claimed"):
            return True, f"skeptic {sid}'s refutation failed its own test ({verdict.get('test_error', '')[:200]})"
        return True, f"survived skeptic {sid}"

    ledger = FindingsLedger(ledger_dir, timeout_s=evidence_timeout_s, log_path=run_dir / "ledger.jsonl",
                            gate=_skeptic_gate if adversarial_gate else None)
    ws = run_dir / "workspace"
    if ws.exists():
        shutil.rmtree(ws)
    root = GitJail(ws, extra_ro_binds=[(ledger_dir, LEDGER_MOUNT)])
    root.init_repo(task.starter_files())
    tracker.attach_task_service(root, "root")
    tracker.checkpoint_and_grade("init", root, "init", force=True)
    base_sha = root.head_commit()

    agents_root = run_dir / "agents"
    agents_root.mkdir(exist_ok=True)
    agents: list[dict[str, Any]] = []
    for i in range(1, n_agents + 1):
        aid = f"a{i}"
        j = root.clone_to(agents_root / aid, branch=aid)  # inherits the read-only /ledger bind
        j.author_name = aid
        j._host_git("config", "user.name", aid, check=False)
        tracker.attach_task_service(j, aid)
        lens = lenses[i - 1]
        repeat = sum(1 for k in range(i - 1) if lenses[k][0] == lens[0])
        agents.append({"aid": aid, "idx": i, "jail": j, "lens": lens, "repeat": repeat, "injections": 0,
                       "res": None, "public": -1.0})
    agent_ids = [a["aid"] for a in agents]

    stop_ev = threading.Event()
    agent_budget = token_budget * (1.0 - synth_reserve_frac) if token_budget else None

    def _wtok() -> float:
        with tracker._lock:
            return float(tracker.usage.weighted_tokens)

    def _run_agent(rec: dict[str, Any]) -> dict[str, Any]:
        aid, j = rec["aid"], rec["jail"]
        if stop_ev.is_set() or (agent_budget is not None and _wtok() >= agent_budget):
            stop_ev.set()
            return {"agent_id": aid, "turns": 0, "stop_reason": "budget_skipped", "final_text": ""}
        known = ledger.deliver_all(aid, "prompt")
        prompt = _ledger_agent_prompt(
            task, aid, rec["idx"], n_agents, rec["lens"], rec["repeat"], evidence_timeout_s,
            _ledger_status(tracker, ledger, agent_ids, token_budget) if known else "",
            FindingsLedger.render_compact(known))

        def _hook(turn: int, _msgs: list[dict[str, Any]]) -> str | None:
            if agent_budget is not None and _wtok() >= agent_budget:
                stop_ev.set()
                return None
            new = ledger.pop_new(aid)
            parts = []
            if new:
                parts.append("[ledger] New verified findings from teammates (build on them; do not re-measure them):\n"
                             + FindingsLedger.render_compact(new))
            if new or (turn > 0 and status_every > 0 and turn % status_every == 0):
                parts.append(_ledger_status(tracker, ledger, agent_ids, token_budget))
            if not parts:
                return None
            rec["injections"] += 1
            return "\n\n".join(parts)

        return run_agent_session(
            client=client, tracker=tracker, jail=j, model=model, reasoning_effort=effort, user_prompt=prompt,
            agent_id=aid, extra_tools=ledger.make_tools(aid, rec["lens"][0], j), before_turn_hook=_hook,
            stop_event=stop_ev,
        )

    if parallel and n_agents > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_agents) as pool:
            futs = [pool.submit(_run_agent, rec) for rec in agents]
            for rec, fut in zip(agents, futs):
                rec["res"] = fut.result()
    else:
        for rec in agents:
            rec["res"] = _run_agent(rec)

    for rec in agents:
        j = rec["jail"]
        j.snapshot_commit(f"swarm_ledger({rec['aid']}): end")
        rec["public"] = pick_public(j)
        j.snapshot_commit(f"swarm_ledger({rec['aid']}): post-eval")
    best = max(agents, key=lambda r: (r["public"], -r["idx"]))

    stops = [str(r["res"].get("stop_reason", "")) for r in agents]
    spend = next((s for s in stops if "spend_limit" in s), None)
    synth: dict[str, Any] = {"ran": False, "skipped": None, "base_agent": best["aid"], "base_public": best["public"]}
    synth_jail: GitJail | None = None
    if not synthesize:
        synth["skipped"] = "disabled"
    elif spend:
        synth["skipped"] = "spend_limit"
    elif token_budget and _wtok() >= token_budget:
        synth["skipped"] = "budget_exhausted"
    else:
        synth_jail = best["jail"].clone_to(run_dir / "synth", branch="synth")  # inherits /ledger
        synth_jail.author_name = "synth"
        synth_jail._host_git("config", "user.name", "synth", check=False)
        for rec in agents:
            synth_jail.extra_ro_binds.append((rec["jail"].workspace_dir, f"{PEERS_MOUNT}/{rec['aid']}"))
        tracker.attach_task_service(synth_jail, "synth")
        lines = []
        for rec in agents:
            files = _diff_numstat(rec["jail"], base_sha, rec["jail"].head_commit())[1]
            note = str(rec["res"].get("final_text") or "").strip()[:600]
            lines.append(f"- {rec['aid']} ({rec['lens'][1]}): public score {rec['public']:.2f}; files changed: "
                         f"{', '.join(files[:12]) or 'none'}; closing notes: {note!r}")
        known = ledger.deliver_all("synth", "prompt")
        led = ledger.render_markdown() if known else "(No findings were posted; compare the workspaces directly.)"
        if len(led) > max_synth_ledger_chars:
            led = led[:max_synth_ledger_chars] + f"\n... (truncated; full ledger at {LEDGER_MOUNT}/FINDINGS.md)"
        synth_prompt = "\n".join([
            task.prompt(),
            "",
            "=== STRUCTURED SWARM: FINAL SYNTHESIS ===",
            f"{n_agents} researchers worked on this task in parallel, each with a different research lens, and posted "
            "findings to a shared ledger. Every ledger finding below was verified by the harness: its evidence "
            "script ran in the poster's workspace and printed the output shown.",
            f"Your /workspace starts as a copy of {best['aid']}'s final version (the best public score among them: "
            f"{best['public']:.2f}). Every researcher's final workspace is mounted read-only at {PEERS_MOUNT}/<id>/ "
            f"(e.g. `diff -r /workspace/<dir> {PEERS_MOUNT}/a2/<dir>`, `git -C {PEERS_MOUNT}/a2 log`), and the "
            f"ledger with every evidence script is at {LEDGER_MOUNT}/.",
            "Your job: integrate ALL verified findings that bear on the solution into this workspace's final "
            "artifact: port the relevant code or logic from teammates' workspaces, reconcile conflicting findings by "
            "measuring, and drop anything that verifiably hurts. Verify with `python3 eval_public.py` after each "
            "integration step and commit working increments; never leave the code broken. When done, stop with a "
            "short summary of which findings you integrated and the verified score.",
            "",
            "Researchers' final states:",
            *lines,
            "",
            f"=== VERIFIED FINDINGS LEDGER ({len(known)} findings) ===",
            led,
        ])
        synth_stop = threading.Event()

        def _synth_hook(_turn: int, _msgs: list[dict[str, Any]]) -> str | None:
            if token_budget and _wtok() >= token_budget:
                synth_stop.set()
            return None

        sres = run_agent_session(
            client=client, tracker=tracker, jail=synth_jail, model=model, reasoning_effort=effort,
            user_prompt=synth_prompt, agent_id="synth",
            extra_tools=ledger.make_tools("synth", "synthesizer", synth_jail, allow_post=False),
            before_turn_hook=_synth_hook, stop_event=synth_stop,
        )
        synth_jail.snapshot_commit("swarm_ledger(synth): end")
        spub = pick_public(synth_jail)
        synth_jail.snapshot_commit("swarm_ledger(synth): post-eval")
        with tracker._lock:
            su = tracker.agent_usage.get("synth")
            s_wtok = round(su.weighted_tokens, 1) if su else 0.0
        synth.update({
            "ran": True, "public_score": spub, "improved": spub > best["public"], "stop_reason": sres["stop_reason"],
            "turns": sres.get("turns", 0), "weighted_tokens": s_wtok,
            "final_text": str(sres.get("final_text") or "")[:1500], "prompt_chars": len(synth_prompt),
        })
        stops.append(str(sres.get("stop_reason", "")))

    # Final artifact: higher PUBLIC score of {synthesizer, best agent}; ties go to the synthesizer.
    if synth_jail is not None and synth["public_score"] >= best["public"]:
        win_name, win_jail, win_pub = "synth", synth_jail, synth["public_score"]
    else:
        win_name, win_jail, win_pub = best["aid"], best["jail"], best["public"]
    root._host_git("fetch", "--no-tags", str(win_jail.workspace_dir), "+HEAD:refs/heads/ledger_selected",
                   check=False)
    root._host_git("reset", "--hard", "ledger_selected", check=False)
    final_pt = tracker.checkpoint_and_grade("final", root, f"final_selected_{win_name}", force=True)

    touched = {rec["aid"]: set(_diff_numstat(rec["jail"], base_sha, rec["jail"].head_commit())[1]) for rec in agents}
    pairs: dict[str, float | None] = {}
    for x in range(len(agent_ids)):
        for y in range(x + 1, len(agent_ids)):
            a, b = agent_ids[x], agent_ids[y]
            pairs[f"{a}-{b}"] = _jaccard(touched[a], touched[b])
    vals = [v for v in pairs.values() if v is not None]

    with tracker._lock:
        tok = {aid: round(u.weighted_tokens, 1) for aid, u in tracker.agent_usage.items()}
    with ledger._lock:
        posts = [dict(p) for p in ledger.posts]
        seen = {k: list(v) for k, v in ledger.seen.items()}
    agg_stop = next((s for s in stops if "spend_limit" in s or "api_error" in s), "natural")
    extra: dict[str, Any] = {
        "ledger_stop": "budget" if stop_ev.is_set() else "natural",
        "budget": {"token_budget": token_budget, "agent_phase_budget": agent_budget,
                   "weighted_tokens_used": round(_wtok(), 1)},
        "agents": [{
            "agent": rec["aid"], "lens": rec["lens"][0], "weighted_tokens": tok.get(rec["aid"], 0.0),
            "turns": rec["res"].get("turns", 0), "stop_reason": rec["res"].get("stop_reason", ""),
            "public_score": rec["public"],
            "posts": sum(1 for p in posts if p["agent"] == rec["aid"]),
            "accepted": sum(1 for p in posts if p["agent"] == rec["aid"] and p["accepted"]),
            "findings_seen": seen.get(rec["aid"], []), "injections": rec["injections"],
            "files_touched": sorted(touched[rec["aid"]]),
            "final_text": str(rec["res"].get("final_text") or "")[:600],
        } for rec in agents],
        "ledger": {
            "n_posts": len(posts), "n_accepted": sum(1 for p in posts if p["accepted"]),
            "n_rejected": sum(1 for p in posts if not p["accepted"]), "posts": posts,
            "synth_saw": seen.get("synth", []),
            "n_disputed": len(ledger.disputed),
        },
        "skeptic_reviews": skeptic_reviews if adversarial_gate else None,
        "synthesizer": synth,
        "selected": {
            "source": win_name, "public_score": win_pub,
            "hidden_score": round(final_pt.hidden_score, 4) if final_pt else None,
            "best_agent": best["aid"], "best_agent_public": best["public"],
            "note": "chosen by public score only; best_hidden_score is the tracker's oracle max over all workspaces",
        },
        "overlap_jaccard": {
            "files_touched": pairs, "mean_files_touched": round(sum(vals) / len(vals), 4) if vals else None,
        },
        "service_usage": _service_usage(tracker),
    }
    return tracker.save_summary(agg_stop, extra)
