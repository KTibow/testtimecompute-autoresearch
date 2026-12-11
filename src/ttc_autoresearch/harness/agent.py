"""Core agent loop with natural stopping (NO turn caps!), continuous hidden+public curve scoring, and git snapshots."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.harness import ToolDispatcher
from ttc_autoresearch.inferhub import InferHubClient, LLMResponse, SpendLimitExceeded, TokenUsage, new_session_id, governor_pause_overlap
from ttc_autoresearch.jail import GitJail
from ttc_autoresearch.services import HostService, start_task_service


@dataclass
class CurvePoint:
    seq: int
    agent_id: str
    event: str
    wall_time_s: float          # Active agent time (host grading overhead excluded!)
    raw_wall_time_s: float      # Raw elapsed wall time
    commit_sha: str
    public_score: float
    hidden_score: float
    best_public_so_far: float
    best_hidden_so_far: float
    valid: bool
    summary: str
    usage: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "agent_id": self.agent_id,
            "event": self.event,
            "wall_time_s": round(self.wall_time_s, 3),
            "raw_wall_time_s": round(self.raw_wall_time_s, 3),
            "commit_sha": self.commit_sha,
            "public_score": round(self.public_score, 4),
            "hidden_score": round(self.hidden_score, 4),
            "best_public_so_far": round(self.best_public_so_far, 4),
            "best_hidden_so_far": round(self.best_hidden_so_far, 4),
            "valid": self.valid,
            "summary": self.summary,
            "usage": self.usage,
        }


class RunTracker:
    """Thread-safe shared metrics, continuous curve recorder, and JSONL logger for an entire experiment run."""

    def __init__(
        self,
        run_id: str,
        task: ResearchTask,
        model: str,
        method: str,
        config: dict[str, Any],
        run_dir: Path,
    ):
        self.run_id = run_id
        self.task = task
        self.model = model
        self.method = method
        self.config = config
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._grade_lock = threading.Lock()
        self._t0 = time.monotonic()
        self._grader_overhead_s = 0.0
        self._in_flight_llm = 0
        self._in_flight_grade = 0
        self._idle_grade_start: float | None = None
        self.usage = TokenUsage()
        self.agent_usage: dict[str, TokenUsage] = {}
        self.llm_calls = 0
        self.tool_calls = 0
        self.curve: list[CurvePoint] = []
        self.best_public = -1e9
        self.best_hidden = -1e9
        self.best_commit_sha = ""
        self.best_agent_id = ""
        self._last_graded_sha: dict[str, str] = {}
        self.events_path = self.run_dir / "events.jsonl"
        self.transcript_path = self.run_dir / "transcript.jsonl"
        self._svc_lock = threading.Lock()
        self._services: list[HostService] = []

    def attach_task_service(self, jail: GitJail, agent_id: str) -> None:
        """Opt-in host-side task service (task.make_service): start one agent-purpose instance for this jail unless it
        already has one. Clones never inherit a service, so every workspace gets its own instance; all of them stop
        in close_services() (called by save_summary). No-op for tasks without make_service."""
        if not callable(getattr(self.task, "make_service", None)) or jail.service_dir is not None:
            return
        with self._svc_lock:
            if jail.service_dir is not None:
                return
            svc = start_task_service(self.task, purpose="agent", agent_id=agent_id, run_dir=self.run_dir)
            if svc is None:
                return
            self._services.append(svc)
            jail.attach_service(svc.host_dir)  # type: ignore[arg-type]

    def close_services(self) -> None:
        with self._svc_lock:
            svcs, self._services = self._services, []
        for svc in svcs:
            try:
                svc.stop()
                with (self.run_dir / "services.jsonl").open("a") as f:
                    f.write(json.dumps(svc.stats(), default=str) + "\n")
            except Exception:
                pass

    def _update_idle_grade_locked(self, now: float) -> None:
        """Track exact union wall-clock intervals when grading is active AND no LLM call is in flight."""
        is_idle_grading = (self._in_flight_grade > 0) and (self._in_flight_llm == 0)
        if is_idle_grading and self._idle_grade_start is None:
            self._idle_grade_start = now
        elif not is_idle_grading and self._idle_grade_start is not None:
            self._grader_overhead_s += max(0.0, now - self._idle_grade_start)
            self._idle_grade_start = None

    def begin_llm(self) -> None:
        with self._lock:
            now = time.monotonic()
            self._in_flight_llm += 1
            self._update_idle_grade_locked(now)

    def end_llm(self) -> None:
        with self._lock:
            now = time.monotonic()
            self._in_flight_llm = max(0, self._in_flight_llm - 1)
            self._update_idle_grade_locked(now)

    def active_wall_time_s(self) -> float:
        """Wall time minus grading overhead and minus spend-governor pauses (balance reserve / hourly cap), which hold
        every model call and would otherwise inflate time-based comparisons."""
        with self._lock:
            now = time.monotonic()
            extra = (now - self._idle_grade_start) if self._idle_grade_start is not None else 0.0
            paused = governor_pause_overlap(self._t0, now)
            return max(0.0, (now - self._t0) - (self._grader_overhead_s + extra) - paused)

    def raw_wall_time_s(self) -> float:
        return max(0.0, time.monotonic() - self._t0)

    def record_llm(self, agent_id: str, resp: LLMResponse, tag: str = "agent") -> None:
        with self._lock:
            self.usage.add(resp.usage)
            if agent_id not in self.agent_usage:
                self.agent_usage[agent_id] = TokenUsage()
            self.agent_usage[agent_id].add(resp.usage)
            self.llm_calls += 1
            rec = {
                "type": "llm",
                "t": round(max(0.0, (time.monotonic() - self._t0) - self._grader_overhead_s), 3),
                "agent_id": agent_id,
                "tag": tag,
                "latency_s": round(resp.latency_s, 3),
                "finish_reason": resp.finish_reason,
                "n_tool_calls": len(resp.tool_calls),
                "content_preview": (resp.content or "")[:300],
                "reasoning_chars": len(resp.reasoning_content or ""),
                "usage": resp.usage.to_dict(),
                "cum_usage": self.usage.to_dict(),
            }
            with self.transcript_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def record_tool(self, agent_id: str, tool_name: str, args_preview: str, out_preview: str) -> None:
        with self._lock:
            self.tool_calls += 1
            rec = {
                "type": "tool",
                "t": round(max(0.0, (time.monotonic() - self._t0) - self._grader_overhead_s), 3),
                "agent_id": agent_id,
                "tool": tool_name,
                "args": args_preview[:400],
                "out": out_preview[:400],
            }
            with self.transcript_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def checkpoint_and_grade(
        self,
        agent_id: str,
        jail: GitJail,
        event: str,
        *,
        force: bool = False,
    ) -> CurvePoint | None:
        """Commit any uncommitted workspace changes and grade on public + hidden suites."""
        sha = jail.snapshot_commit(f"checkpoint({agent_id}): {event}")
        with self._lock:
            if not force and self._last_graded_sha.get(agent_id) == sha and self.curve:
                return None
            self._last_graded_sha[agent_id] = sha

        with self._lock:
            now = time.monotonic()
            self._in_flight_grade += 1
            self._update_idle_grade_locked(now)
        try:
            with self._grade_lock:
                ev: EvalResult = self.task.grade(jail, include_hidden=True)
        finally:
            with self._lock:
                now = time.monotonic()
                self._in_flight_grade = max(0, self._in_flight_grade - 1)
                self._update_idle_grade_locked(now)

        with self._lock:
            now = time.monotonic()
            extra = (now - self._idle_grade_start) if self._idle_grade_start is not None else 0.0
            raw_t = max(0.0, now - self._t0)
            act_t = max(0.0, raw_t - (self._grader_overhead_s + extra))
            if ev.public_score > self.best_public:
                self.best_public = ev.public_score
            if ev.hidden_score > self.best_hidden:
                self.best_hidden = ev.hidden_score
                self.best_commit_sha = sha
                self.best_agent_id = agent_id

            pt = CurvePoint(
                seq=len(self.curve),
                agent_id=agent_id,
                event=event,
                wall_time_s=act_t,
                raw_wall_time_s=raw_t,
                commit_sha=sha,
                public_score=ev.public_score,
                hidden_score=ev.hidden_score,
                best_public_so_far=max(0.0, self.best_public),
                best_hidden_so_far=max(0.0, self.best_hidden),
                valid=ev.valid,
                summary=ev.summary,
                usage=self.usage.to_dict(),
            )
            self.curve.append(pt)
            with self.events_path.open("a") as f:
                f.write(json.dumps(pt.to_dict()) + "\n")
            # Per-item grade details (portfolio tasks need them for item-level variance analysis)
            with (self.run_dir / "grades.jsonl").open("a") as f:
                f.write(json.dumps({"seq": pt.seq, "agent_id": agent_id, "commit_sha": sha,
                                    "hidden_score": ev.hidden_score, "details": ev.details}, default=str) + "\n")
            return pt

    def save_summary(self, stop_reason: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        self.close_services()
        final_pt = self.curve[-1].to_dict() if self.curve else None
        summary = {
            "run_id": self.run_id,
            "task": self.task.name,
            "decomposability": self.task.decomposability,
            "model": self.model,
            "method": self.method,
            "config": self.config,
            "stop_reason": stop_reason,
            "wall_time_s": round(self.active_wall_time_s(), 3),
            "raw_wall_time_s": round(self.raw_wall_time_s(), 3),
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "usage": self.usage.to_dict(),
            "best_public_score": round(max(0.0, self.best_public), 4),
            "best_hidden_score": round(max(0.0, self.best_hidden), 4),
            "final_public_score": final_pt["public_score"] if final_pt else 0.0,
            "final_hidden_score": final_pt["hidden_score"] if final_pt else 0.0,
            "best_commit_sha": self.best_commit_sha,
            "best_agent_id": self.best_agent_id,
            "n_curve_points": len(self.curve),
            "curve": [p.to_dict() for p in self.curve],
            "extra": extra or {},
        }
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary


PROVIDER_ERROR_RETRIES = 3  # extra attempts when a provider answers with finish_reason "error" or garbled markup
# Tool-call / reasoning markup that leaked into a final text message means the provider's output parser failed
# (e.g. GLM on cb/: "<tool_call>(err.whether).exists.alloc..."), not that the agent chose to stop (addendum 21b).
GARBLE_MARKERS = ("<tool_call", "</think>", "</arg_value>", "<arg_key>", "<|")


def provider_garbled(content: str | None, finish_reason: str | None, has_tool_calls: bool) -> bool:
    if has_tool_calls:
        return False
    return finish_reason == "error" or any(m in (content or "") for m in GARBLE_MARKERS)


SYSTEM_PROMPT_BASE = (
    "You are an autonomous research engineer working inside an offline git repository at `/workspace`.\n"
    "Work methodically: inspect the files, run `python3 eval_public.py` to understand the baseline, design and "
    "implement a strong, general solution, verify correctness and performance, and commit clean milestones with git.\n"
    "When you have built and verified a solid solution and further tweaks yield diminishing returns, stop calling tools "
    "and write a concise final technical summary of your approach and verified score."
)


def run_agent_session(
    *,
    client: InferHubClient,
    tracker: RunTracker,
    jail: GitJail,
    model: str,
    reasoning_effort: str,
    user_prompt: str,
    agent_id: str = "main",
    system_prompt: str = SYSTEM_PROMPT_BASE,
    extra_tools: list[tuple[dict[str, Any], Callable[[dict[str, Any]], str]]] | None = None,
    before_turn_hook: Callable[[int, list[dict[str, Any]]], str | None] | None = None,
    continue_nudges: int = 0,
    continue_message: str = "Continue.",
    grade_each_mutation: bool = True,
    stop_event: threading.Event | None = None,
    initial_messages: list[dict[str, Any]] | None = None,
    messages_out: list[dict[str, Any]] | None = None,
    allowed_base_tools: set[str] | None = None,
    max_wall_s: float | None = None,
    max_context_tokens: int | None = None,
    context_warn_frac: float = 0.8,
    grade: bool = True,
    attach_service: bool = True,
) -> dict[str, Any]:
    """Run a single agent conversation naturally until it stops calling tools (NO turn caps!).

    `max_context_tokens` (default None = off, so existing methods are unchanged) caps one session's context: once the
    last call's prompt_tokens reaches `context_warn_frac` of the cap the agent gets ONE wrap-up note, and once it
    exceeds the cap the session stops cleanly (after its tool calls ran) with stop_reason "context_cap".

    `grade=False` runs an UNGRADED helper session (e.g. a ledger skeptic): no checkpoint is graded or added to the run's
    curve, so a helper's workspace can never be selected as the run's artifact. `attach_service=False` keeps the task
    service (and any shared probe budget) away from the session's jail. Both default to the old behaviour.
    """
    from ttc_autoresearch.harness.sdk_session import is_subscription_model, run_agent_session_sdk
    if is_subscription_model(model):  # Claude subscription via the Agent SDK (prereg addendum 20); tools stay in the jail
        if initial_messages is not None or max_context_tokens is not None:
            raise ValueError("subscription route supports neither initial_messages nor max_context_tokens")
        res = run_agent_session_sdk(
            tracker=tracker, jail=jail, model=model, reasoning_effort=reasoning_effort, user_prompt=user_prompt,
            agent_id=agent_id, system_prompt=system_prompt, extra_tools=extra_tools, before_turn_hook=before_turn_hook,
            continue_nudges=continue_nudges, continue_message=continue_message,
            grade_each_mutation=grade_each_mutation, stop_event=stop_event, allowed_base_tools=allowed_base_tools,
            max_wall_s=max_wall_s, grade=grade, attach_service=attach_service)
        if messages_out is not None:
            messages_out.clear()
        return res
    if attach_service:
        tracker.attach_task_service(jail, agent_id)  # idempotent; methods normally attach when creating the jail
    dispatcher = ToolDispatcher(jail, allowed_base_tools=allowed_base_tools)
    for schema, fn in (extra_tools or []):
        dispatcher.register(schema, fn)
    # Task-defined host-side tools (e.g. a metered simulator that must stay outside the jail). The task keys any
    # per-run state by run_id, since one task object serves all runs in a process.
    task_tools = getattr(tracker.task, "agent_tools", None)
    if callable(task_tools):
        for schema, fn in task_tools(run_id=tracker.run_id, agent_id=agent_id, jail=jail):
            dispatcher.register(schema, fn)
    sess_t0 = time.monotonic()

    session_id = new_session_id()
    if initial_messages is not None:
        messages: list[dict[str, Any]] = [dict(m) for m in initial_messages]
        if user_prompt:
            messages.append({"role": "user", "content": user_prompt})
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    turn = 0
    nudges_used = 0
    mutated_since_nudge = False
    consecutive_empty_after_nudge = 0
    recent_tool_sigs: list[str] = []
    stop_reason = "natural"
    final_text = ""
    last_prompt_tokens = 0
    context_warned = False

    while True:
        if stop_event is not None and stop_event.is_set():
            stop_reason = "external_stop"
            break
        if max_wall_s is not None and (time.monotonic() - sess_t0) >= max_wall_s:
            stop_reason = "safety_wall_cap"
            break
        if max_context_tokens is not None:
            if last_prompt_tokens > max_context_tokens:
                stop_reason = "context_cap"
                break
            if not context_warned and last_prompt_tokens >= context_warn_frac * max_context_tokens:
                context_warned = True
                messages.append({
                    "role": "user",
                    "content": (
                        f"[harness] This session's context budget is nearly used up ({last_prompt_tokens} of "
                        f"{max_context_tokens} tokens); it will end soon. Finish the change you are on, make sure the "
                        "code runs and `python3 eval_public.py` does not regress, make sure every deliverable the task asks for "
                        "is written and valid (for example FINDINGS.json, if the task asks for one), commit, and stop "
                        "with a short summary (what you changed, the verified score, what to try next)."
                    ),
                })

        # Optional hook (e.g., inject unread message-board notifications in swarms!)
        if before_turn_hook is not None:
            injected = before_turn_hook(turn, messages)
            if injected:
                messages.append({"role": "user", "content": injected})

        tracker.begin_llm()
        try:
            # A provider-side failure can arrive as a normal response with finish_reason "error" (e.g. GLM on cb/
            # returned "</think></arg_value>"). Never treat that as the agent choosing to stop: retry the same call,
            # and if it persists end the session as an infrastructure error (prereg addendum 21a).
            for _attempt in range(PROVIDER_ERROR_RETRIES + 1):
                resp = client.chat(
                    model,
                    messages,
                    reasoning_effort=reasoning_effort,
                    strict_reasoning=True,
                    tools=dispatcher.schemas,
                    max_tokens=65536,
                    max_retries=10,
                    session_id=session_id,
                )
                if not provider_garbled(resp.content, resp.finish_reason, bool(resp.tool_calls)):
                    break
                tracker.record_llm(agent_id, resp, tag="provider_error")
        except SpendLimitExceeded as e:
            stop_reason = f"spend_limit: {e}"
            break
        except Exception as e:
            stop_reason = f"api_error: {type(e).__name__}: {e}"
            break
        finally:
            tracker.end_llm()
        if provider_garbled(resp.content, resp.finish_reason, bool(resp.tool_calls)):
            stop_reason = (f"api_error: provider returned finish_reason=error or garbled markup "
                           f"{PROVIDER_ERROR_RETRIES + 1} times (last content {str(resp.content)[:80]!r})")
            break

        tracker.record_llm(agent_id, resp, tag="agent_turn")
        turn += 1
        last_prompt_tokens = int(resp.usage.prompt_tokens or 0)

        # Build assistant message faithfully preserving reasoning_content for DeepSeek V4.1 Flash 1017!
        # CRITICAL: On ds/deepseek-flash, omitting reasoning_content on Turn 0 disables thinking for all later turns;
        # always send "" when reasoning_effort != "none" and resp.reasoning_content is None.
        asst_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
        if resp.reasoning_content is not None:
            asst_msg["reasoning_content"] = resp.reasoning_content
        elif reasoning_effort and reasoning_effort != "none" and "deepseek" in model.lower():
            asst_msg["reasoning_content"] = ""
        if resp.tool_calls:
            asst_msg["tool_calls"] = resp.tool_calls
        messages.append(asst_msg)

        if not resp.tool_calls:
            # Never confuse output-length truncation with the agent naturally saying it's done!
            if resp.finish_reason == "length":
                messages.append({
                    "role": "user",
                    "content": (
                        "Your last turn hit the single-turn output token limit before invoking a tool. "
                        "Continue directly by calling a tool to write/test code incrementally."
                    ),
                })
                continue
            final_text = resp.content or ""
            # Grade final state of this segment
            if grade:
                tracker.checkpoint_and_grade(agent_id, jail, f"turn_{turn}_done")
            if nudges_used < continue_nudges:
                # Track whether agent did zero work since the last nudge
                if nudges_used > 0 and not mutated_since_nudge:
                    consecutive_empty_after_nudge += 1
                    if consecutive_empty_after_nudge >= 2:
                        stop_reason = "natural_declined_continue"
                        break
                else:
                    consecutive_empty_after_nudge = 0
                nudges_used += 1
                mutated_since_nudge = False
                messages.append({"role": "user", "content": continue_message})
                continue
            stop_reason = "natural"
            break

        # Execute tool calls
        mutated_this_turn = False
        turn_sigs = []
        for tc in resp.tool_calls:
            fn = tc.get("function") or {}
            tname = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            out, mutated = dispatcher.execute(tname, raw_args)
            if mutated:
                mutated_this_turn = True
                mutated_since_nudge = True
            tracker.record_tool(agent_id, tname, str(raw_args), out)
            turn_sigs.append(f"{tname}:{str(raw_args)[:160]}->{out[:120]}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": out,
            })

        # Continuous scoring whenever workspace actually changed!
        if grade and grade_each_mutation and mutated_this_turn and jail.has_uncommitted_changes():
            tracker.checkpoint_and_grade(agent_id, jail, f"turn_{turn}")

        # Pathological infinite identical-loop detector (NEVER triggers on normal work)
        sig = "|".join(turn_sigs)
        recent_tool_sigs.append(sig)
        if len(recent_tool_sigs) > 12:
            recent_tool_sigs.pop(0)
        if len(recent_tool_sigs) == 12 and len(set(recent_tool_sigs)) == 1:
            stop_reason = "degenerate_identical_loop"
            break

    # Ensure final workspace state is graded & committed
    if grade:
        tracker.checkpoint_and_grade(agent_id, jail, "session_end", force=True)
    if messages_out is not None:
        messages_out.clear()
        messages_out.extend(messages)
    return {
        "agent_id": agent_id,
        "turns": turn,
        "nudges_used": nudges_used,
        "stop_reason": stop_reason,
        "final_text": final_text[:4000],
        "head_commit": jail.head_commit(),
    }
