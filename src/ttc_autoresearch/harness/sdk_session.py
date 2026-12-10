"""Subscription route: run one agent session through the Claude Agent SDK (Claude Code login), with harness parity.

Model ids of the form ``sub/<claude-model>`` (e.g. ``sub/claude-sonnet-5-5``) are routed here by
``run_agent_session``. The SDK runs the model loop; the agent gets NO Claude Code built-in tools (``tools=[]``) and
no settings/CLAUDE.md (``setting_sources=[]``). Its only tools are the harness's own tool schemas (bash, read_file,
... plus method/task extras), exposed as an in-process MCP server whose handlers call the same ``ToolDispatcher`` as
the InferHub path, so every command still runs inside the task's GitJail, never on the host.

Parity with ``run_agent_session``: same system prompt and user prompt; a checkpoint is graded after every mutating
tool call and at session end; ``before_turn_hook`` text (board/ledger notifications, budget notes) is appended to
the next tool result (the SDK owns the message list, so it cannot be injected as a separate user turn);
``continue_nudges`` re-prompt with ``continue_message`` after the model stops; ``stop_event`` and ``max_wall_s`` end the
session at the next tool call. Known differences (prereg addendum 20): Claude Code may compact long contexts
automatically; usage is read from the SDK's per-message usage (actual cost is 0 on the subscription; list cost uses
Anthropic list prices below).
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from ttc_autoresearch.harness import ToolDispatcher
from ttc_autoresearch.inferhub import LLMResponse, TokenUsage
from ttc_autoresearch.jail import GitJail

SUB_PREFIX = "sub/"
MCP_NAME = "ws"
# Anthropic list prices, USD per million tokens: (input, cache read, cache write, output). Official list prices only.
# Claude Code writes 1-hour cache entries (usage.cache_creation.ephemeral_1h_input_tokens), billed at 2x input.
LIST_PRICES = {
    "claude-sonnet-5-5": (3.0, 0.30, 6.0, 15.0),
    "claude-opus-5-5": (5.0, 0.50, 10.0, 25.0),
    "claude-haiku-5-5": (1.0, 0.10, 2.0, 5.0),
}
USAGE_KEYS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
CLI_PATH = os.environ.get("TTC_CLAUDE_CLI", str(Path.home() / ".local/bin/claude"))


def is_subscription_model(model: str) -> bool:
    return model.startswith(SUB_PREFIX)


def _usage_from_sdk(model: str, u: dict[str, Any] | None) -> TokenUsage:
    u = u or {}
    inp = int(u.get("input_tokens") or 0)
    cr = int(u.get("cache_read_input_tokens") or 0)
    cw = int(u.get("cache_creation_input_tokens") or 0)
    out = int(u.get("output_tokens") or 0)
    p_in, p_cr, p_cw, p_out = LIST_PRICES.get(model, (0.0, 0.0, 0.0, 0.0))
    prompt = inp + cr + cw
    return TokenUsage(
        prompt_tokens=prompt, cached_tokens=cr, completion_tokens=out, total_tokens=prompt + out,
        cost_actual_usd=0.0,
        cost_list_usd=(inp * p_in + cr * p_cr + cw * p_cw + out * p_out) / 1e6,
        cost_list_uncached_usd=(prompt * p_in + out * p_out) / 1e6,
    )


def run_agent_session_sdk(
    *,
    tracker: Any,
    jail: GitJail,
    model: str,
    reasoning_effort: str,
    user_prompt: str,
    agent_id: str = "main",
    system_prompt: str,
    extra_tools: list[tuple[dict[str, Any], Callable[[dict[str, Any]], str]]] | None = None,
    before_turn_hook: Callable[[int, list[dict[str, Any]]], str | None] | None = None,
    continue_nudges: int = 0,
    continue_message: str = "Continue.",
    grade_each_mutation: bool = True,
    stop_event: threading.Event | None = None,
    allowed_base_tools: set[str] | None = None,
    max_wall_s: float | None = None,
    grade: bool = True,
    attach_service: bool = True,
    **unsupported: Any,
) -> dict[str, Any]:
    if unsupported.get("initial_messages") is not None:
        raise ValueError("subscription route does not support initial_messages (fork_context)")
    from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient, ResultMessage, TextBlock,
                                  ToolUseBlock, create_sdk_mcp_server, tool)

    cmodel = model[len(SUB_PREFIX):]
    if attach_service:
        tracker.attach_task_service(jail, agent_id)
    dispatcher = ToolDispatcher(jail, allowed_base_tools=allowed_base_tools)
    for schema, fn in (extra_tools or []):
        dispatcher.register(schema, fn)
    task_tools = getattr(tracker.task, "agent_tools", None)
    if callable(task_tools):
        for schema, fn in task_tools(run_id=tracker.run_id, agent_id=agent_id, jail=jail):
            dispatcher.register(schema, fn)

    t0 = time.monotonic()
    lock = threading.Lock()
    st = {"turn": 0, "stop": None, "mutated_since_nudge": False}

    def _should_stop() -> str | None:
        if stop_event is not None and stop_event.is_set():
            return "external_stop"
        if max_wall_s is not None and time.monotonic() - t0 >= max_wall_s:
            return "safety_wall_cap"
        return None

    def _exec(name: str, args: dict[str, Any]) -> str:
        with lock:
            tracker.end_llm()  # the model is idle while a tool runs (grader time is excluded as in the InferHub path)
            try:
                return _exec_locked(name, args)
            finally:
                tracker.begin_llm()

    def _exec_locked(name: str, args: dict[str, Any]) -> str:
        if True:
            stop = _should_stop()
            if stop:
                st["stop"] = stop
                return "[harness] This session has been stopped. Do not call any more tools; reply with a one-line summary."
            out, mutated = dispatcher.execute(name, args)
            tracker.record_tool(agent_id, name, json.dumps(args)[:2000], out)
            if mutated:
                st["mutated_since_nudge"] = True
                if grade and grade_each_mutation and jail.has_uncommitted_changes():
                    tracker.checkpoint_and_grade(agent_id, jail, f"tool_{tracker.tool_calls}")
            if before_turn_hook is not None:
                inj = before_turn_hook(st["turn"], [])
                if inj:
                    out = f"{out}\n\n[harness note]\n{inj}"
            return out

    sdk_tools = []
    for s in dispatcher.schemas:
        fn = s["function"]
        name = fn["name"]

        def _mk(n: str):
            async def _h(args: dict[str, Any]) -> dict[str, Any]:
                out = await asyncio.to_thread(_exec, n, args)
                return {"content": [{"type": "text", "text": out}]}
            return _h

        sdk_tools.append(tool(name, fn.get("description", ""), fn.get("parameters") or {"type": "object"})(_mk(name)))
    server = create_sdk_mcp_server(MCP_NAME, tools=sdk_tools)

    first_hint = before_turn_hook(0, []) if before_turn_hook is not None else None
    prompt0 = user_prompt + (f"\n\n{first_hint}" if first_hint else "")
    seen_msg_ids: set[str] = set()
    result: dict[str, Any] = {"stop_reason": "natural", "final_text": "", "nudges_used": 0}
    scratch_cwd = Path(tempfile.mkdtemp(prefix="ttc_sdk_cwd_"))

    async def _drive() -> None:
        opts = ClaudeAgentOptions(
            tools=[], allowed_tools=[f"mcp__{MCP_NAME}__{s['function']['name']}" for s in dispatcher.schemas],
            mcp_servers={MCP_NAME: server}, strict_mcp_config=True, setting_sources=[], system_prompt=system_prompt,
            model=cmodel, effort=(reasoning_effort if reasoning_effort in ("low", "medium", "high", "xhigh", "max")
                                  else None),
            permission_mode="default", cwd=str(scratch_cwd), cli_path=CLI_PATH,
            env={"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"},
        )
        async with ClaudeSDKClient(options=opts) as client:
            prompt = prompt0
            while True:
                await client.query(prompt)
                t_call = time.monotonic()
                cur: dict[str, Any] = {}  # one API call = all AssistantMessages sharing a message_id
                recorded: dict[str, int] = {}  # usage recorded so far in this query, reconciled at its ResultMessage

                def _flush() -> None:
                    nonlocal t_call
                    if not cur:
                        return
                    st["turn"] += 1
                    now = time.monotonic()
                    for k in USAGE_KEYS:
                        recorded[k] = recorded.get(k, 0) + int(cur["usage"].get(k) or 0)
                    tracker.record_llm(agent_id, LLMResponse(
                        content="\n".join(cur["texts"]), reasoning_content=None,
                        tool_calls=[{}] * cur["n_tools"], finish_reason=cur["stop"],
                        usage=_usage_from_sdk(cmodel, cur["usage"]), latency_s=now - t_call,
                        model_requested=cmodel, model_returned=cur["model"]), tag="agent_turn")
                    t_call = now
                    cur.clear()

                async for msg in client.receive_response():
                    if isinstance(msg, AssistantMessage):
                        mid = msg.message_id or f"anon{len(seen_msg_ids)}"
                        if cur and cur["mid"] != mid:
                            _flush()
                        if not cur:
                            seen_msg_ids.add(mid)
                            cur.update(mid=mid, texts=[], n_tools=0, usage={}, stop=None, model=msg.model)
                        texts = [b.text for b in msg.content if isinstance(b, TextBlock)]
                        cur["texts"] += texts
                        cur["n_tools"] += sum(isinstance(b, ToolUseBlock) for b in msg.content)
                        for k, v in (msg.usage or {}).items():  # streamed usage grows; keep the largest value per field
                            if isinstance(v, (int, float)):
                                cur["usage"][k] = max(v, cur["usage"].get(k, 0))
                        cur["stop"] = msg.stop_reason or cur["stop"]
                        if texts:
                            result["final_text"] = "\n".join(texts)
                        if msg.error:
                            result["stop_reason"] = f"api_error: {msg.error}"
                    elif isinstance(msg, ResultMessage):
                        _flush()
                        result["sdk_usage"] = msg.usage
                        # Per-message usage is a stream-start snapshot (output_tokens ~ a few); the ResultMessage
                        # carries the query's true totals, so book the difference as one adjustment record.
                        delta = {k: max(0, int((msg.usage or {}).get(k) or 0) - recorded.get(k, 0)) for k in USAGE_KEYS}
                        if any(delta.values()):
                            tracker.record_llm(agent_id, LLMResponse(
                                content="", reasoning_content=None, tool_calls=[], finish_reason="usage_adjust",
                                usage=_usage_from_sdk(cmodel, delta), latency_s=0.0, model_requested=cmodel,
                                model_returned=None), tag="sdk_usage_adjust")
                        if msg.is_error and not result["stop_reason"].startswith("api_error"):
                            result["stop_reason"] = (f"api_error: {msg.subtype} {msg.api_error_status or ''} "
                                                     f"{'; '.join(map(str, msg.errors or []))[:300]}")
                        elif msg.result:
                            result["final_text"] = msg.result
                if st["stop"] or result["stop_reason"] != "natural":
                    break
                if grade:
                    tracker.checkpoint_and_grade(agent_id, jail, f"turn_{st['turn']}_done")
                if result["nudges_used"] >= continue_nudges:
                    break
                if result["nudges_used"] > 0 and not st["mutated_since_nudge"]:
                    result["stop_reason"] = "natural_declined_continue"
                    break
                result["nudges_used"] += 1
                st["mutated_since_nudge"] = False
                prompt = continue_message

    tracker.begin_llm()
    try:
        asyncio.run(_drive())
    except Exception as e:  # CLI/process failures are infrastructure errors (addendum 19d): excluded and rerun
        result["stop_reason"] = f"api_error: {type(e).__name__}: {str(e)[:300]}"
    finally:
        tracker.end_llm()
    if st["stop"]:
        result["stop_reason"] = st["stop"]
    with (tracker.run_dir / "sdk_usage.jsonl").open("a") as f:  # audit: SDK's own per-query totals vs our per-call sum
        f.write(json.dumps({"agent_id": agent_id, "last_query_usage": result.get("sdk_usage"),
                            "stop_reason": result["stop_reason"]}, default=str) + "\n")
    if grade:
        tracker.checkpoint_and_grade(agent_id, jail, "session_end", force=True)
    return {
        "agent_id": agent_id, "turns": st["turn"], "nudges_used": result["nudges_used"],
        "stop_reason": result["stop_reason"], "final_text": result["final_text"][:4000],
        "head_commit": jail.head_commit(),
    }
