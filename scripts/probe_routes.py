"""Configure per-key InferHub budgets and probe candidate DeepSeek V4.1 Flash 1017 routes."""

from __future__ import annotations

import json
import time
from ttc_autoresearch.inferhub import InferHubClient, InferHubError, new_session_id


def main() -> None:
    client = InferHubClient(hourly_limit_usd=0.60, session_limit_usd=1.50, min_balance_reserve_usd=1.50)
    print(f"Resolved own key: name={client.key_name!r}, id={client.key_id}")
    print("Initial governor status:", json.dumps(client.governor.sync_from_server(force=True), indent=2))

    # Configure tight per-key budgets ONLY on our own key
    model_caps = {
        "ds/deepseek-flash": {
            "maxInputPerMtok": "0.10",
            "maxOutputPerMtok": "0.35",
            "minDiscountPct": "65.0",
            "queueWaitSeconds": 30,
        },
        "mv/deepseek-v4-1-flash-1017": {
            "maxInputPerMtok": "0.06",
            "maxOutputPerMtok": "0.24",
            "minDiscountPct": "80.0",
            "queueWaitSeconds": 30,
        },
        "cmc/deepseek/deepseek-v4.1-flash": {
            "maxInputPerMtok": "0.06",
            "maxOutputPerMtok": "0.24",
            "minDiscountPct": "60.0",
            "queueWaitSeconds": 30,
        },
        "cx/gpt-6-luna": {
            "maxInputPerMtok": "0.03",
            "maxOutputPerMtok": "0.12",
            "minDiscountPct": "75.0",
            "queueWaitSeconds": 30,
        },
        "zai/glm-5.3-flash": {
            "maxInputPerMtok": "0.03",
            "maxOutputPerMtok": "0.10",
            "minDiscountPct": "80.0",
            "queueWaitSeconds": 30,
        },
        "zai/glm-5.4": {
            "maxInputPerMtok": "0.15",
            "maxOutputPerMtok": "0.50",
            "minDiscountPct": "88.0",
            "queueWaitSeconds": 30,
        },
    }
    cap_res = client.configure_key_caps(
        default_min_discount_pct="80.0",
        model_caps=model_caps,
        sticky_wait_seconds=20,
    )
    print("Configured per-key caps:", json.dumps(cap_res, indent=2))

    routes = [
        "ds/deepseek-flash",
        "mv/deepseek-v4-1-flash-1017",
        "cmc/deepseek/deepseek-v4.1-flash",
    ]
    levels = ["none", "low", "high", "max"]

    prompt = (
        "Find the smallest positive integer n such that n^2 + n + 41 is composite and divisible by 43. "
        "Show the final integer clearly."
    )

    print("\n=== PROBE 1: Strict Reasoning Levels across Routes ===")
    for route in routes:
        print(f"\n--- Route: {route} ---")
        for lvl in levels:
            sid = new_session_id()
            try:
                resp = client.chat(
                    route,
                    [{"role": "user", "content": prompt}],
                    reasoning_effort=lvl,
                    strict_reasoning=True,
                    max_tokens=4096,
                    session_id=sid,
                )
                tps = resp.usage.completion_tokens / max(resp.latency_s, 1e-6)
                rc_len = len(resp.reasoning_content or "")
                print(
                    f"  effort={lvl:4s} | dt={resp.latency_s:5.2f}s | tok/s={tps:6.1f} | "
                    f"in={resp.usage.prompt_tokens} (cached={resp.usage.cached_tokens}) | "
                    f"out={resp.usage.completion_tokens} (reas={resp.usage.reasoning_tokens}, rc_chars={rc_len}) | "
                    f"cost=${resp.usage.cost_actual_usd:.6f} (list=${resp.usage.cost_list_usd:.6f}) | "
                    f"ans={resp.content.strip()[:60]!r}"
                )
            except Exception as e:
                print(f"  effort={lvl:4s} | ERROR: {e}")

    print("\n=== PROBE 2: Multi-turn Tool Calling + Reasoning Content + Prompt Cache ===")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "calc_mod",
                "description": "Compute (a * b) % m",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer"},
                        "b": {"type": "integer"},
                        "m": {"type": "integer"},
                    },
                    "required": ["a", "b", "m"],
                },
            },
        }
    ]
    long_sys = "You are a research engineer. Always use calc_mod when asked. " + ("Context padding for cache test. " * 250)
    for route in ["ds/deepseek-flash", "mv/deepseek-v4-1-flash-1017"]:
        print(f"\n--- Tool+Cache Probe: {route} ---")
        sid = new_session_id()
        msgs = [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Use calc_mod to compute (12345 * 67891) % 997, then state the result."},
        ]
        try:
            r1 = client.chat(
                route, msgs, reasoning_effort="low", strict_reasoning=True, tools=tools, session_id=sid, max_tokens=2048
            )
            print(
                f"  turn1: dt={r1.latency_s:.2f}s | in={r1.usage.prompt_tokens} cached={r1.usage.cached_tokens} "
                f"out={r1.usage.completion_tokens} | tool_calls={len(r1.tool_calls)} | rc={bool(r1.reasoning_content)} | cost=${r1.usage.cost_actual_usd:.6f}"
            )
            if r1.tool_calls:
                tc = r1.tool_calls[0]
                asst_msg = {
                    "role": "assistant",
                    "content": r1.content,
                    "tool_calls": r1.tool_calls,
                }
                if r1.reasoning_content is not None:
                    asst_msg["reasoning_content"] = r1.reasoning_content
                msgs.append(asst_msg)
                args = json.loads(tc["function"]["arguments"])
                res_val = (args["a"] * args["b"]) % args["m"]
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": str(res_val)})
                r2 = client.chat(
                    route, msgs, reasoning_effort="low", strict_reasoning=True, tools=tools, session_id=sid, max_tokens=2048
                )
                print(
                    f"  turn2: dt={r2.latency_s:.2f}s | in={r2.usage.prompt_tokens} cached={r2.usage.cached_tokens} "
                    f"out={r2.usage.completion_tokens} | cost=${r2.usage.cost_actual_usd:.6f} | ans={r2.content.strip()[:80]!r}"
                )
        except Exception as e:
            print(f"  ERROR: {e}")

    print("\nFinal governor status:", json.dumps(client.governor.sync_from_server(force=True), indent=2))


if __name__ == "__main__":
    main()
