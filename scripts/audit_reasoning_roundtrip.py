"""Fast parallel audit of which InferHub routes preserve vs strip reasoning_content across tool turns."""

from __future__ import annotations

import concurrent.futures
import json
import re
from ttc_autoresearch.inferhub import InferHubClient, new_session_id


def test_route(client: InferHubClient, route: str, effort: str | None) -> dict:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Returns pong.",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                    "required": ["x"],
                },
            },
        }
    ]
    sid = new_session_id()
    p1 = (
        "Step 1: In your private reasoning ONLY, choose a random 6-digit integer (write CODE=XXXXXX in your reasoning, "
        "do NOT put it in visible text or in the tool arguments), then call ping(x='go'). "
        "Step 2 (after ping returns): reveal that exact 6-digit integer to the user."
    )
    msgs = [{"role": "user", "content": p1}]
    kwargs = {"tools": tools, "session_id": sid, "max_tokens": 1000, "stream": True, "max_retries": 2}
    if effort is not None:
        kwargs["reasoning_effort"] = effort
        kwargs["strict_reasoning"] = True

    try:
        r1 = client.chat(route, msgs, **kwargs)
    except Exception as e:
        return {"route": route, "effort": effort, "status": f"T1_ERR: {str(e)[:100]}"}

    rc1 = r1.reasoning_content or ""
    vis1 = r1.content or ""
    tc_args = json.dumps(r1.tool_calls)
    codes_in_rc = re.findall(r"\b\d{6}\b", rc1)
    leaked = set(re.findall(r"\b\d{6}\b", vis1 + " " + tc_args))
    secret_codes = [x for x in codes_in_rc if x not in leaked]

    if not r1.tool_calls:
        return {"route": route, "effort": effort, "status": "NO_TOOL_CALL", "t1_reas": r1.usage.reasoning_tokens, "rc_chars": len(rc1)}

    asst: dict = {
        "role": "assistant",
        "content": r1.content or "",
        "tool_calls": r1.tool_calls,
    }
    if rc1:
        asst["reasoning_content"] = rc1
        asst["reasoning"] = rc1

    msgs.append(asst)
    msgs.append({
        "role": "tool",
        "tool_call_id": r1.tool_calls[0]["id"],
        "content": "pong",
    })
    try:
        r2 = client.chat(route, msgs, **kwargs)
    except Exception as e:
        return {"route": route, "effort": effort, "status": f"T2_ERR: {str(e)[:100]}", "t1_reas": r1.usage.reasoning_tokens, "rc_chars": len(rc1)}

    delta_in = r2.usage.prompt_tokens - r1.usage.prompt_tokens
    ans2 = (r2.content or "") + " " + (r2.reasoning_content or "")
    recalled = any(c in ans2 for c in secret_codes) if secret_codes else None
    est_rc_tok = len(rc1) // 4
    tokens_preserved = (delta_in >= est_rc_tok + 25) if len(rc1) >= 40 else None

    return {
        "route": route,
        "effort": effort,
        "status": "OK",
        "t1_in": r1.usage.prompt_tokens,
        "t1_reas": r1.usage.reasoning_tokens,
        "rc_chars": len(rc1),
        "t2_in": r2.usage.prompt_tokens,
        "delta_in": delta_in,
        "secret_codes": secret_codes[:2],
        "recalled_secret": recalled,
        "tokens_preserved": tokens_preserved,
        "t2_ans": (r2.content or "").strip().replace("\n", " ")[:90],
        "cost_usd": round(r1.usage.cost_actual_usd + r2.usage.cost_actual_usd, 6),
    }


def main() -> None:
    client = InferHubClient(hourly_limit_usd=2.0, session_limit_usd=4.0, min_balance_reserve_usd=5.0)
    targets: list[tuple[str, str | None]] = [
        ("ds/deepseek-flash", "high"),
        ("mv/deepseek-v4-1-flash-1017", "high"),
        ("alicn/deepseek-v4.1-flash-1017", None),
        ("alitp/deepseek-v4.1-flash-1017", None),
        ("az/DeepSeek-V4.1-Flash-1017", None),
        ("cb/deepseek-v4.1-flash", None),
        ("cbcn/deepseek-v4.1-flash", None),
        ("ocg/deepseek-v4.1-flash", None),
        ("tctp/deepseek/deepseek-flash", None),
        ("cmc/deepseek/deepseek-v4.1-flash", "high"),
        ("zai/glm-5.3-flash", "high"),
        ("zai/glm-5.4", "high"),
        ("mm/MiniMax-M3.1-Flash", "high"),
        ("cx/gpt-6-luna", "high"),
        ("cc/claude-haiku-5-5", "high"),
        ("ag/gemini-4-hydrogen", "high"),
        ("mv/zai-glm-5-3", "high"),
        ("cb/glm-5.3-flash", "high"),
        ("ocg/glm-5.3-flash", "high"),
    ]
    valid_targets = [(r, e) for r, e in targets if r in client.catalog]
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(test_route, client, r, e): r for r, e in valid_targets}
        for f in concurrent.futures.as_completed(futs):
            res = f.result()
            results.append(res)
    results.sort(key=lambda x: x["route"])
    for res in results:
        print(
            f"{res['route']:35s} | {res['status'][:12]:12s} | rc_ch={str(res.get('rc_chars','-')):5s} "
            f"t1_reas={str(res.get('t1_reas','-')):4s} d_in={str(res.get('delta_in','-')):4s} "
            f"tok_ok={str(res.get('tokens_preserved','-')):5s} recall={str(res.get('recalled_secret','-')):5s} "
            f"| ans={res.get('t2_ans', '')[:48]!r}"
        )
    with open("results/reasoning_roundtrip_audit.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
