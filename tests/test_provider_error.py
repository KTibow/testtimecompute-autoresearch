"""A provider response with finish_reason "error" is retried and, if it persists, ends the session as an
infrastructure error, never as the agent choosing to stop (prereg addendum 21a)."""

from __future__ import annotations

from ttc_autoresearch.harness.agent import PROVIDER_ERROR_RETRIES, RunTracker, run_agent_session
from ttc_autoresearch.inferhub import LLMResponse, TokenUsage
from ttc_autoresearch.jail import GitJail

from test_swarm_ledger import LedgerTask


def _resp(model, content, tool_calls, finish):
    return LLMResponse(content=content, reasoning_content=None, tool_calls=tool_calls, finish_reason=finish,
                       usage=TokenUsage(prompt_tokens=10, completion_tokens=2), latency_s=0.0,
                       model_requested=model, model_returned=model)


class _Script:
    def __init__(self, finishes):
        self.finishes, self.n = list(finishes), 0

    def chat(self, model, messages, **kw):
        f = self.finishes[min(self.n, len(self.finishes) - 1)]
        self.n += 1
        if f == "error":
            return _resp(model, "</think></arg_value>", [], "error")
        if f == "tool":
            call = {"id": f"c{self.n}", "type": "function",
                    "function": {"name": "write_file", "arguments": '{"path": "a.txt", "content": "7\\n"}'}}
            return _resp(model, "", [call], "tool_calls")
        return _resp(model, "done", [], "stop")


def _run(tmp_path, client):
    task = LedgerTask()
    tracker = RunTracker("pe", task, "m", "x", {}, tmp_path / "run")
    jail = GitJail(tmp_path / "ws")
    jail.init_repo(task.starter_files())
    return run_agent_session(client=client, tracker=tracker, jail=jail, model="m", reasoning_effort="high",
                             user_prompt="go"), client


def test_transient_provider_error_is_retried(tmp_path):
    res, client = _run(tmp_path, _Script(["tool", "error", "stop"]))
    assert res["stop_reason"] == "natural" and client.n == 3


def test_persistent_provider_error_is_infrastructure_not_natural(tmp_path):
    res, client = _run(tmp_path, _Script(["tool", "error"]))
    assert res["stop_reason"].startswith("api_error: provider returned finish_reason=error")
    assert client.n == 1 + PROVIDER_ERROR_RETRIES + 1


def test_analysis_excludes_provider_error_runs():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "analyze_findings", Path(__file__).resolve().parents[1] / "scripts" / "analyze_findings.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert any(k in "api_error: provider returned finish_reason=error 4 times".lower() for k in mod.INFRA_ERRORS)


class _Garble(_Script):
    def chat(self, model, messages, **kw):
        self.n += 1
        if self.n == 1:
            call = {"id": "c1", "type": "function",
                    "function": {"name": "write_file", "arguments": '{"path": "a.txt", "content": "7\\n"}'}}
            return _resp(model, "", [call], "tool_calls")
        return _resp(model, "<tool_call>(err.whether).exists.alloc", [], "stop")


def test_garbled_final_message_is_infrastructure(tmp_path):
    res, client = _run(tmp_path, _Garble([]))
    assert res["stop_reason"].startswith("api_error: provider returned finish_reason=error or garbled markup")
    assert client.n == 1 + PROVIDER_ERROR_RETRIES + 1


def test_plain_final_summary_is_not_garbled():
    from ttc_autoresearch.harness.agent import provider_garbled
    assert not provider_garbled("Done. Verified score 98.1; FINDINGS.json written.", "stop", False)
    assert provider_garbled("x</think>y", "stop", False)
    assert not provider_garbled("<tool_call>", "tool_calls", True)
