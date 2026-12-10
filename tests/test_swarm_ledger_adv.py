"""Tests for the skeptic-gated ledger (`swarm_ledger_adv`, prereg addendum 13) and ungraded helper sessions.

No API calls: agent sessions are faked, except the last test, which runs the real session loop on a stub client.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import ttc_autoresearch.harness.methods as methods_mod
from ttc_autoresearch.harness.agent import RunTracker, run_agent_session
from ttc_autoresearch.harness.board import FindingsLedger
from ttc_autoresearch.inferhub import LLMResponse, TokenUsage
from ttc_autoresearch.jail import GitJail

from test_swarm_ledger import GOOD_SCRIPT, LedgerTask, _ledger_and_jail, _tools

NUM_SCRIPT = "print('alt check: 3 rows, effect 0.0 after control')\n"


def test_gate_rejects_lists_disputed_and_accepts_otherwise(tmp_path):
    calls: list[str] = []

    def gate(author, claim, script, output, jail):
        calls.append(claim)
        assert "mean_y" in output and jail is not None
        if "spurious" in claim:
            return False, "explained by the row mix: effect 0.0 after control"
        if "explodes" in claim:
            raise RuntimeError("boom")
        return True, "survived skeptic sk1-a1"

    led, jail = _ledger_and_jail(tmp_path, gate=gate)
    out = led.post("a1", "lens", jail, "a spurious association: y depends on x by 4.0", GOOD_SCRIPT)
    assert out.startswith("REJECTED") and "row mix" in out
    assert led.findings == [] and len(led.disputed) == 1
    md = (tmp_path / "ledger" / "FINDINGS.md").read_text()
    assert "# Disputed" in md and "a spurious association" in md and "row mix" in md

    ok = led.post("a2", "lens", jail, "data.csv has 3 rows with mean y = 4.0", GOOD_SCRIPT)
    assert ok.startswith("ACCEPTED as F-001")
    assert [p["reason"] for p in led.posts if p["accepted"]] == ["accepted (survived skeptic sk1-a1)"]

    # A broken gate does not block findings; the error is noted on the accepted record.
    ok2 = led.post("a3", "lens", jail, "the gate explodes on this unrelated claim about x = 5", GOOD_SCRIPT)
    assert ok2.startswith("ACCEPTED as F-002") and "gate error" in led.posts[-1]["reason"]

    # The gate only sees findings whose evidence already passed.
    led.post("a1", "lens", jail, "a failing check is never reviewed 123", "import sys; sys.exit(1)")
    assert len(calls) == 3


def test_swarm_ledger_adv_skeptic_isolated_ungraded_and_decisive(tmp_path, monkeypatch):
    skeptics: dict[str, dict] = {}
    hooks: dict[str, str | None] = {}

    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        tools = _tools(kw)
        if agent_id.startswith("sk"):
            info = skeptics.setdefault(agent_id, {})
            info["grade"] = kw.get("grade")
            info["attach_service"] = kw.get("attach_service")
            info["service_dir"] = jail.service_dir
            info["cache"] = jail.read_file("cache.txt")  # the poster's uncommitted file reached the skeptic
            info["prompt_has_claim"] = "Finding posted by a1" in user_prompt
            assert set(tools) == {"verdict"}
            if "mean y" in user_prompt:
                msg = tools["verdict"]({"refuted": True, "alternative": "row mix explains it",
                                        "test_script": NUM_SCRIPT})
            elif "fails its test" in user_prompt:
                msg = tools["verdict"]({"refuted": True, "alternative": "maybe noise",
                                        "test_script": "import sys; sys.exit(3)"})
            else:
                msg = tools["verdict"]({"refuted": False, "alternative": "checked the mix; claim holds"})
            assert "stop now" in msg
            assert kw["stop_event"].is_set()
            jail.write_file("a.txt", "999\n")  # a skeptic's edits must never be graded or selected
            return {"stop_reason": "stop_event", "turns": 2, "final_text": ""}
        if agent_id == "a1":
            jail.write_file("cache.txt", "42\n")
            r1 = tools["post_finding"]({"claim": "data.csv has 3 rows with mean y = 4.0",
                                        "evidence_script": GOOD_SCRIPT})
            assert r1.startswith("REJECTED") and "row mix explains it" in r1 and "alt check" in r1
            r2 = tools["post_finding"]({"claim": "column x spans 1 to 5 in the saved data file",
                                        "evidence_script": GOOD_SCRIPT})
            assert r2.startswith("ACCEPTED as F-001")
            r3 = tools["post_finding"]({"claim": "this claim's refutation fails its test: rows = 3",
                                        "evidence_script": GOOD_SCRIPT})
            assert r3.startswith("ACCEPTED as F-002")
            jail.write_file("a.txt", "10\n")
        elif agent_id == "synth":
            hooks["synth_ledger"] = jail.exec("cat /ledger/FINDINGS.md").stdout
        return {"stop_reason": "natural", "turns": 3, "final_text": f"notes from {agent_id}"}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    run_dir = tmp_path / "run"
    s = methods_mod.run_swarm_ledger(None, LedgerTask(), "m", run_dir, "adv", n_agents=1, adversarial_gate=True)
    assert s["method"] == "swarm_ledger_adv_1" and s["config"]["adversarial_gate"] is True

    assert len(skeptics) == 3
    for info in skeptics.values():
        assert info["grade"] is False and info["attach_service"] is False and info["service_dir"] is None
        assert info["cache"] == "42\n" and info["prompt_has_claim"]

    ex = s["extra"]
    assert ex["ledger"]["n_accepted"] == 2 and ex["ledger"]["n_disputed"] == 1
    revs = {r["claim"][:20]: r for r in ex["skeptic_reviews"]}
    assert revs["data.csv has 3 rows "]["refuted"] is True and revs["data.csv has 3 rows "]["test_ok"] is True
    assert revs["this claim's refutat"]["refuted"] is False and revs["this claim's refutat"]["test_ok"] is False
    assert revs["column x spans 1 to "]["refuted"] is False and revs["column x spans 1 to "]["verdict_given"]
    assert "# Disputed" in hooks["synth_ledger"] and "row mix explains it" in hooks["synth_ledger"]

    # No curve point comes from a skeptic, and the selected artifact is never a skeptic's workspace.
    assert not any(p["agent_id"].startswith("sk") for p in s["curve"])
    assert (run_dir / "workspace" / "a.txt").read_text() != "999\n"


def test_plain_ledger_has_no_gate(tmp_path, monkeypatch):
    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        assert not agent_id.startswith("sk")
        if agent_id == "a1":
            out = _tools(kw)["post_finding"]({"claim": "data.csv has 3 rows with mean y = 4.0",
                                              "evidence_script": GOOD_SCRIPT})
            assert out.startswith("ACCEPTED")
        return {"stop_reason": "natural", "turns": 1, "final_text": ""}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    s = methods_mod.run_swarm_ledger(None, LedgerTask(), "m", tmp_path / "run", "plain", n_agents=1)
    assert s["method"] == "swarm_ledger_1" and s["extra"]["skeptic_reviews"] is None
    assert s["extra"]["ledger"]["n_disputed"] == 0


class _WriteThenStop:
    """Turn 1 writes a file; turn 2 ends the session with no tool calls."""

    def __init__(self):
        self.n = 0

    def chat(self, model, messages, **kw):
        self.n += 1
        usage = TokenUsage(prompt_tokens=100, completion_tokens=10)
        if self.n == 1:
            call = {"id": "c1", "type": "function", "function": {
                "name": "write_file", "arguments": '{"path": "a.txt", "content": "7\\n"}'}}
            return LLMResponse(content="", reasoning_content=None, tool_calls=[call], finish_reason="tool_calls",
                               usage=usage, latency_s=0.0, model_requested=model, model_returned=model)
        return LLMResponse(content="done", reasoning_content=None, tool_calls=[], finish_reason="stop",
                           usage=usage, latency_s=0.0, model_requested=model, model_returned=model)


def test_ungraded_session_adds_no_curve_points(tmp_path):
    task = LedgerTask()
    tracker = RunTracker("ug", task, "m", "x", {}, tmp_path / "run")
    jail = GitJail(tmp_path / "ws")
    jail.init_repo(task.starter_files())
    res = run_agent_session(client=_WriteThenStop(), tracker=tracker, jail=jail, model="m", reasoning_effort="high",
                            user_prompt="go", agent_id="sk1-a1", grade=False, attach_service=False)
    assert res["turns"] == 2 and jail.read_file("a.txt") == "7\n"
    assert tracker.curve == [] and float(tracker.agent_usage["sk1-a1"].weighted_tokens) > 0

    graded = RunTracker("g", task, "m", "x", {}, tmp_path / "run2")
    jail2 = GitJail(tmp_path / "ws2")
    jail2.init_repo(task.starter_files())
    run_agent_session(client=_WriteThenStop(), tracker=graded, jail=jail2, model="m", reasoning_effort="high",
                      user_prompt="go", agent_id="a1")
    assert len(graded.curve) >= 1  # default behaviour unchanged


def test_dispatch_swarm_ledger_adv_spec(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_exp.py"
    spec = importlib.util.spec_from_file_location("run_exp_under_test_ledger_adv", path)
    run_exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_exp)
    got: list[dict] = []
    monkeypatch.setattr(run_exp, "get_task", lambda name: name)
    monkeypatch.setattr(run_exp, "run_swarm_ledger", lambda *a, **kw: got.append(kw) or {})
    run_exp.dispatch_method(None, "t", "m", "swarm_ledger_adv:4:2876", Path("/nonexistent"), "r")
    run_exp.dispatch_method(None, "t", "m", "swarm_ledger:4", Path("/nonexistent"), "r")
    run_exp.dispatch_method(None, "t", "m", "swarm_ledger_adv_svc:4:2220", Path("/nonexistent"), "r")
    assert got[0] == {"effort": "high", "n_agents": 4, "parallel": True, "token_budget": 2_876_000.0,
                      "adversarial_gate": True}
    assert got[1] == {"effort": "high", "n_agents": 4, "parallel": True}
    assert got[2] == {"effort": "high", "n_agents": 4, "parallel": True, "token_budget": 2_220_000.0,
                      "adversarial_gate": True, "skeptic_service": True}


class ExhaustedEvalTask(LedgerTask):
    """In-jail eval_public reports an exhausted budget (public -1), like catalyst_lab after its public evals run out."""

    name = "dummy_exhausted"

    def starter_files(self):
        files = dict(super().starter_files())
        files["eval_public.py"] = "import json\nprint(json.dumps({'public_score': -1, 'error': 'no public evaluations left'}))\n"
        return files


def _final_pick_run(tmp_path, monkeypatch, final_pick):
    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        val = {"a1": "5\n", "a2": "30\n", "a3": "10\n"}.get(agent_id)
        if val:
            jail.write_file("a.txt", val)
        elif agent_id == "synth":
            jail.write_file("a.txt", "1\n")  # the synthesizer breaks the artifact
        return {"stop_reason": "natural", "turns": 1, "final_text": ""}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    return methods_mod.run_swarm_ledger(None, ExhaustedEvalTask(), "m", tmp_path / f"run_{final_pick}", "fp",
                                        n_agents=3, final_pick=final_pick)


def test_final_pick_harness_sees_through_exhausted_eval(tmp_path, monkeypatch):
    s = _final_pick_run(tmp_path, monkeypatch, "harness")
    assert s["method"] == "swarm_ledger_fp_3" and s["config"]["final_pick"] == "harness"
    assert s["extra"]["selected"]["source"] == "a2" and s["final_public_score"] == 30


def test_final_pick_jail_is_blind_when_eval_exhausted(tmp_path, monkeypatch):
    s = _final_pick_run(tmp_path, monkeypatch, "jail")
    # every candidate reads -1; the tie goes to the synthesizer, which shipped the broken artifact
    assert s["method"] == "swarm_ledger_3" and s["extra"]["selected"]["source"] == "synth"
    assert s["final_public_score"] == 1


def test_dispatch_swarm_ledger_fp_spec(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_exp.py"
    spec = importlib.util.spec_from_file_location("run_exp_under_test_ledger_fp", path)
    run_exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_exp)
    got: list[dict] = []
    monkeypatch.setattr(run_exp, "get_task", lambda name: name)
    monkeypatch.setattr(run_exp, "run_swarm_ledger", lambda *a, **kw: got.append(kw) or {})
    run_exp.dispatch_method(None, "t", "m", "swarm_ledger_fp:4:2220", Path("/nonexistent"), "r")
    assert got[0] == {"effort": "high", "n_agents": 4, "parallel": True, "token_budget": 2_220_000.0,
                      "final_pick": "harness"}


def test_catalyst_lab_r5_reserves_five_public_evals():
    from ttc_autoresearch.evals.registry import get_task
    base, r5 = get_task("catalyst_lab"), get_task("catalyst_lab_r5")
    assert (base.public_evals, r5.public_evals) == (15, 10)
    assert "**10 public evaluations**" in r5.prompt() + "".join(
        v for v in r5.starter_files().values() if isinstance(v, str))
    assert r5.experiment_budget == base.experiment_budget
