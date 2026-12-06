"""Fake-session tests for `run_swarm_evo` (island evolution) and the optional per-session context cap. No API calls."""

from __future__ import annotations

import importlib.util
import subprocess
import threading
from pathlib import Path

import pytest

import ttc_autoresearch.harness.methods as methods_mod
from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.harness.agent import RunTracker, run_agent_session
from ttc_autoresearch.inferhub import LLMResponse, TokenUsage
from ttc_autoresearch.jail import GitJail


def _val(text: str) -> float:
    return float(text.split()[0])


class EvoTask(ResearchTask):
    """public = a + b (with a per-part slice breakdown); hidden prefers b, so public and hidden picks disagree."""

    name = "dummy_evo"
    decomposability = "test"
    description = "dummy"

    def starter_files(self):
        return {
            "a.txt": "0\n",
            "b.txt": "0\n",
            "eval_public.py": (
                "import json\n"
                "a=float(open('a.txt').read().split()[0]); b=float(open('b.txt').read().split()[0])\n"
                "print(json.dumps({'public_score': a+b, 'parts': {'a': a, 'b': b}}))\n"
            ),
        }

    def prompt(self):
        return "Raise the score."

    def grade(self, jail, include_hidden=True):
        a, b = _val(jail.read_file("a.txt")), _val(jail.read_file("b.txt"))
        return EvalResult(task_name=self.name, public_score=a + b, hidden_score=500 - a + 10 * b, valid=True, summary="")


@pytest.mark.parametrize("parallel", [False, True])
def test_swarm_evo_islands_priors_revert_migration_and_public_selection(tmp_path, monkeypatch, parallel):
    prompts: dict[str, str] = {}
    caps: list[int | None] = []

    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        prompts[agent_id] = user_prompt
        caps.append(kw.get("max_context_tokens"))
        if agent_id == "isl1_e1":
            jail.write_file("a.txt", "111\n")
        elif agent_id == "isl2_e1":
            jail.write_file("b.txt", "22\n# tuned b value\n")
        elif agent_id == "isl3_e1":  # regression that also adds a file: both must be undone
            jail.write_file("a.txt", "-5\n")
            jail.write_file("junk.txt", "scratch\n")
        elif agent_id == "isl3_e2":  # ports the migrant
            jail.write_file("b.txt", "22\n# tuned b value\n")
        jail.snapshot_commit(agent_id)
        return {"stop_reason": "context_cap", "turns": 3, "final_text": f"notes from {agent_id}"}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    run_dir = tmp_path / "run"
    s = methods_mod.run_swarm_evo(None, EvoTask(), "test/model", run_dir, "evo", n_islands=3, max_rounds=3,
                                  parallel=parallel)
    assert s["method"] == "swarm_evo_islands_3"
    assert set(caps) == {80_000}

    # Islands get different, task-agnostic priors.
    strat = [next(ln for ln in prompts[f"isl{i}_e1"].splitlines() if ln.startswith("YOUR ISLAND'S STRATEGY"))
             for i in (1, 2, 3)]
    assert len(set(strat)) == 3
    assert "SPEC/INVARIANTS FIRST" in strat[0] and "EMPIRICAL PROBER" in strat[1] and "HILL-CLIMBER" in strat[2]
    assert s["config"]["priors"] == ["spec_first", "empirical_prober", "hill_climber"]

    arch = {e["agent_id"]: e for e in s["extra"]["archive"]}
    assert len(arch) == 9
    assert arch["isl1_e1"]["kept"] and arch["isl1_e1"]["reason"] == "improved"
    # Regression reverted (including the added file); the next epoch starts from the island's best.
    assert arch["isl3_e1"]["reason"] == "regressed" and not arch["isl3_e1"]["kept"]
    assert set(arch["isl3_e1"]["files"]) == {"a.txt", "junk.txt"}
    isl3 = run_dir / "islands" / "isl3"
    assert (isl3 / "a.txt").read_text() == "0\n" and not (isl3 / "junk.txt").exists()
    # No-op epochs are novelty-rejected near-duplicates.
    assert arch["isl1_e2"]["reason"] == "near_duplicate"

    # Migration only on epoch 2 (migrate_every=2), never epoch 1 or 3.
    assert all(arch[f"isl{i}_e1"]["migrant"] is None and arch[f"isl{i}_e3"]["migrant"] is None for i in (1, 2, 3))
    # isl3 could get isl1 (global champion, 111) or isl2 (22): must get isl2, with its diff inlined.
    m3 = arch["isl3_e2"]["migrant"]
    assert m3["donor"] == "isl2" and m3["champion_at_offer"] == "isl1" and m3["rule"] == "slice_advantage"
    p3 = prompts["isl3_e2"]
    assert "MIGRANT FROM ISLAND isl2" in p3 and "+22" in p3 and "+111" not in p3 and "migrant_isl2" in p3
    # ...and the donor's tree is reachable from the receiver's repo; the port is tracked.
    shown = subprocess.run(["git", "-C", str(isl3), "show", "migrant_isl2:b.txt"], capture_output=True, text=True)
    assert shown.stdout.startswith("22")
    assert m3["files_touched"] == ["b.txt"] and m3["lines_adopted"] >= 1
    assert arch["isl3_e2"]["reason"] == "improved"
    # The champion itself gets a non-champion migrant; isl2's only candidate is the champion.
    assert arch["isl1_e2"]["migrant"]["donor"] == "isl2"
    assert arch["isl2_e2"]["migrant"]["donor"] == "isl1"
    assert s["extra"]["migration"]["offered"] == 3 and s["extra"]["migration"]["offered_champion"] == 1
    # The island's own history is fed back.
    assert "epoch 1: public 22.00 vs parent 0.00 -> KEPT (improved)" in prompts["isl2_e2"]

    # Final artifact = best PUBLIC island (isl1, public 111), even though isl2/isl3 score higher on hidden.
    ex = s["extra"]
    assert ex["selected"]["island"] == "isl1" and ex["selected"]["public_score"] == 111
    assert (run_dir / "workspace" / "a.txt").read_text() == "111\n"
    assert s["final_public_score"] == 111 and s["final_hidden_score"] == 500 - 111
    assert s["best_hidden_score"] == 500 + 220  # tracker oracle max: not what the method ships
    assert s["curve"][-1]["agent_id"] == "final"

    # Telemetry.
    assert ex["evo_stop"] == "max_rounds" and s["stop_reason"] == "natural" and ex["rounds"] == 3
    ov = ex["overlap_jaccard"]
    assert ov["touched_all"]["isl1-isl2"] == 0.0 and ov["kept_lineage"]["isl2-isl3"] == 1.0
    assert {i["island"]: i["retired"] for i in ex["islands"]}["isl1"] == "near_duplicate_x2"
    for k in ("island", "public_score", "weighted_tokens", "stop_reason", "diff_hash", "behaviour_fp", "kept"):
        assert k in arch["isl2_e1"]
    assert (run_dir / "evo_archive.jsonl").read_text().count("\n") == 9


def test_swarm_evo_budget_stop(tmp_path, monkeypatch):
    calls: list[str] = []

    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        calls.append(agent_id)
        with tracker._lock:
            tracker.usage.add(TokenUsage(completion_tokens=1000))
        kw["before_turn_hook"](1, [])  # the in-session budget check
        jail.write_file("a.txt", f"{len(calls)}\n")
        return {"stop_reason": "natural", "turns": 1, "final_text": ""}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    s = methods_mod.run_swarm_evo(None, EvoTask(), "m", tmp_path / "r", "b", n_islands=2, token_budget=2500,
                                  parallel=False)
    assert calls == ["isl1_e1", "isl2_e1", "isl1_e2"]
    assert s["extra"]["evo_stop"] == "budget" and s["stop_reason"] == "natural"
    assert s["method"] == "swarm_evo_islands_2_b2.5k"
    # Public selection: isl1_e2 wrote a=3 (best public).
    assert s["extra"]["selected"]["island"] == "isl1" and s["final_public_score"] == 3


def test_swarm_evo_all_islands_stagnate_parallel(tmp_path, monkeypatch):
    seen_threads: set[int] = set()

    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        seen_threads.add(threading.get_ident())
        return {"stop_reason": "natural", "turns": 1, "final_text": "nothing to do"}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    s = methods_mod.run_swarm_evo(None, EvoTask(), "m", tmp_path / "r", "st", n_islands=2, parallel=True)
    ex = s["extra"]
    assert ex["evo_stop"] == "all_islands_stagnant" and len(ex["archive"]) == 4
    assert all(e["reason"] == "near_duplicate" for e in ex["archive"])
    assert ex["migration"]["offered"] == 0  # nobody had a contribution to migrate
    assert ex["selected"]["island"] == "isl1" and s["final_public_score"] == 0
    assert threading.get_ident() not in seen_threads  # islands ran in worker threads


class _FakeClient:
    def __init__(self, prompt_tokens: list[int]):
        self.prompt_tokens = prompt_tokens
        self.seen: list[list[dict]] = []

    def chat(self, model, messages, **kw):
        n = len(self.seen)
        self.seen.append([dict(m) for m in messages])
        return LLMResponse(
            content="", reasoning_content=None,
            tool_calls=[{"id": f"c{n}", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}],
            finish_reason="tool_calls", usage=TokenUsage(prompt_tokens=self.prompt_tokens[n], completion_tokens=10),
            latency_s=0.0, model_requested=model, model_returned=model,
        )


def test_agent_session_context_cap(tmp_path):
    task = EvoTask()
    tracker = RunTracker("cap", task, "m", "x", {}, tmp_path / "run")
    jail = GitJail(tmp_path / "ws")
    jail.init_repo(task.starter_files())
    client = _FakeClient([300, 850, 1200, 5000, 5000])
    res = run_agent_session(client=client, tracker=tracker, jail=jail, model="m", reasoning_effort="high",
                            user_prompt="go", max_context_tokens=1000)
    assert res["stop_reason"] == "context_cap" and res["turns"] == 3
    warn = [m for m in client.seen[2] if m["role"] == "user" and "context budget is nearly used up" in m["content"]]
    assert len(warn) == 1
    assert not any("context budget" in str(m.get("content")) for m in client.seen[1])


def test_dispatch_swarm_evo_spec(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_exp.py"
    spec = importlib.util.spec_from_file_location("run_exp_under_test", path)
    run_exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_exp)
    got: list[tuple[str, dict]] = []
    monkeypatch.setattr(run_exp, "get_task", lambda name: name)
    monkeypatch.setattr(run_exp, "run_swarm_evo", lambda *a, **kw: got.append(("evo", kw)) or {})
    monkeypatch.setattr(run_exp, "run_swarm", lambda *a, **kw: got.append(("swarm", kw)) or {})
    run_exp.dispatch_method(None, "t", "m", "swarm_evo:4", Path("/nonexistent"), "r")
    run_exp.dispatch_method(None, "t", "m", "swarm_evo_seq:3:60:2000", Path("/nonexistent"), "r")
    run_exp.dispatch_method(None, "t", "m", "swarm_notalk:4", Path("/nonexistent"), "r")
    assert got[0] == ("evo", {"effort": "high", "n_islands": 4, "parallel": True})
    assert got[1] == ("evo", {"effort": "high", "n_islands": 3, "parallel": False, "ctx_cap_tokens": 60_000,
                              "token_budget": 2_000_000.0})
    assert got[2][0] == "swarm" and got[2][1]["architecture"] == "notalk"
