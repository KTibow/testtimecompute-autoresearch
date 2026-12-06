"""Unit tests for coordination boards, wall-clock overhead accounting, and Ord's lambda math."""

from __future__ import annotations

import math
from ttc_autoresearch.analysis import estimate_ord_lambda, extract_xy
from ttc_autoresearch.harness.board import MessageBoard, RogueBlackboard
from ttc_autoresearch.evals.vliw_kernel import VliwKernelTask
from ttc_autoresearch.jail import GitJail


def test_message_board_flow(tmp_path):
    mb = MessageBoard(log_path=tmp_path / "board.jsonl")
    j1 = GitJail(tmp_path / "a1")
    j1.init_repo({"x.txt": "hello from a1"})
    j2 = GitJail(tmp_path / "a2")
    j2.init_repo({"x.txt": "hello from a2"})
    mb.register_agent("a1", j1)
    mb.register_agent("a2", j2)

    mb.post("a1", "general", "I claim vectorization @a2")
    notif = mb.pop_notifications("a2")
    assert notif and "I claim vectorization" in notif
    # Second pop returns None
    assert mb.pop_notifications("a2") is None
    # Peer file copy works
    msg = mb.copy_peer_file(j2, "a1", "x.txt", "from_a1.txt")
    assert "Copied" in msg
    assert j2.read_file("from_a1.txt") == "hello from a1"


def test_ord_lambda_math():
    # Suppose single agent gets score = 10 * log2(tokens / 1000)
    # At 1000 -> 0, 2000 -> 10, 4000 -> 20, 8000 -> 30, 16000 -> 40
    single_run = {
        "best_hidden_score": 40.0,
        "usage": {"weighted_tokens": 16000},
        "curve": [
            {"wall_time_s": 1, "best_hidden_so_far": 0.0, "usage": {"weighted_tokens": 1000}},
            {"wall_time_s": 2, "best_hidden_so_far": 10.0, "usage": {"weighted_tokens": 2000}},
            {"wall_time_s": 4, "best_hidden_so_far": 20.0, "usage": {"weighted_tokens": 4000}},
            {"wall_time_s": 8, "best_hidden_so_far": 30.0, "usage": {"weighted_tokens": 8000}},
            {"wall_time_s": 16, "best_hidden_so_far": 40.0, "usage": {"weighted_tokens": 16000}},
        ],
    }
    # Team of 4 spending 4 * 2000 = 8000 total, achieving score 20 (which single reaches at X=4000)
    # b = 2000, X = 4000 -> lambda = ln(4000/2000)/ln(4) = 0.5
    team_run = {
        "best_hidden_score": 20.0,
        "usage": {"weighted_tokens": 8000},
        "curve": [],
    }
    res = estimate_ord_lambda([single_run], [team_run], team_size=4)
    assert res["lambda"] is not None
    assert abs(res["lambda"] - 0.5) < 0.05, res


def test_restarts_handoff_preserves_log_on_revert(tmp_path, monkeypatch):
    from ttc_autoresearch.evals import EvalResult, ResearchTask
    import ttc_autoresearch.harness.methods as methods_mod

    class DummyTask(ResearchTask):
        name = "dummy"
        decomposability = "test"
        description = "dummy task"

        def starter_files(self):
            return {
                "val.txt": "10",
                "eval_public.py": (
                    "import json; v=float(open('val.txt').read().strip()); "
                    "print(json.dumps({'public_score': v}))\n"
                ),
            }

        def prompt(self):
            return "Improve val.txt"

        def grade(self, jail, include_hidden=True):
            v = float(jail.read_file("val.txt").strip())
            return EvalResult(task_name=self.name, public_score=v, hidden_score=v, valid=True, summary=f"v={v}")

    seen_prompts = []

    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        seen_prompts.append((agent_id, user_prompt, jail.read_file("RESEARCH_LOG.md") if "RESEARCH_LOG.md" in jail.list_files() else ""))
        if agent_id == "s1":
            jail.write_file("val.txt", "50")
            jail.snapshot_commit("s1 improve to 50")
            return {"stop_reason": "natural", "turns": 1, "final_text": "Session 1 raised val to 50."}
        if agent_id == "s2":
            jail.write_file("val.txt", "20")
            jail.snapshot_commit("s2 regress to 20")
            return {"stop_reason": "natural", "turns": 1, "final_text": "Session 2 tried bad trick -> regressed to 20."}
        return {"stop_reason": "natural", "turns": 1, "final_text": "Session 3 kept best."}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    summary = methods_mod.run_restarts(
        client=None,
        task=DummyTask(),
        model="test/model",
        run_dir=tmp_path / "run_handoff",
        run_id="dummy_handoff",
        n_sessions=3,
        structured_handoff=True,
    )
    assert summary["method"] == "restarts_handoff_3"
    # Session 3 must see val.txt restored to 50 AND RESEARCH_LOG.md recording Session 2's REVERTED experiment!
    s3_log = seen_prompts[2][2]
    assert "Session s1 | public_score=50.00 | KEPT" in s3_log
    assert "Session s2 | public_score=20.00 | REVERTED" in s3_log
    assert (tmp_path / "run_handoff" / "workspace" / "val.txt").read_text().strip() == "50"


def test_subagents_heterogeneous_worker_pool(tmp_path, monkeypatch):
    from ttc_autoresearch.evals import EvalResult, ResearchTask
    import ttc_autoresearch.harness.methods as methods_mod

    class DummyTask(ResearchTask):
        name = "dummy_sub"
        decomposability = "test"
        description = "dummy"

        def starter_files(self):
            return {"eval_public.py": "import json; print(json.dumps({'public_score': 1.0}))\n"}

        def prompt(self):
            return "Solve dummy_sub"

        def grade(self, jail, include_hidden=True):
            return EvalResult(task_name=self.name, public_score=1.0, hidden_score=1.0, valid=True, summary="ok")

    calls = []

    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, extra_tools=None, **kw):
        calls.append((agent_id, model, reasoning_effort))
        if agent_id == "orchestrator":
            tool_map = {spec["function"]["name"]: fn for spec, fn in (extra_tools or [])}
            tool_map["spawn_subagent"]({"role": "w1", "task": "do A"})
            tool_map["spawn_subagent"]({"role": "w2", "task": "do B"})
            tool_map["wait_subagents"]({})
        return {"stop_reason": "natural", "turns": 1, "final_text": "done"}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    summary = methods_mod.run_subagents(
        client=None,
        task=DummyTask(),
        model="orch/model",
        run_dir=tmp_path / "run_sub",
        run_id="dummy_sub",
        effort="max",
        max_workers=2,
        worker_model="m/alpha,m/beta",
        worker_effort="low",
    )
    assert summary["method"] == "subagents_het_2"
    by_id = {aid: (m, e) for aid, m, e in calls}
    assert by_id["orchestrator"] == ("orch/model", "max")
    assert by_id["sub_1_w1"] == ("m/alpha", "low")
    assert by_id["sub_2_w2"] == ("m/beta", "low")



def test_itemloop_scopes_each_item_and_reverts_regressions(tmp_path, monkeypatch):
    from ttc_autoresearch.evals import EvalResult, ResearchTask
    import ttc_autoresearch.harness.methods as methods_mod

    class ItemTask(ResearchTask):
        name = "dummy_items"
        decomposability = "test"
        description = "dummy task with items"

        def starter_files(self):
            return {
                "a.txt": "0", "b.txt": "0", "c.txt": "0",
                "eval_public.py": (
                    "import json; v=sum(float(open(f).read()) for f in ('a.txt','b.txt','c.txt')); "
                    "print(json.dumps({'public_score': v}))\n"
                ),
            }

        def work_items(self):
            return [("a", "item a.txt"), ("b", "item b.txt"), ("c", "item c.txt")]

        def prompt(self):
            return "Raise every item."

        def grade(self, jail, include_hidden=True):
            v = sum(float(jail.read_file(f)) for f in ("a.txt", "b.txt", "c.txt"))
            return EvalResult(task_name=self.name, public_score=v, hidden_score=v, valid=True, summary=f"v={v}")

    seen = []

    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        seen.append((agent_id, user_prompt))
        if agent_id == "i1":
            jail.write_file("a.txt", "10")
        elif agent_id == "i2":  # regresses a.txt while doing b: must be reverted
            jail.write_file("a.txt", "0")
            jail.write_file("b.txt", "5")
        else:
            jail.write_file("c.txt", "7")
        jail.snapshot_commit(agent_id)
        return {"stop_reason": "natural", "turns": 1, "final_text": "done"}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    summary = methods_mod.run_itemloop(None, ItemTask(), "test/model", tmp_path / "run", "dummy_itemloop", n_shards=0)
    assert summary["method"] == "itemloop_all"
    assert [a for a, _ in seen] == ["i1", "i2", "i3"]
    assert "- item a.txt" in seen[0][1] and "item b.txt" not in seen[0][1]
    assert "- item c.txt" in seen[2][1]
    ws = tmp_path / "run" / "workspace"
    assert (ws / "a.txt").read_text() == "10" and (ws / "b.txt").read_text() == "0" and (ws / "c.txt").read_text() == "7"

    seen.clear()
    s2 = methods_mod.run_itemloop(None, ItemTask(), "test/model", tmp_path / "run2", "dummy_itemloop2", n_shards=2)
    assert s2["method"] == "itemloop_2" and len(seen) == 2
    assert "- item a.txt" in seen[0][1] and "- item c.txt" in seen[0][1] and "- item b.txt" in seen[1][1]


def test_subagent_adopt_copies_only_changed_files_and_flags_conflicts(tmp_path, monkeypatch):
    """Regression (kestrel_cc 2026-12-06): adopting a subagent must not overwrite the orchestrator's newer edits with
    the subagent's stale fork-time copies."""
    from ttc_autoresearch.evals import EvalResult, ResearchTask
    import ttc_autoresearch.harness.methods as methods_mod

    class T(ResearchTask):
        name = "dummy_adopt"
        decomposability = "test"
        description = "dummy"

        def starter_files(self):
            return {"eval_public.py": "import json; print(json.dumps({'public_score': 1.0}))\n",
                    "cc.py": "starter\n", "shared.py": "starter\n", "notes.txt": "n\n"}

        def prompt(self):
            return "x"

        def grade(self, jail, include_hidden=True):
            return EvalResult(task_name=self.name, public_score=1.0, hidden_score=1.0, valid=True, summary="ok")

    out = {}

    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, extra_tools=None, **kw):
        if agent_id == "orchestrator":
            tools = {spec["function"]["name"]: fn for spec, fn in (extra_tools or [])}
            tools["spawn_subagent"]({"role": "infra", "task": "build tests"})
            jail.write_file("cc.py", "orchestrator compiler\n")       # root edits after the fork
            jail.write_file("shared.py", "orchestrator shared\n")
            jail.snapshot_commit("orchestrator work")
            tools["wait_subagents"]({})
            out["msg"] = tools["adopt_subagent_files"]({"subagent_id": "sub_1_infra"})
            out["cc"] = jail.read_file("cc.py")
            out["shared"] = jail.read_file("shared.py")
            out["tests"] = jail.read_file("tests.py")
        else:
            jail.write_file("tests.py", "fuzzer\n")                   # new file: adopt
            jail.write_file("shared.py", "subagent shared\n")         # both changed: conflict, skip
            jail.snapshot_commit("sub work")
        return {"stop_reason": "natural", "turns": 1, "final_text": "done"}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    methods_mod.run_subagents(client=None, task=T(), model="m", run_dir=tmp_path / "r", run_id="adopt", max_workers=1)
    assert out["cc"] == "orchestrator compiler\n"      # stale starter copy NOT adopted
    assert out["shared"] == "orchestrator shared\n"    # conflict skipped
    assert out["tests"] == "fuzzer\n"                  # genuine new work adopted
    assert "SKIPPED 1" in out["msg"] and "shared.py" in out["msg"]


def test_governor_pauses_are_excluded_from_active_time(monkeypatch):
    """Balance/hourly waits hold every model call; they must not count as a method's active wall time."""
    import time as _t
    import ttc_autoresearch.inferhub as ih
    from ttc_autoresearch.inferhub import HourlySpendGovernor, governor_pause_overlap, record_governor_pause

    monkeypatch.setattr(ih, "_PAUSES", [])
    record_governor_pause(10.0, 20.0)
    record_governor_pause(15.0, 25.0)          # overlapping intervals merge
    record_governor_pause(40.0, 41.0)
    assert ih._PAUSES == [(10.0, 25.0), (40.0, 41.0)]
    assert governor_pause_overlap(0.0, 100.0) == 16.0
    assert governor_pause_overlap(20.0, 40.5) == 5.5

    # the governor records its own wait: balance below reserve for two checks, then OK
    monkeypatch.setattr(ih, "_PAUSES", [])
    gov = HourlySpendGovernor.__new__(HourlySpendGovernor)
    gov.session_limit_usd, gov.min_balance_reserve_usd, gov.hourly_limit_usd, gov.key_id = 10.0, 0.3, 6.0, "k"
    states = iter([0.1, 0.2, 5.0])
    monkeypatch.setattr(gov, "sync_from_server", lambda force=False: {
        "effective_1h_usd": 0.0, "session_spend_usd": 0.0, "account_balance_usd": next(states)}, raising=False)
    monkeypatch.setattr(ih.time, "sleep", lambda s: None)
    gov.check_allowed()
    assert len(ih._PAUSES) == 1
