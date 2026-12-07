"""Dynamic-workflow methods (wf_scout:loop|verify|dry, wf_given:verify) with fake sessions: work-list validation, scoped
prompts, per-item verifiers, public-score reverts, loop-until-dry stopping and dedup, integrate-last, dispatch."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

import ttc_autoresearch.harness.methods as M
from ttc_autoresearch.evals import EvalResult, ResearchTask

FILES = ("a.txt", "b.txt", "c.txt", "d.txt")


class ItemTask(ResearchTask):
    name = "dummy_wf"
    decomposability = "test"
    description = "dummy task whose public score is the sum of four files"

    def starter_files(self):
        return {
            **{f: "0" for f in FILES},
            "eval_public.py": (
                "import json; v=sum(float(open(f).read()) for f in %r); print(json.dumps({'public_score': v}))\n"
                % (FILES,)
            ),
        }

    def work_items(self):
        return [("a", "item a.txt"), ("b", "item b.txt"), ("c", "item c.txt")]

    def prompt(self):
        return "Raise every file."

    def grade(self, jail, include_hidden=True):
        v = sum(float(jail.read_file(f)) for f in FILES)
        return EvalResult(task_name=self.name, public_score=v, hidden_score=v, valid=True, summary=f"v={v}")


WL3 = [{"id": "a", "description": "raise a.txt"}, {"id": "b", "description": "raise b.txt"},
       {"id": "c", "description": "raise c.txt"}]


def _bump(jail, fn, delta):
    jail.write_file(fn, str(float(jail.read_file(fn)) + delta))


def _install(monkeypatch, behaviour):
    """behaviour(agent_id, prompt, jail) -> None; records (agent_id, prompt) and commits like a real session end."""
    seen: list[tuple[str, str]] = []

    def fake(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        seen.append((agent_id, user_prompt))
        behaviour(agent_id, user_prompt, jail)
        jail.snapshot_commit(f"{agent_id} work")
        return {"stop_reason": "natural", "turns": 1, "final_text": "done"}

    monkeypatch.setattr(M, "run_agent_session", fake)
    return seen


def _ws(tmp_path, name="run"):
    return tmp_path / name / "workspace"


# ---- worklist parsing / validation -----------------------------------------------------------------------------------
def test_parse_worklist_validation_and_dedup():
    items, info = M._parse_worklist(json.dumps(WL3))
    assert items == [("a", "raise a.txt"), ("b", "raise b.txt"), ("c", "raise c.txt")] and info["valid"]

    raw = json.dumps({"items": [
        {"id": "x y/../z", "description": "  spaced\n  out  "},   # id sanitised, description collapsed
        "bare description string",                                 # auto id
        {"id": "X-Y-..-Z", "description": "dup id (case-insensitive)"},
        {"id": "q", "description": "SPACED OUT"},                  # dup description (normalised)
        {"id": "r"}, 7, {"id": "s", "description": ""},            # bad entries
        {"id": True, "description": "bool id gets an auto id"},
    ]})
    items, info = M._parse_worklist(raw)
    assert items == [("x-y-..-z", "spaced out"), ("item2", "bare description string"),
                     ("item3", "bool id gets an auto id")]
    assert info["n_dup"] == 2 and info["n_bad"] == 3 and info["n_raw"] == 8

    many = [{"id": f"k{i}", "description": f"d{i}"} for i in range(50)]
    items, info = M._parse_worklist(json.dumps(many), max_items=40)
    assert len(items) == 40 and info["truncated"]

    items, _ = M._parse_worklist(json.dumps(many[:3] + [{"id": "new", "description": "D0"}]),
                                 existing=[("k1", "something"), ("zz", "d2")])
    assert items == [("k0", "d0")]                                 # k1 dup id, d2 dup desc, D0 dup of new k0

    long = M._parse_worklist(json.dumps([{"id": "i" * 100, "description": "w" * 5000}]))[0]
    assert len(long[0][0]) == 48 and len(long[0][1]) == 600
    for bad, err in ((None, "missing"), ("{not json", "bad_json"), ('{"a": 1}', "not_a_list"),
                     ("[" + "1," * 150_000 + "1]", "too_large")):
        items, info = M._parse_worklist(bad)
        assert items == [] and info["error"].startswith(err)
    items, info = M._parse_worklist("[]")
    assert items == [] and info["valid"] and info["error"] is None


def test_read_ws_text_refuses_symlinks(tmp_path):
    from ttc_autoresearch.jail import GitJail
    j = GitJail(tmp_path / "ws")
    j.init_repo({"x.txt": "1"})
    (tmp_path / "secret").write_text("s")
    (j.workspace_dir / M.WORKLIST_FILE).symlink_to(tmp_path / "secret")
    assert M._read_ws_text(j, M.WORKLIST_FILE) is None
    assert M._read_ws_text(j, "missing.json") is None
    assert M._read_ws_text(j, "x.txt") == "1"


# ---- wf_scout:loop ---------------------------------------------------------------------------------------------------
def test_scout_loop_scopes_items_reverts_and_integrates_last(tmp_path, monkeypatch):
    def beh(aid, prompt, jail):
        if aid == "scout":
            jail.write_file(M.WORKLIST_FILE, json.dumps(WL3 + [{"id": "a", "description": "dup"}]))
        elif aid == "i1":
            _bump(jail, "a.txt", 10)
        elif aid == "i2":                     # regresses a.txt while doing b: must be reverted
            jail.write_file("a.txt", "0")
            _bump(jail, "b.txt", 5)
        elif aid == "i3":
            _bump(jail, "c.txt", 7)
        elif aid == "integrate":
            assert json.loads(jail.read_file(M.WORKLIST_FILE)) == WL3   # canonical list rewritten by the harness
            _bump(jail, "d.txt", 1)

    seen = _install(monkeypatch, beh)
    s = M.run_wf_scout_loop(None, ItemTask(), "m", tmp_path / "run", "wf")
    assert [a for a, _ in seen] == ["scout", "i1", "i2", "i3", "integrate"]
    assert "WORKFLOW STEP: SCOUT" in seen[0][1] and M.WORKLIST_FILE in seen[0][1]
    assert "- item `a`: raise a.txt" in seen[1][1] and "raise b.txt" not in seen[1][1]
    assert "- item `c`: raise c.txt" in seen[3][1] and "step 3 of 3" in seen[3][1]
    assert seen[1][1].startswith("Raise every file.\n\nSCOPE:")
    assert "WORKFLOW STEP: INTEGRATE" in seen[4][1]
    ws = _ws(tmp_path)
    assert [(ws / f).read_text() for f in FILES] == ["10.0", "0", "7.0", "1.0"]
    assert s["method"] == "wf_scout_loop" and s["extra"]["worklist_size"] == 3 and s["extra"]["worklist_source"] == "scout"
    assert s["extra"]["scout_parse"]["n_dup"] == 1
    roles = {st["agent_id"]: st for st in s["extra"]["steps"]}
    assert roles["i2"]["kept"] is False and roles["i2"]["reverted"] and roles["i3"]["kept"]
    assert all("weighted_tokens" in st and st["stop_reason"] == "natural" for st in s["extra"]["steps"])
    assert s["extra"]["verifiers"] == [] and s["extra"]["dry_rounds"] == [] and s["extra"]["dry_stop"] is None


@pytest.mark.parametrize("scout_writes", [None, "not json at all", "[]", '{"x": 1}'])
def test_scout_fallback_is_one_whole_task_item(tmp_path, monkeypatch, scout_writes):
    def beh(aid, prompt, jail):
        if aid == "scout" and scout_writes is not None:
            jail.write_file(M.WORKLIST_FILE, scout_writes)

    seen = _install(monkeypatch, beh)
    s = M.run_wf_scout_loop(None, ItemTask(), "m", tmp_path / "run", "wf")
    assert [a for a, _ in seen] == ["scout", "i1", "integrate"]
    assert "- item `whole_task`: the whole task" in seen[1][1]
    assert s["extra"]["worklist_source"] == "fallback" and s["extra"]["worklist"] == [{"id": "whole_task", "description": "the whole task"}]


# ---- wf_scout:verify -------------------------------------------------------------------------------------------------
def test_scout_verify_runs_a_verifier_per_item_and_reverts_its_regressions(tmp_path, monkeypatch):
    def beh(aid, prompt, jail):
        if aid == "scout":
            jail.write_file(M.WORKLIST_FILE, json.dumps(WL3))
        elif aid in ("i1", "i2", "i3"):
            _bump(jail, "abc"[int(aid[1:]) - 1] + ".txt", 1)
        elif aid == "v1":                     # finds and fixes a failure: kept
            _bump(jail, "a.txt", 2)
        elif aid == "v2":                     # "fix" that breaks item a: reverted
            jail.write_file("a.txt", "0")
            _bump(jail, "b.txt", 1)
        # v3 changes nothing

    seen = _install(monkeypatch, beh)
    s = M.run_wf_scout_loop_verify(None, ItemTask(), "m", tmp_path / "run", "wf")
    assert [a for a, _ in seen] == ["scout", "i1", "v1", "i2", "v2", "i3", "v3", "integrate"]
    v2 = dict(seen)["v2"]
    assert "adversarial VERIFIER for item `b`" in v2 and "Assume that attempt is wrong" in v2
    assert "- item `b`: raise b.txt" in v2 and "raise a.txt" not in v2
    ws = _ws(tmp_path)
    assert [(ws / f).read_text() for f in FILES[:3]] == ["3.0", "1.0", "1.0"]
    assert s["method"] == "wf_scout_loop_verify"
    assert [(v["agent_id"], v["item"], v["changed"], v["kept"]) for v in s["extra"]["verifiers"]] == [
        ("v1", "a", True, True), ("v2", "b", True, False), ("v3", "c", False, None)]


# ---- wf_scout:dry ----------------------------------------------------------------------------------------------------
def test_dry_dedups_and_stops_after_two_empty_critic_rounds(tmp_path, monkeypatch):
    critic_out = {
        "critic1": [{"id": "a", "description": "dup id"}, {"id": "zz", "description": "RAISE  b.txt"},
                    {"id": "d", "description": "raise d.txt"}],
        "critic2": [{"id": "d", "description": "again"}],       # nothing new
        "critic3": [],
    }
    seen_lists = {}

    def beh(aid, prompt, jail):
        if aid == "scout":
            jail.write_file(M.WORKLIST_FILE, json.dumps(WL3))
        elif aid.startswith("critic"):
            assert not (jail.workspace_dir / M.WORKLIST_MORE_FILE).exists()   # cleared by the harness each round
            seen_lists[aid] = [it["id"] for it in json.loads(jail.read_file(M.WORKLIST_FILE))]
            jail.write_file(M.WORKLIST_MORE_FILE, json.dumps(critic_out[aid]))
        elif aid == "i4":
            _bump(jail, "d.txt", 4)

    seen = _install(monkeypatch, beh)
    s = M.run_wf_scout_loop_dry(None, ItemTask(), "m", tmp_path / "run", "wf", max_dry_rounds=5)
    assert [a for a, _ in seen] == ["scout", "i1", "i2", "i3", "critic1", "i4", "critic2", "critic3", "integrate"]
    assert "COMPLETENESS CRITIC (round 1)" in dict(seen)["critic1"] and "public_score" in dict(seen)["critic1"]
    assert "- item `d`: raise d.txt" in dict(seen)["i4"] and "step 4 of 4" in dict(seen)["i4"]
    assert seen_lists == {"critic1": ["a", "b", "c"], "critic2": ["a", "b", "c", "d"], "critic3": ["a", "b", "c", "d"]}
    assert s["extra"]["dry_items_added_per_round"] == [1, 0, 0] and s["extra"]["dry_stop"] == "two_empty_rounds"
    assert s["extra"]["dry_rounds"][0]["parse"]["n_dup"] == 2 and s["extra"]["worklist_size"] == 4 and s["extra"]["initial_worklist_size"] == 3
    assert s["method"] == "wf_scout_loop_dry5"
    assert (_ws(tmp_path) / "d.txt").read_text() == "4.0"


def test_dry_stops_at_round_cap_and_empty_streak_resets(tmp_path, monkeypatch):
    def beh(aid, prompt, jail):
        if aid == "scout":
            jail.write_file(M.WORKLIST_FILE, json.dumps(WL3[:1]))
        elif aid == "critic1":
            jail.write_file(M.WORKLIST_MORE_FILE, "[]")
        elif aid.startswith("critic"):                         # always something new after an empty round
            jail.write_file(M.WORKLIST_MORE_FILE, json.dumps([{"id": f"n{aid}", "description": f"new {aid}"}]))

    seen = _install(monkeypatch, beh)
    s = M.run_wf_scout_loop_dry(None, ItemTask(), "m", tmp_path / "run", "wf")
    assert [a for a, _ in seen] == ["scout", "i1", "critic1", "critic2", "i2", "critic3", "i3", "integrate"]
    assert s["method"] == "wf_scout_loop_dry" and s["config"]["max_dry_rounds"] == 3
    assert s["extra"]["dry_items_added_per_round"] == [0, 1, 1] and s["extra"]["dry_stop"] == "round_cap"


# ---- wf_given:verify -------------------------------------------------------------------------------------------------
def test_given_verify_uses_itemloop_prompts_plus_verifiers(tmp_path, monkeypatch):
    task = ItemTask()

    def beh(aid, prompt, jail):
        if aid == "i1":
            _bump(jail, "a.txt", 3)
        elif aid == "v1":                       # regression: reverted
            jail.write_file("a.txt", "1")

    seen = _install(monkeypatch, beh)
    s = M.run_wf_given_loop_verify(None, task, "m", tmp_path / "run", "wf")
    assert [a for a, _ in seen] == ["i1", "v1", "i2", "v2", "i3", "v3"]       # no scout, no integrate
    for n, (_iid, focus) in enumerate(task.work_items(), start=1):
        assert dict(seen)[f"i{n}"] == M._itemloop_prompt(task, n, 3, [focus])
    assert "adversarial VERIFIER for item `c`" in dict(seen)["v3"] and "- item c.txt" in dict(seen)["v3"]
    assert (_ws(tmp_path) / "a.txt").read_text() == "3.0"
    assert s["method"] == "wf_given_loop_verify" and s["extra"]["worklist_source"] == "given" and s["extra"]["scout_parse"] is None
    assert s["extra"]["verifiers"][0]["changed"] and s["extra"]["verifiers"][0]["kept"] is False


def test_spend_limit_stops_the_workflow(tmp_path, monkeypatch):
    seen = []

    def fake(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        seen.append(agent_id)
        if agent_id == "scout":
            jail.write_file(M.WORKLIST_FILE, json.dumps(WL3))
            jail.snapshot_commit("scout")
        return {"stop_reason": "spend_limit: x" if agent_id == "i2" else "natural", "turns": 1, "final_text": ""}

    monkeypatch.setattr(M, "run_agent_session", fake)
    s = M.run_wf_scout_loop_dry(None, ItemTask(), "m", tmp_path / "run", "wf")
    assert seen == ["scout", "i1", "i2"] and s["stop_reason"].startswith("spend_limit")


# ---- dispatch ----------------------------------------------------------------------------------------------------------
def test_dispatch_workflow_specs(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_exp.py"
    spec = importlib.util.spec_from_file_location("run_exp_wf_under_test", path)
    run_exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_exp)
    got: list = []
    monkeypatch.setattr(run_exp, "get_task", lambda name: name)
    for fn in ("run_wf_scout_loop", "run_wf_scout_loop_verify", "run_wf_scout_loop_dry", "run_wf_given_loop_verify"):
        monkeypatch.setattr(run_exp, fn, lambda *a, _fn=fn, **kw: got.append((_fn, kw)) or {})
    for sp in ("wf_scout:loop", "wf_scout:verify", "wf_scout:dry", "wf_scout:dry:5", "wf_given:verify"):
        run_exp.dispatch_method(None, "t", "m", sp, Path("/nonexistent"), "r")
    assert got == [
        ("run_wf_scout_loop", {"effort": "high"}),
        ("run_wf_scout_loop_verify", {"effort": "high"}),
        ("run_wf_scout_loop_dry", {"effort": "high", "max_dry_rounds": 3}),
        ("run_wf_scout_loop_dry", {"effort": "high", "max_dry_rounds": 5}),
        ("run_wf_given_loop_verify", {"effort": "high"}),
    ]
    for bad in ("wf_scout:nope", "wf_given:loop"):
        with pytest.raises(ValueError):
            run_exp.dispatch_method(None, "t", "m", bad, Path("/nonexistent"), "r")
