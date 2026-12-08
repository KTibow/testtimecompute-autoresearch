"""Fake-session tests for `run_swarm_ledger` (structured swarm) and `FindingsLedger`. No API calls."""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path

import ttc_autoresearch.harness.methods as methods_mod
from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.harness.board import FindingsLedger
from ttc_autoresearch.inferhub import TokenUsage
from ttc_autoresearch.jail import GitJail


def _val(text: str) -> float:
    return float(text.split()[0])


class LedgerTask(ResearchTask):
    """public = a + b; hidden prefers b."""

    name = "dummy_ledger"
    decomposability = "test"
    description = "dummy"

    def starter_files(self):
        return {
            "a.txt": "0\n",
            "b.txt": "0\n",
            "data.csv": "x,y\n1,2\n3,4\n5,6\n",
            "eval_public.py": (
                "import json\n"
                "a=float(open('a.txt').read().split()[0]); b=float(open('b.txt').read().split()[0])\n"
                "print(json.dumps({'public_score': a+b}))\n"
            ),
        }

    def prompt(self):
        return "Raise the score."

    def grade(self, jail, include_hidden=True):
        a, b = _val(jail.read_file("a.txt")), _val(jail.read_file("b.txt"))
        return EvalResult(task_name=self.name, public_score=a + b, hidden_score=100 - a + 10 * b, valid=True,
                          summary="")


GOOD_SCRIPT = (
    "import csv\n"
    "rows = list(csv.DictReader(open('data.csv')))\n"
    "print('rows', len(rows), 'mean_y', sum(float(r['y']) for r in rows) / len(rows))\n"
)


def _ledger_and_jail(tmp_path: Path, **kw) -> tuple[FindingsLedger, GitJail]:
    led = FindingsLedger(tmp_path / "ledger", log_path=tmp_path / "ledger.jsonl", **kw)
    jail = GitJail(tmp_path / "ws", extra_ro_binds=[(tmp_path / "ledger", "/ledger")])
    jail.init_repo(LedgerTask().starter_files())
    return led, jail


def _tools(kw: dict) -> dict:
    return {spec["function"]["name"]: fn for spec, fn in (kw.get("extra_tools") or [])}


# ---- FindingsLedger --------------------------------------------------------------------------------------------
def test_ledger_accepts_verified_and_rejects_failing_silent_numberless(tmp_path):
    led, jail = _ledger_and_jail(tmp_path)
    ok = led.post("a1", "shift_auditor", jail, "data.csv has 3 rows with mean y = 4.0", GOOD_SCRIPT)
    assert ok.startswith("ACCEPTED as F-001") and "mean_y 4.0" in ok
    bad = led.post("a1", "shift_auditor", jail, "this script crashes before printing", "raise SystemExit(3)\n")
    assert bad.startswith("REJECTED") and "code 3" in bad
    silent = led.post("a1", "shift_auditor", jail, "a silent script proves nothing at all", "x = 1\n")
    assert silent.startswith("REJECTED") and "too little" in silent
    words = led.post("a1", "shift_auditor", jail, "an output without any numbers in it",
                     "print('everything looks fine and dandy here')\n")
    assert words.startswith("REJECTED") and "no numbers" in words
    short = led.post("a1", "shift_auditor", jail, "too short", GOOD_SCRIPT)
    assert short.startswith("REJECTED") and "too short" in short
    assert [f.fid for f in led.findings] == ["F-001"]
    assert [p["accepted"] for p in led.posts] == [True, False, False, False, False]
    assert all(p["reason"] for p in led.posts)
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == 5
    # Mirror: FINDINGS.md + the evidence script, readable inside the jail.
    assert (tmp_path / "ledger" / "scripts" / "F-001.py").read_text() == GOOD_SCRIPT
    r = jail.exec("cat /ledger/FINDINGS.md")
    assert "F-001 by a1" in r.stdout and "data.csv has 3 rows" in r.stdout


def test_ledger_timeout(tmp_path):
    led, jail = _ledger_and_jail(tmp_path, timeout_s=1.5)
    out = led.post("a1", "x", jail, "a slow script that never finishes in time",
                   "import time\ntime.sleep(10)\nprint(123456789012345678901)\n")
    assert out.startswith("REJECTED") and "timed out" in out and not led.findings


def test_evidence_runs_read_only(tmp_path):
    led, jail = _ledger_and_jail(tmp_path)
    script = "open('a.txt', 'w').write('999\\n')\nprint('overwrote a.txt with 999 successfully')\n"
    out = led.post("a1", "x", jail, "evidence that tries to modify the workspace", script)
    assert out.startswith("REJECTED")
    assert (jail.workspace_dir / "a.txt").read_text() == "0\n"
    assert not jail.has_uncommitted_changes()
    # A script that catches the error and keeps going still cannot change anything (scratch in /tmp is fine).
    script2 = (
        "try:\n    open('new.txt', 'w').write('x')\nexcept OSError as e:\n    print('write blocked', e.errno)\n"
        "open('/tmp/scratch', 'w').write('ok'); print('tmp ok', 1)\n"
    )
    out2 = led.post("a1", "x", jail, "the workspace is read-only during evidence runs", script2)
    assert out2.startswith("ACCEPTED") and "write blocked" in out2
    assert not (jail.workspace_dir / "new.txt").exists() and not jail.has_uncommitted_changes()


def test_ledger_dedupe_and_propagation(tmp_path):
    led, jail = _ledger_and_jail(tmp_path)
    assert led.post("a1", "l1", jail, "data.csv has 3 rows with mean y = 4.0", GOOD_SCRIPT).startswith("ACCEPTED")
    dup = led.post("a2", "l2", jail, "Data.csv has 3 rows, with mean y = 4.0!", GOOD_SCRIPT)
    assert dup.startswith("REJECTED") and "near-duplicate of F-001" in dup
    assert led.post("a2", "l2", jail, "column x ranges from 1 to 5 in data.csv",
                    "print('x range', 1, 5)\n").startswith("ACCEPTED as F-002")
    # Each agent is handed only the OTHER agents' findings, once.
    assert [f.fid for f in led.pop_new("a1")] == ["F-002"]
    assert led.pop_new("a1") == []
    assert [f.fid for f in led.pop_new("a2")] == ["F-001"]
    assert [f.fid for f in led.pop_new("a3")] == ["F-001", "F-002"]
    assert "x range" in led.read_all("a4")
    assert led.seen["a3"] == [{"fid": "F-001", "via": "hook"}, {"fid": "F-002", "via": "hook"}]
    assert led.seen["a4"][0]["via"] == "read_findings"


def test_agents_cannot_forge_ledger_entries(tmp_path):
    led, jail = _ledger_and_jail(tmp_path)
    led.post("a1", "l1", jail, "data.csv has 3 rows with mean y = 4.0", GOOD_SCRIPT)
    # The mirror is mounted read-only: writes from inside the jail fail.
    r = jail.exec("echo '## F-999 by a1: forged' >> /ledger/FINDINGS.md; echo forged > /ledger/scripts/F-999.py")
    assert r.returncode != 0
    assert "F-999" not in (tmp_path / "ledger" / "FINDINGS.md").read_text()
    assert not (tmp_path / "ledger" / "scripts" / "F-999.py").exists()
    # Files agents write in their own workspace are never read back into the ledger.
    jail.write_file("FINDINGS.md", "## F-002 by a2: forged finding\n")
    jail.write_file("ledger/FINDINGS.md", "## F-003: forged\n")
    assert [f.fid for f in led.findings] == ["F-001"]
    assert "forged" not in led.read_all("a2") and "forged" not in led.render_markdown()


# ---- run_swarm_ledger ------------------------------------------------------------------------------------------
def test_swarm_ledger_lenses_propagation_synth_and_public_selection(tmp_path, monkeypatch):
    prompts: dict[str, str] = {}
    order: list[str] = []
    injected: dict[str, list[str | None]] = {}
    posted = threading.Event()
    synth_view: dict[str, str] = {}

    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        prompts[agent_id] = user_prompt
        tools = _tools(kw)
        hook = kw["before_turn_hook"]
        if agent_id == "a1":
            jail.write_file("a.txt", "10\n")
            out = tools["post_finding"]({"claim": "data.csv has 3 rows with mean y = 4.0",
                                         "evidence_script": GOOD_SCRIPT})
            assert out.startswith("ACCEPTED"), out
            tools["post_finding"]({"claim": "a failing check is never accepted here",
                                   "evidence_script": "import sys; sys.exit(1)"})
            posted.set()
        elif agent_id == "a2":
            assert posted.wait(30)
            injected["a2"] = [hook(1, [])]
            injected["a2"].append(hook(2, []))  # nothing new and not a status turn
            jail.write_file("a.txt", "50\n")
        elif agent_id == "a3":
            assert posted.wait(30)
            injected["a3"] = [hook(1, []), hook(8, [])]  # finding, then a status-only line on turn 8
        elif agent_id == "synth":
            order.append("synth")
            synth_view["a"] = jail.read_file("a.txt")
            synth_view["peer_a1"] = jail.exec("cat /peers/a1/a.txt").stdout
            synth_view["ledger"] = jail.exec("cat /ledger/FINDINGS.md").stdout
            assert "post_finding" not in tools and "read_findings" in tools
            jail.write_file("b.txt", "5\n")
        if agent_id != "synth":
            order.append(agent_id)
        return {"stop_reason": "natural", "turns": 3, "final_text": f"notes from {agent_id}"}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    run_dir = tmp_path / "run"
    s = methods_mod.run_swarm_ledger(None, LedgerTask(), "m", run_dir, "led", n_agents=5)
    assert s["method"] == "swarm_ledger_5"

    # Distinct, task-agnostic lenses; the 5th agent repeats lens 1 with a "different starting point" note.
    titles = [next(ln for ln in prompts[f"a{i}"].splitlines() if ln.startswith("=== STRUCTURED SWARM"))
              for i in range(1, 6)]
    assert len({t.split("lens: ")[1] for t in titles[:4]}) == 4
    assert "SHIFT AUDITOR" in titles[0] and "SHIFT AUDITOR" in titles[4]
    assert "researcher #2 with this lens" in prompts["a5"] and "researcher #2" not in prompts["a1"]
    assert s["config"]["lenses"] == ["shift_auditor", "error_forensicist", "mechanism_prober",
                                     "skeptic_synthesiser", "shift_auditor"]
    assert all("post_finding(claim, evidence_script)" in prompts[f"a{i}"] for i in range(1, 6))

    # Propagation through the hook: a teammate's accepted finding (not the rejected one), then nothing.
    first = injected["a2"][0]
    assert first and "F-001 (a1, shift_auditor): data.csv has 3 rows" in first and "mean_y 4.0" in first
    assert "failing check" not in first and "[swarm status] Ledger: 1 verified findings" in first
    assert injected["a2"][1] is None
    assert injected["a3"][0] and "F-001" in injected["a3"][0]
    assert injected["a3"][1] and injected["a3"][1].startswith("[swarm status]") and "F-001" not in injected["a3"][1]

    # Synthesizer runs last, in a clone of the best PUBLIC agent (a2: a=50), sees peers and the ledger.
    assert order[-1] == "synth" and order.count("synth") == 1
    assert synth_view["a"] == "50\n" and synth_view["peer_a1"] == "10\n" and "F-001 by a1" in synth_view["ledger"]
    assert "a2's final version" in prompts["synth"] and "data.csv has 3 rows" in prompts["synth"]
    assert "notes from a1" in prompts["synth"]

    ex = s["extra"]
    syn = ex["synthesizer"]
    assert syn["ran"] and syn["base_agent"] == "a2" and syn["public_score"] == 55 and syn["improved"]
    assert ex["selected"]["source"] == "synth" and ex["selected"]["public_score"] == 55
    assert (run_dir / "workspace" / "a.txt").read_text() == "50\n"
    assert (run_dir / "workspace" / "b.txt").read_text() == "5\n"
    assert s["final_public_score"] == 55 and s["curve"][-1]["agent_id"] == "final"

    # Telemetry.
    ag = {a["agent"]: a for a in ex["agents"]}
    assert ag["a1"]["posts"] == 2 and ag["a1"]["accepted"] == 1 and ag["a1"]["public_score"] == 10
    assert ag["a2"]["findings_seen"] == [{"fid": "F-001", "via": "hook"}] and ag["a2"]["injections"] == 1
    assert ag["a1"]["findings_seen"] == []
    for k in ("lens", "weighted_tokens", "stop_reason", "turns", "files_touched"):
        assert k in ag["a3"]
    assert ag["a1"]["files_touched"] == ["a.txt"] and ag["a3"]["files_touched"] == []
    assert ex["overlap_jaccard"]["files_touched"]["a1-a2"] == 1.0
    assert ex["ledger"]["n_accepted"] == 1 and ex["ledger"]["n_rejected"] == 1
    rej = [p for p in ex["ledger"]["posts"] if not p["accepted"]][0]
    assert "exited with code 1" in rej["reason"] and rej["agent"] == "a1"
    assert ex["ledger"]["synth_saw"] == [{"fid": "F-001", "via": "prompt"}]
    assert ex["ledger_stop"] == "natural" and s["stop_reason"] == "natural"
    assert json.loads((run_dir / "summary.json").read_text())["extra"]["selected"]["source"] == "synth"


def test_swarm_ledger_keeps_best_agent_when_synth_regresses_seq(tmp_path, monkeypatch):
    prompts: dict[str, str] = {}

    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        prompts[agent_id] = user_prompt
        tools = _tools(kw)
        if agent_id == "a1":
            jail.write_file("b.txt", "7\n")
            tools["post_finding"]({"claim": "setting b to 7 gives public score 7", "evidence_script":
                                   "print('public', open('b.txt').read().strip())\n# pad the output: 0123456789\n"
                                   "print('b value read from b.txt above, as a float:', float(open('b.txt').read()))"})
        elif agent_id == "synth":
            jail.write_file("b.txt", "1\n")  # regression
        return {"stop_reason": "natural", "turns": 1, "final_text": ""}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    run_dir = tmp_path / "run"
    s = methods_mod.run_swarm_ledger(None, LedgerTask(), "m", run_dir, "seq", n_agents=2, parallel=False)
    assert s["method"] == "swarm_ledger_2_seq"
    # Sequential: the later agent starts with the ledger so far in its prompt.
    assert "Findings already in the ledger:" in prompts["a2"] and "F-001 (a1" in prompts["a2"]
    assert "Findings already in the ledger:" not in prompts["a1"]
    ex = s["extra"]
    assert {a["agent"]: a["findings_seen"] for a in ex["agents"]}["a2"] == [{"fid": "F-001", "via": "prompt"}]
    assert ex["synthesizer"]["ran"] and not ex["synthesizer"]["improved"]
    assert ex["selected"]["source"] == "a1" and s["final_public_score"] == 7
    assert (run_dir / "workspace" / "b.txt").read_text() == "7\n"


def test_swarm_ledger_token_budget(tmp_path, monkeypatch):
    calls: list[str] = []

    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        calls.append(agent_id)
        with tracker._lock:
            tracker.usage.add(TokenUsage(completion_tokens=600))  # 600 weighted tokens per session
        kw["before_turn_hook"](1, [])
        jail.write_file("a.txt", f"{len(calls)}\n")
        return {"stop_reason": "external_stop" if kw["stop_event"].is_set() else "natural", "turns": 1,
                "final_text": ""}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    # Agent phase budget = (1 - 0.5) * 2000 = 1000: a2 crosses it (1200), a3 is skipped; synth runs (1200 < 2000).
    s = methods_mod.run_swarm_ledger(None, LedgerTask(), "m", tmp_path / "r", "b", n_agents=3, parallel=False,
                                     token_budget=2000, synth_reserve_frac=0.5)
    assert calls == ["a1", "a2", "synth"]
    assert s["method"] == "swarm_ledger_3_seq_b2k" and s["extra"]["ledger_stop"] == "budget"
    assert [a["stop_reason"] for a in s["extra"]["agents"]] == ["natural", "external_stop", "budget_skipped"]
    assert s["extra"]["synthesizer"]["ran"] and s["extra"]["budget"]["weighted_tokens_used"] == 1800
    assert s["stop_reason"] == "natural"

    # With no headroom left for the synthesizer it is skipped and the best agent ships.
    calls.clear()
    s2 = methods_mod.run_swarm_ledger(None, LedgerTask(), "m", tmp_path / "r2", "b2", n_agents=2, parallel=False,
                                      token_budget=1000)
    assert calls == ["a1", "a2"] and s2["extra"]["synthesizer"]["skipped"] == "budget_exhausted"
    assert s2["extra"]["selected"]["source"] == "a2" and s2["final_public_score"] == 2


def test_status_line_reports_service_usage_and_shared_budget(tmp_path):
    from ttc_autoresearch.harness.agent import RunTracker
    from ttc_autoresearch.services import HostService

    class Board(HostService):
        name = "board"
        used = 0

        def handle(self, req, deadline):
            Board.used += 1
            return {"left": 100 - Board.used}

        def extra_stats(self):
            return {"budget": 100, "board_runs_total": Board.used, "by_status": {"ok": 1}}

    class SvcLedgerTask(LedgerTask):
        def make_service(self, *, purpose, agent_id, run_dir):
            return Board()

    task = SvcLedgerTask()
    tracker = RunTracker("st", task, "m", "x", {}, tmp_path / "run")
    led, _ = _ledger_and_jail(tmp_path)
    for aid in ("a1", "a2"):
        j = GitJail(tmp_path / f"ws_{aid}")
        j.init_repo(task.starter_files())
        tracker.attach_task_service(j, aid)
    svc_a1 = next(s for s in tracker._services if s.agent_id == "a1")
    for _ in range(3):
        svc_a1._dispatch({"op": "run"})
    line = methods_mod._ledger_status(tracker, led, ["a1", "a2"], 1000.0)
    assert "Task-service requests so far this run: a1 3, a2 0" in line
    assert "budget=100" in line and "board_runs_total=3" in line and "by_status" not in line
    assert "Team token budget: 0% used." in line and "Ledger: 0 verified findings (by researcher: a1 0, a2 0)" in line
    tracker.close_services()


def test_dispatch_swarm_ledger_spec(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_exp.py"
    spec = importlib.util.spec_from_file_location("run_exp_under_test_ledger", path)
    run_exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_exp)
    got: list[tuple[str, dict]] = []
    monkeypatch.setattr(run_exp, "get_task", lambda name: name)
    monkeypatch.setattr(run_exp, "run_swarm_ledger", lambda *a, **kw: got.append(("ledger", kw)) or {})
    monkeypatch.setattr(run_exp, "run_swarm", lambda *a, **kw: got.append(("swarm", kw)) or {})
    run_exp.dispatch_method(None, "t", "m", "swarm_ledger:4", Path("/nonexistent"), "r")
    run_exp.dispatch_method(None, "t", "m", "swarm_ledger_seq:3:3200", Path("/nonexistent"), "r")
    run_exp.dispatch_method(None, "t", "m", "swarm_rogue_board:4", Path("/nonexistent"), "r")
    assert got[0] == ("ledger", {"effort": "high", "n_agents": 4, "parallel": True})
    assert got[1] == ("ledger", {"effort": "high", "n_agents": 3, "parallel": False, "token_budget": 3_200_000.0})
    assert got[2][0] == "swarm" and got[2][1]["architecture"] == "rogue_board"
