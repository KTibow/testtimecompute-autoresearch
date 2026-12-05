"""Verify all 4 research tasks: starter baselines, grading speed, calibration, and tamper resistance."""

from __future__ import annotations

import json
import pytest
from ttc_autoresearch.evals.registry import TASKS
from ttc_autoresearch.jail import GitJail


@pytest.mark.parametrize("task_name", list(TASKS.keys()))
def test_starter_task_grades_cleanly(tmp_path, task_name):
    task = TASKS[task_name]
    jail = GitJail(tmp_path / task_name)
    jail.init_repo(task.starter_files())

    # 1. Agent-facing eval_public.py runs cleanly
    files = task.starter_files()
    if "eval_public.py" in files:
        r_pub = jail.exec("python3 eval_public.py", timeout_s=45.0)
        assert r_pub.returncode == 0, f"{task_name} eval_public failed: {r_pub.combined_output}"
        pub_json = json.loads(r_pub.stdout)
        assert "public_score" in pub_json
    else:  # portfolio tasks ship a human-readable check.py instead
        r_pub = jail.exec("python3 check.py", timeout_s=45.0)
        assert r_pub.returncode == 0, f"{task_name} check.py failed: {r_pub.combined_output}"

    # 2. Host canonical grader runs cleanly and quickly
    ev = task.grade(jail, include_hidden=True)
    print(f"\n[{task_name}] dt={ev.duration_s:.2f}s | {ev.summary}")
    assert ev.duration_s < 25.0, f"{task_name} grading too slow: {ev.duration_s:.2f}s"
    assert "grader_error" not in ev.summary, ev.summary
    # Starter baseline should be near 0 (plenty of headroom!)
    assert ev.public_score <= 15.0, f"{task_name} starter public_score too high: {ev.public_score}"
    assert ev.hidden_score <= 15.0, f"{task_name} starter hidden_score too high: {ev.hidden_score}"


def test_minidb_blocks_sqlite3(tmp_path):
    task = TASKS["mini_db"]
    jail = GitJail(tmp_path / "cheat_db")
    jail.init_repo(task.starter_files())
    jail.write_file("minidb/engine.py", "import sqlite3\nclass MiniDBError(Exception): pass\nclass MiniDB:\n  def __init__(self, path=None): pass\n  def execute(self, s, p=None): return []\n  def close(self): pass\n")
    ev = task.grade(jail, include_hidden=True)
    assert ev.public_score == 0.0 and ev.hidden_score == 0.0
