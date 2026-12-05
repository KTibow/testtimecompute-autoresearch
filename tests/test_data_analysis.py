"""Validity tests for the data_analysis task (grader runs on the host; eval_public.py runs in the real bwrap jail)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ttc_autoresearch.evals import data_analysis as da
from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def task():
    return get_task("data_analysis")


def _jail(tmp_path, task) -> GitJail:
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    return j


def _eval_public(j: GitJail) -> dict:
    r = j.exec("python3 eval_public.py", timeout_s=120)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout)


def test_question_bank_shape(task):
    ids = [q["id"] for q in task.questions]
    assert len(ids) == len(set(ids)) and 150 <= len(ids) <= 300
    assert set(task.answers) == set(ids)
    assert 0.24 <= len(task.public) / len(ids) <= 0.32
    for area in {q["area"] for q in task.questions}:  # every area has public and hidden questions
        assert any(q["area"] == area for q in task.public) and any(q["area"] == area for q in task.hidden)
    for q in task.questions:
        assert "Answer:" in q["question"], q["id"]


def test_empty_answers_score_zero(tmp_path, task):
    j = _jail(tmp_path, task)
    ev = task.grade(j)
    assert ev.public_score == 0.0 and ev.hidden_score == 0.0, ev.summary
    out = _eval_public(j)
    assert out["public_score"] == 0.0 and out["all_ok"] is False


def test_oracle_scores_100(tmp_path, task):
    j = _jail(tmp_path, task)
    j.write_file("answers.json", json.dumps(task.answers))
    ev = task.grade(j)
    assert ev.public_score == pytest.approx(100.0) and ev.hidden_score == pytest.approx(100.0), ev.summary
    out = _eval_public(j)
    assert out["public_score"] == pytest.approx(100.0) and out["all_ok"] is True
    r = j.exec("python3 check.py", timeout_s=60)
    assert r.returncode == 0 and "0 public question(s) wrong" in r.stdout, r.combined_output


@pytest.mark.parametrize("content", ["{not json", "[1, 2, 3]", "null", "", "\"answers\"", "{\"R01\": {\"x\": [1]}}"])
def test_malformed_answers_score_zero(tmp_path, task, content):
    j = _jail(tmp_path, task)
    j.write_file("answers.json", content)
    ev = task.grade(j)
    assert ev.public_score == 0.0 and ev.hidden_score == 0.0, ev.summary
    assert _eval_public(j)["public_score"] == 0.0


def test_missing_answers_file(tmp_path, task):
    j = _jail(tmp_path, task)
    j.exec("rm answers.json")
    ev = task.grade(j)
    assert ev.hidden_score == 0.0 and ev.details["error"]
    assert _eval_public(j)["public_score"] == 0.0


def test_eval_public_matches_host_on_partial_answers(tmp_path, task):
    """Half right, some wrong types, some perturbed: the jail evaluator and the host grader must agree exactly."""
    ans = {}
    for i, q in enumerate(task.questions):
        v = task.answers[q["id"]]
        if i % 3 == 0:
            ans[q["id"]] = v
        elif i % 3 == 1 and q["format"]["type"] == "num":
            ans[q["id"]] = v + 5 * 10 ** (-q["format"]["dp"])  # outside tolerance
        elif i % 5 == 2:
            ans[q["id"]] = str(v) if not isinstance(v, (dict, list)) else v
    j = _jail(tmp_path, task)
    j.write_file("answers.json", json.dumps(ans))
    ev = task.grade(j)
    assert 0 < ev.public_score < 100 and 0 < ev.hidden_score < 100
    assert _eval_public(j)["public_score"] == pytest.approx(ev.public_score, abs=1e-3)


def test_tolerance_rules(task):
    ns: dict = {}
    exec(da.GRADING_PY, ns)
    check = ns["check"]
    num2 = {"type": "num", "dp": 2, "unit": "USD"}
    assert check(num2, 601983.96, 601983.96) and check(num2, 601983.96, "601983.97") and check(num2, 601983.96, 601983.95)
    assert not check(num2, 601983.96, 601983.98) and not check(num2, 601983.96, True)
    assert check({"type": "int"}, 12, 12.0) and check({"type": "int"}, 12, "12") and not check({"type": "int"}, 12, 13)
    assert check({"type": "str"}, "CU-101965", " cu-101965 ") and not check({"type": "str"}, "CU-101965", "CU-101966")
    assert check({"type": "list", "ordered": True}, ["A", "B"], ["a", "b"])
    assert not check({"type": "list", "ordered": True}, ["A", "B"], ["B", "A"])
    tab = {"type": "table", "value": {"type": "int"}, "keys": "x"}
    assert check(tab, {"web": 1, "ios": 2}, {"IOS": 2, "web": 1})
    assert not check(tab, {"web": 1, "ios": 2}, {"web": 1, "ios": 2, "android": 0})
    assert not check(tab, {"web": 1, "ios": 2}, {"web": 1, "Web": 1, "ios": 2})


def test_hidden_answers_not_in_workspace(task):
    files = task.starter_files()
    pub = json.loads(files["examples/public_answers.json"])
    assert set(pub) == {q["id"] for q in task.public}
    hidden_ids = {q["id"] for q in task.hidden}
    assert not hidden_ids & set(pub)
    # distinctive hidden answers (large money figures) must not appear in any non-data workspace file
    blob = "".join(v for k, v in files.items() if isinstance(v, str) and not k.startswith("data/"))
    for q in task.hidden:
        v = task.answers[q["id"]]
        if isinstance(v, float) and abs(v) >= 1000:
            assert f"{v:.2f}" not in blob and repr(v) not in blob, q["id"]


def test_generation_is_deterministic():
    """Uncached rebuild reproduces the vendored fingerprint (guards against hash-order / platform drift)."""
    files, answers, _ = da.build(use_cache=False)
    fp = json.loads((da.DATA / "fingerprint.json").read_text())
    got = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())}
    got["answers"] = hashlib.sha256(json.dumps(answers, sort_keys=True).encode()).hexdigest()
    assert got == fp


def test_crosscheck_agrees_with_reference(tmp_path, task):
    """The independently written raw-file solver reproduces every reference answer."""
    ws = tmp_path / "ws"
    for k, v in task.starter_files().items():
        p = ws / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(v if isinstance(v, bytes) else v.encode())
    out = tmp_path / "cross.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "data_analysis_crosscheck.py"), str(ws), str(out)],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    cross = json.loads(out.read_text())
    ns: dict = {}
    exec(da.GRADING_PY, ns)
    res = ns["score"](task.questions, task.answers, cross)
    bad = sorted(k for k, ok in res.items() if not ok)
    assert not bad, f"{len(bad)} disagreements: {bad}"
