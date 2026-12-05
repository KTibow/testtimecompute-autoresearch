"""Validity tests for the portfolio tasks: workspace eval_public.py must agree with the host grader, the board must
parse it, and reference solutions must score 100. These guard against generating numbers from a mismeasured task."""

from __future__ import annotations

import glob
import inspect
import json
import re
from pathlib import Path

import pytest

from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.evals.reverse_engineer_v2 import ITEMS2
from ttc_autoresearch.harness.board import RogueBlackboard
from ttc_autoresearch.jail import GitJail

REF_KERNELS = Path(__file__).parent / "data" / "superopt_v2_reference"


def _jail(tmp_path: Path, task) -> GitJail:
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    return j


def _eval_public(j: GitJail) -> dict:
    r = j.exec("python3 eval_public.py", timeout_s=60.0)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout)


def _re_reference_files() -> dict[str, str]:
    out = {}
    for n, (fn, *_r) in ITEMS2.items():
        src = inspect.getsource(fn)
        src = re.sub(r"^def \w+\(", f"def {n}(", src, count=1)
        out[n] = src
    return out


def test_reverse_engineer_v3_eval_public_matches_host(tmp_path):
    task = get_task("reverse_engineer_v3")
    j = _jail(tmp_path, task)
    # starter: everything 0
    assert _eval_public(j)["public_score"] == 0.0
    assert task.grade(j).hidden_score == 0.0

    ref = _re_reference_files()
    names = list(ITEMS2)
    # mixed solution: first 10 correct, one wrong rule, one syntax error, one infinite loop, rest stubs
    for n in names[:10]:
        j.write_file(f"solutions/{n}.py", ref[n])
    j.write_file(f"solutions/{names[10]}.py", f"def {names[10]}(xs):\n    return sum(xs)\n")
    j.write_file(f"solutions/{names[11]}.py", f"def {names[11]}(xs)\n    return 1\n")
    j.write_file(f"solutions/{names[12]}.py", f"def {names[12]}(xs):\n    while True:\n        pass\n")
    pub = _eval_public(j)
    ev = task.grade(j)
    assert ev.valid
    assert abs(pub["public_score"] - ev.public_score) < 0.01, (pub["public_score"], ev.public_score)
    assert pub["solved"] == 10
    assert 30 < ev.hidden_score < 45  # 10/24 correct ~ 41.7

    for n in names:
        j.write_file(f"solutions/{n}.py", ref[n])
    pub = _eval_public(j)
    ev = task.grade(j)
    assert pub["public_score"] == 100.0 and pub["all_ok"]
    assert ev.public_score == pytest.approx(100.0) and ev.hidden_score == pytest.approx(100.0)

    # board artifact verification parses the JSON score
    board = RogueBlackboard(tmp_path / "arts")
    board.publish_artifact("a1", j, "all", "reference")
    art = board.artifacts[-1]
    assert getattr(art, "public_score", None) == pytest.approx(100.0), vars(art)


def test_superopt_v3_eval_public_matches_host(tmp_path):
    task = get_task("superopt_v3")
    j = _jail(tmp_path, task)
    assert _eval_public(j)["public_score"] == 0.0
    refs = sorted(glob.glob(str(REF_KERNELS / "*.s")))
    assert len(refs) == 16
    # mixed: half the kernels correct, one wrong
    for p in refs[:8]:
        j.write_file(f"kernels/{Path(p).name}", Path(p).read_text())
    j.write_file(f"kernels/{Path(refs[8]).name}", "r = add x, 1\nret r\n")
    pub = _eval_public(j)
    ev = task.grade(j)
    assert abs(pub["public_score"] - ev.public_score) < 0.01, (pub["public_score"], ev.public_score)
    assert ev.hidden_score == pytest.approx(100 * 8 / 16)
    for p in refs:
        j.write_file(f"kernels/{Path(p).name}", Path(p).read_text())
    pub = _eval_public(j)
    ev = task.grade(j)
    assert pub["public_score"] == pytest.approx(100.0) and pub["all_ok"]
    assert ev.hidden_score == pytest.approx(100.0)
    board = RogueBlackboard(tmp_path / "arts")
    board.publish_artifact("a1", j, "all", "reference")
    assert getattr(board.artifacts[-1], "public_score", None) == pytest.approx(100.0)
