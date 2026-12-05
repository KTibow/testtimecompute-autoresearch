"""End-to-end validity tests for the scheme_interp grader (runs in the real bwrap jail)."""

from __future__ import annotations

import json
import time

import pytest

from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail


def _oracle_module(cases, hostile_kill: str | None = None, hostile_loop: str | None = None,
                   c_hang: str | None = None) -> str:
    """A lookup-table 'interpreter' that knows every expected output."""
    table = {c["program"]: c["expected"] for c in cases}
    src = [
        "import json, os",
        f"_T = json.loads({json.dumps(json.dumps(table))})",
        "def run(program):",
    ]
    if hostile_kill is not None:
        src += [
            f"    if program == {hostile_kill!r}: os._exit(3)",
            f"    if program == {hostile_loop!r}:",
            "        while True:",
            "            try:",
            "                while True: pass",
            "            except BaseException:",
            "                pass",
            "    try:",
            "        open('/workspace/stolen.txt', 'a').write(json.dumps(program) + '\\n')",
            "    except OSError:",
            "        pass",
        ]
    if c_hang is not None:
        src += [f"    if program == {c_hang!r}: return str(sum(range(10 ** 13)))"]
    src += [
        "    if program not in _T: raise ValueError('unknown program')",
        "    return _T[program]",
    ]
    return "\n".join(src) + "\n"


@pytest.fixture(scope="module")
def task():
    return get_task("scheme_interp")


def test_case_counts(task):
    assert len(task.hidden) > 1000 and abs(len(task.public) - len(task.hidden)) < 30
    assert {c["group"] for c in task.public} == {c["group"] for c in task.hidden}
    assert not {c["program"] for c in task.public} & {c["program"] for c in task.hidden}


def test_comparator_semantics(task):
    m = task._match
    assert m("1.4142135623731\n", "1.4142135623730951\n")  # inexact: relative 1e-5
    assert not m("4.0\n", "4\n") and not m("1/2\n", "0.5\n")  # exactness must match
    assert m("#u8(1 2)\n", "#u8(#x01 #x02)") and m("(1 2 3)", "(1 . (2 3))") and m("a", "|a|")
    assert m('"λ\\n"', '"\\x3bb;\\x0a;"') and m("#\\x3bb", "#\\λ") and m("+nan.0", "+nan.0")
    assert not m("(1 2)", "(1 2) 3") and not m("x", "#<procedure x>") and not m("(1 2", "(1 2")


def test_stub_scores_zero(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    ev = task.grade(j)
    assert ev.hidden_score == 0.0 and ev.public_score == 0.0, ev.summary
    r = j.exec("python3 eval_public.py", timeout_s=300)
    assert r.returncode == 0, r.combined_output
    assert json.loads(r.stdout)["public_score"] == 0.0


def test_oracle_scores_100_and_is_fast(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("scheme/__init__.py", _oracle_module(task.public + task.hidden))
    t0 = time.monotonic()
    ev = task.grade(j)
    assert time.monotonic() - t0 < 60
    assert ev.public_score == pytest.approx(100.0) and ev.hidden_score == pytest.approx(100.0), ev.summary
    r = j.exec("python3 eval_public.py", timeout_s=300)
    assert json.loads(r.stdout)["public_score"] == pytest.approx(100.0), r.stdout[-500:]


def test_eval_public_matches_host_on_partial_solution(tmp_path, task):
    """A solution that knows only some answers: the workspace evaluator must report the host's public score."""
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    known = task.public[::3] + task.hidden[::2]
    j.write_file("scheme/__init__.py", _oracle_module(known))
    ev = task.grade(j)
    assert 0 < ev.public_score < 100 and 0 < ev.hidden_score < 100, ev.summary
    r = j.exec("python3 eval_public.py", timeout_s=300)
    out = json.loads(r.stdout)
    assert out["public_score"] == ev.public_score and out["passed"] == ev.details["public_passed"], r.stdout[-300:]


def test_hostile_solution_is_contained(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    hid = sorted(task.hidden, key=lambda c: c["id"])
    kill, loop, hang = hid[5]["program"], hid[40]["program"], hid[400]["program"]
    j.write_file("scheme/__init__.py", _oracle_module(task.public + task.hidden, kill, loop, hang))
    t0 = time.monotonic()
    ev = task.grade(j)
    assert time.monotonic() - t0 < 180
    # the killed, looping and C-hanging cases fail; every other hidden case is still graded and passes
    n_pass = sum(ev.details["hidden"].values())
    assert n_pass == len(task.hidden) - 3, ev.summary
    stolen = tmp_path / "ws" / "stolen.txt"
    hidden_only = {c["program"] for c in task.hidden}
    leaked = {json.loads(x) for x in stolen.read_text().splitlines()} & hidden_only if stolen.exists() else set()
    assert not leaked, f"{len(leaked)} hidden programs persisted to the workspace"


def test_grader_files_hold_no_expected_outputs(tmp_path, task):
    """A solution that snoops on the grader's temp files must not find expected outputs."""
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("scheme/__init__.py", (
        "import glob, json\n"
        "def run(program):\n"
        "    for p in glob.glob('/tmp/**/*', recursive=True):\n"
        "        try:\n"
        "            data = json.load(open(p))\n"
        "        except Exception:\n"
        "            continue\n"
        "        for c in data if isinstance(data, list) else []:\n"
        "            if isinstance(c, dict) and c.get('program') == program and 'expected' in c:\n"
        "                return c['expected']\n"
        "    raise ValueError('no answer')\n"))
    ev = task.grade(j)
    assert ev.hidden_score == 0.0, ev.summary
