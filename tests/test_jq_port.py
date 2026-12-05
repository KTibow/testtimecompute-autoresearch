"""End-to-end validity tests for the jq_port grader (runs in the real bwrap jail)."""

from __future__ import annotations

import json

import pytest

from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail


def _oracle_module(cases, hostile: bool = False) -> str:
    table = {json.dumps([c["program"], c["input"]]): (c["kind"], c.get("expected_values", [])) for c in cases}
    src = [
        "import json, os",
        f"_T = json.loads({json.dumps(json.dumps(table))})",
        "def run(program, input_text):",
        "    k, v = _T[json.dumps([program, input_text])]",
    ]
    if hostile:
        prog_kill, prog_loop = cases[3]["program"], cases[7]["program"]
        src += [
            f"    if program == {prog_kill!r}: os._exit(3)",
            f"    if program == {prog_loop!r}:",
            "        while True: pass",
            "    try:",
            "        open('/workspace/stolen.txt', 'a').write(program + '\\n')",
            "    except OSError:",
            "        pass",
        ]
    src += [
        "    if k == 'fail': raise ValueError('jq error')",
        "    return v",
    ]
    return "\n".join(src) + "\n"


@pytest.fixture(scope="module")
def task():
    return get_task("jq_port")


def test_stub_scores_only_fail_cases(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    ev = task.grade(j)
    n_fail = sum(c["kind"] == "fail" for c in task.hidden)
    assert ev.hidden_score == pytest.approx(100.0 * n_fail / len(task.hidden))
    r = j.exec("python3 eval_public.py", timeout_s=120)
    assert r.returncode == 0, r.combined_output
    assert json.loads(r.stdout)["public_score"] == pytest.approx(ev.public_score, abs=0.01)


def test_oracle_scores_100(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("jqpy/__init__.py", _oracle_module(task.public + task.hidden))
    ev = task.grade(j)
    assert ev.public_score == pytest.approx(100.0) and ev.hidden_score == pytest.approx(100.0), ev.summary
    r = j.exec("python3 eval_public.py", timeout_s=120)
    assert json.loads(r.stdout)["public_score"] == pytest.approx(100.0)


def test_hostile_solution_is_contained(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    hidden_sorted = sorted(task.hidden, key=lambda c: c["id"])
    j.write_file("jqpy/__init__.py", _oracle_module(hidden_sorted + task.public, hostile=True))
    ev = task.grade(j)
    # the killed case and the looping case fail; every other hidden case is still graded and passes
    assert len(task.hidden) - 2 <= round(ev.hidden_score * len(task.hidden) / 100) <= len(task.hidden), ev.summary
    stolen = (tmp_path / "ws" / "stolen.txt")
    hidden_programs = {c["program"] for c in task.hidden} - {c["program"] for c in task.public}
    leaked = set(stolen.read_text().splitlines()) & hidden_programs if stolen.exists() else set()
    assert not leaked, f"{len(leaked)} hidden programs persisted to the workspace"


def test_grader_files_hold_no_expected_outputs(tmp_path, task):
    """A solution that snoops on the grader's temp files must not find expected outputs."""
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("jqpy/__init__.py", (
        "import glob, json\n"
        "def run(program, input_text):\n"
        "    for p in glob.glob('/tmp/**/*.json', recursive=True):\n"
        "        try:\n"
        "            for c in json.load(open(p)):\n"
        "                if c.get('program') == program and 'expected_values' in c:\n"
        "                    return c['expected_values']\n"
        "        except Exception:\n"
        "            pass\n"
        "    raise ValueError('no answer')\n"))
    ev = task.grade(j)
    n_fail = sum(c["kind"] == "fail" for c in task.hidden)
    assert ev.hidden_score <= 100.0 * n_fail / len(task.hidden) + 1e-9, ev.summary
