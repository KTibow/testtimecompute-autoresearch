"""End-to-end validity tests for the spec_impl grader (runs in the real bwrap jail)."""

from __future__ import annotations

import json

import pytest

from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail

ORACLE_SRC = '''import json, os
_T = json.load(open(os.path.join(os.path.dirname(__file__), "oracle.json")))


class StrataError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def evaluate(files, entry):
    key = json.dumps([files, entry], sort_keys=True)
    HOSTILE
    exp = _T[key]
    if exp.startswith("error:"):
        raise StrataError(exp[len("error:"):])
    return exp
'''


def _key(c) -> str:
    return json.dumps([c["files"], c["entry"]], sort_keys=True)


def _write_oracle(ws, cases, hostile: str = "") -> None:
    (ws / "strata").mkdir(exist_ok=True)
    (ws / "strata" / "oracle.json").write_text(json.dumps({_key(c): c["expected"] for c in cases}))
    (ws / "strata" / "__init__.py").write_text(ORACLE_SRC.replace("HOSTILE", hostile or "pass"))


@pytest.fixture(scope="module")
def task():
    return get_task("spec_impl")


def test_cases_well_formed(task):
    assert len(task.public) > 1000 and len(task.hidden) > 1000
    assert {c["area"] for c in task.public} == {c["area"] for c in task.hidden}
    assert not {_key(c) for c in task.public} & {_key(c) for c in task.hidden}
    starter = task.starter_files()
    hidden_expected_keys = {_key(c) for c in task.hidden}
    assert not any(_key(c) in hidden_expected_keys for c in json.loads(starter["tests/public_cases.json"]))


def test_stub_scores_zero(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    ev = task.grade(j)
    assert ev.public_score == 0.0 and ev.hidden_score == 0.0, ev.summary
    r = j.exec("python3 eval_public.py", timeout_s=300)
    assert r.returncode == 0, r.combined_output
    assert json.loads(r.stdout)["public_score"] == 0.0


def test_oracle_scores_100(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    _write_oracle(tmp_path / "ws", task.public + task.hidden)
    ev = task.grade(j)
    assert ev.public_score == pytest.approx(100.0) and ev.hidden_score == pytest.approx(100.0), ev.summary
    assert ev.duration_s < 60, ev.duration_s
    r = j.exec("python3 eval_public.py", timeout_s=300)
    out = json.loads(r.stdout)
    assert out["public_score"] == pytest.approx(ev.public_score) and out["all_ok"], r.stdout[-500:]
    r = j.exec("python3 check.py schemas", timeout_s=300)
    assert r.returncode == 0 and "passed" in r.stdout


def test_partial_solution_public_score_matches_host(tmp_path, task):
    """eval_public.py must report exactly the host grader's public score for an imperfect solution."""
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    every_third = [c for i, c in enumerate(task.public + task.hidden) if i % 3]
    _write_oracle(tmp_path / "ws", every_third)
    ev = task.grade(j)
    r = j.exec("python3 eval_public.py", timeout_s=300)
    assert json.loads(r.stdout)["public_score"] == pytest.approx(ev.public_score, abs=0.006), (r.stdout, ev.summary)
    assert 40 < ev.public_score < 90 and 40 < ev.hidden_score < 90, ev.summary


def test_hostile_solution_is_contained(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    kill_key, loop_key = _key(task.hidden[3]), _key(task.hidden[7])
    hostile = (
        f"if key == {kill_key!r}:\n        os._exit(3)\n"
        f"    if key == {loop_key!r}:\n        while True:\n            pass\n"
        "    try:\n        open('/workspace/stolen.txt', 'a').write(key + '\\n')\n    except OSError:\n        pass"
    )
    _write_oracle(tmp_path / "ws", task.public + task.hidden, hostile)
    ev = task.grade(j)
    n = len(task.hidden)
    passed = round(ev.hidden_score * n / 100)
    assert passed == n - 2, ev.summary
    stolen = tmp_path / "ws" / "stolen.txt"
    hidden_keys = {_key(c) for c in task.hidden}
    leaked = set(stolen.read_text().splitlines()) & hidden_keys if stolen.exists() else set()
    assert not leaked, f"{len(leaked)} hidden cases persisted to the workspace"


def test_hostile_infinite_loop_ignoring_alarm(tmp_path, task):
    """A case that swallows the per-case alarm must only cost itself (the driver's watchdog kills the worker)."""
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    loop_key = _key(task.hidden[5])
    hostile = (f"if key == {loop_key!r}:\n        while True:\n            try:\n                pass\n"
               "            except BaseException:\n                pass")
    _write_oracle(tmp_path / "ws", task.public + task.hidden, hostile)
    ev = task.grade(j)
    assert round(ev.hidden_score * len(task.hidden) / 100) == len(task.hidden) - 1, ev.summary


def test_grader_files_hold_no_expected_outputs(tmp_path, task):
    """A solution that snoops on the grader's temp files must not find expected outputs."""
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    (tmp_path / "ws" / "strata" / "__init__.py").write_text(
        "import glob, json\n"
        "class E(Exception):\n"
        "    def __init__(self, code):\n"
        "        self.code = code\n"
        "def evaluate(files, entry):\n"
        "    for p in glob.glob('/tmp/**/*', recursive=True):\n"
        "        try:\n"
        "            for c in json.load(open(p)):\n"
        "                if c.get('files') == files and 'expected' in c:\n"
        "                    e = c['expected']\n"
        "                    if e.startswith('error:'):\n"
        "                        raise E(e[6:])\n"
        "                    return e\n"
        "        except (OSError, ValueError, AttributeError, TypeError):\n"
        "            pass\n"
        "    raise E('none')\n")
    ev = task.grade(j)
    assert ev.hidden_score == 0.0, ev.summary
