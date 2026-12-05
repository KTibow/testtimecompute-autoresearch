"""End-to-end validity tests for the jq_full grader (real bwrap jail)."""

from __future__ import annotations

import json

import pytest

from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail


def _oracle(cases, hostile=False):
    table = {json.dumps([c["argv"], c["stdin"]]): [c["expected_stdout"], c["expected_exit"]] for c in cases}
    src = ["import json, os", f"_T = json.loads({json.dumps(json.dumps(table))})",
           "def main(argv, stdin_text, env):", "    key = json.dumps([argv, stdin_text])"]
    if hostile:
        src += [f"    if key == {json.dumps([cases[1]['argv'], cases[1]['stdin']])!r}: os._exit(4)",
                f"    if key == {json.dumps([cases[4]['argv'], cases[4]['stdin']])!r}:", "        while True: pass",
                "    try:", "        open('/workspace/stolen.txt', 'a').write(key + '\\n')", "    except OSError:", "        pass",
                "    print('noise on stdout must not break the runner')"]
    src += ["    out, code = _T[key]", "    return out, code"]
    return "\n".join(src) + "\n"


@pytest.fixture(scope="module")
def task():
    return get_task("jq_full")


def test_stub_low_and_public_matches(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    ev = task.grade(j)
    trivially = sum(1 for c in task.hidden if c["expected_stdout"] == "" and c["expected_exit"] == 2)
    assert ev.hidden_score == pytest.approx(100.0 * trivially / len(task.hidden))
    r = j.exec("python3 eval_public.py", timeout_s=600)
    assert json.loads(r.stdout)["public_score"] == pytest.approx(ev.public_score, abs=0.01), r.combined_output


def test_oracle_100(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("jqpy/__init__.py", _oracle(task.public + task.hidden))
    ev = task.grade(j)
    assert ev.public_score == pytest.approx(100.0) and ev.hidden_score == pytest.approx(100.0), ev.summary
    assert json.loads(j.exec("python3 eval_public.py", timeout_s=600).stdout)["public_score"] == pytest.approx(100.0)


def test_hostile_contained(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    hid = sorted(task.hidden, key=lambda c: c["id"])
    j.write_file("jqpy/__init__.py", _oracle(hid + task.public, hostile=True))
    ev = task.grade(j)
    n = round(ev.hidden_score * len(task.hidden) / 100)
    assert len(task.hidden) - 2 <= n <= len(task.hidden), ev.summary
    stolen = tmp_path / "ws" / "stolen.txt"
    pub_keys = {json.dumps([c["argv"], c["stdin"]]) for c in task.public}
    leaked = (set(stolen.read_text().splitlines()) - pub_keys) if stolen.exists() else set()
    assert not leaked
