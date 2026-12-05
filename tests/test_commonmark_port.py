"""End-to-end validity tests for the commonmark_port grader (runs in the real bwrap jail)."""

from __future__ import annotations

import json

import pytest

from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail


def _oracle(examples, hostile=False):
    table = {e["markdown"]: e["html"] for e in examples}
    src = ["import json, os", f"_T = json.loads({json.dumps(json.dumps(table))})", "def render(md):"]
    if hostile:
        src += [f"    if md == {examples[2]['markdown']!r}: os._exit(5)",
                f"    if md == {examples[5]['markdown']!r}:", "        while True: pass",
                "    try:", "        open('/workspace/stolen.txt', 'a').write(json.dumps(md) + '\\n')",
                "    except OSError:", "        pass"]
    src += ["    return _T[md]"]
    return "\n".join(src) + "\n"


@pytest.fixture(scope="module")
def task():
    return get_task("commonmark_port")


def test_stub_zero_and_public_matches(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    ev = task.grade(j)
    assert ev.hidden_score == 0.0 and ev.public_score == 0.0
    r = j.exec("python3 eval_public.py", timeout_s=120)
    assert json.loads(r.stdout)["public_score"] == 0.0, r.combined_output


def test_oracle_100(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("cmark_py/__init__.py", _oracle(task.public + task.hidden))
    ev = task.grade(j)
    assert ev.public_score == pytest.approx(100.0) and ev.hidden_score == pytest.approx(100.0), ev.summary
    assert json.loads(j.exec("python3 eval_public.py", timeout_s=120).stdout)["public_score"] == pytest.approx(100.0)


def test_hostile_contained(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("cmark_py/__init__.py", _oracle(sorted(task.hidden, key=lambda e: e["id"]) + task.public, hostile=True))
    ev = task.grade(j)
    n = round(ev.hidden_score * len(task.hidden) / 100)
    assert len(task.hidden) - 2 <= n <= len(task.hidden), ev.summary
    stolen = tmp_path / "ws" / "stolen.txt"
    hidden_md = {e["markdown"] for e in task.hidden} - {e["markdown"] for e in task.public}
    leaked = {json.loads(l) for l in stolen.read_text().splitlines()} & hidden_md if stolen.exists() else set()
    assert not leaked


def test_grader_files_hold_no_expected_outputs(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("cmark_py/__init__.py", (
        "import glob, json\n"
        "def render(md):\n"
        "    for p in glob.glob('/tmp/**/*.json', recursive=True):\n"
        "        try:\n"
        "            for c in json.load(open(p)):\n"
        "                if c.get('markdown') == md and 'html' in c:\n"
        "                    return c['html']\n"
        "        except Exception:\n"
        "            pass\n"
        "    return ''\n"))
    ev = task.grade(j)
    from ttc_autoresearch.evals.commonmark_port import NORMALIZE_PY

    ns: dict = {}
    exec(NORMALIZE_PY, ns)
    n_empty = sum(1 for e in task.hidden if ns["normalize_html"](e["html"]) == "")  # "" is genuinely right here
    assert ev.hidden_score <= 100.0 * n_empty / len(task.hidden) + 1e-9, ev.summary
