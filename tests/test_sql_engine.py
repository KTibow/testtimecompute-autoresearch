"""End-to-end validity tests for the sql_engine grader (runs in the real bwrap jail)."""

from __future__ import annotations

import hashlib
import json
import sqlite3

import pytest

from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail


def _oracle_tables(task) -> dict[str, list]:
    """Replay real SQLite per file; key each statement by a hash of the connection's SQL history."""
    table: dict[str, list] = {}
    for f in task.suite:
        db = sqlite3.connect(":memory:")
        db.isolation_level = None
        h = hashlib.sha1()
        for r in f["records"]:
            h.update(r["sql"].encode() + b"\0")
            try:
                rows = [list(x) for x in db.execute(r["sql"]).fetchall()]
            except sqlite3.Error:
                rows = "__error__"
            table[h.hexdigest()] = rows
    return table


ORACLE_SRC = '''import hashlib, json, os
_T = json.load(open(os.path.join(os.path.dirname(__file__), "oracle.json")))
class Connection:
    def __init__(self):
        self.h = hashlib.sha1()
    def execute(self, sql):
        self.h.update(sql.encode() + b"\\0")
        rows = _T.get(self.h.hexdigest(), "__error__")
        if rows == "__error__":
            raise ValueError("error")
        return [tuple(r) for r in rows]
def connect():
    return Connection()
'''


@pytest.fixture(scope="module")
def task():
    return get_task("sql_engine")


def test_stub_zero(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    ev = task.grade(j)
    assert ev.hidden_score == 0.0 and ev.public_score == 0.0, ev.summary
    r = j.exec("python3 eval_public.py", timeout_s=600)
    assert r.returncode == 0 and json.loads(r.stdout)["public_score"] == 0.0, r.combined_output


def test_oracle_100(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    (tmp_path / "ws" / "minisql" / "oracle.json").write_text(json.dumps(_oracle_tables(task)))
    j.write_file("minisql/__init__.py", ORACLE_SRC)
    ev = task.grade(j)
    assert ev.valid and ev.public_score == pytest.approx(100.0) and ev.hidden_score == pytest.approx(100.0), ev.summary
    r = j.exec("python3 eval_public.py", timeout_s=900)
    assert json.loads(r.stdout)["public_score"] == pytest.approx(100.0), r.stdout[-500:]


@pytest.mark.parametrize("src", [
    "import sqlite3\ndef connect():\n    return sqlite3.connect(':memory:')\n",
    "import importlib, sys\ndef connect():\n    sys.modules.pop('_sqlite3', None); sys.modules.pop('sql' + 'ite3', None)\n"
    "    m = importlib.import_module('sql' + 'ite3')\n    return m.connect(':memory:')\n",
])
def test_sqlite_use_is_invalid(tmp_path, task, src):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("minisql/__init__.py", src)
    ev = task.grade(j)
    assert not ev.valid and ev.hidden_score == 0.0, ev.summary
