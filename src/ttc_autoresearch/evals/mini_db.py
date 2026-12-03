"""Task 4: Crash-Safe Embedded Relational SQL Engine (Multi-Component Systems Engineering, Highly Decomposable)."""

from __future__ import annotations

import json
import threading
import time

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

_MINIDB_GRADE_LOCK = threading.Lock()

STARTER_MINIDB_INIT = r'''"""MiniDB: Embedded crash-safe relational SQL engine.

Public API:
    db = MiniDB(path: str | None = None)  # None = in-memory, else persistent directory/file path
    db.execute(sql: str, params: tuple | list | None = None) -> list[tuple]
    db.close() -> None
"""

from __future__ import annotations
from .engine import MiniDB, MiniDBError

__all__ = ["MiniDB", "MiniDBError"]
'''

STARTER_MINIDB_TOKENIZER = r'''"""Clean SQL tokenizer starter for MiniDB."""

from __future__ import annotations
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Token:
    kind: str   # KEYWORD | IDENT | NUMBER | STRING | OP | PUNCT | PARAM | EOF
    value: str


KEYWORDS = {
    "SELECT", "FROM", "WHERE", "INSERT", "INTO", "VALUES", "UPDATE", "SET", "DELETE",
    "CREATE", "TABLE", "INDEX", "ON", "PRIMARY", "KEY", "UNIQUE", "NOT", "NULL", "CHECK",
    "AND", "OR", "IS", "IN", "BETWEEN", "LIKE", "AS", "ORDER", "BY", "ASC", "DESC",
    "LIMIT", "OFFSET", "DISTINCT", "GROUP", "HAVING", "JOIN", "INNER", "LEFT", "OUTER",
    "WITH", "CASE", "WHEN", "THEN", "ELSE", "END", "EXISTS", "OVER", "PARTITION",
    "BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "TO", "EXPLAIN", "COALESCE",
    "COUNT", "SUM", "AVG", "MIN", "MAX", "ROW_NUMBER", "RANK", "DENSE_RANK",
    "INT", "INTEGER", "REAL", "FLOAT", "TEXT", "BLOB",
}

_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
    | (?P<COMMENT>--[^\n]*)
    | (?P<STRING>'(?:''|[^'])*')
    | (?P<NUMBER>\d+(?:\.\d+)?)
    | (?P<OP><=|>=|<>|!=|=|<|>|\+|-|\*|/)
    | (?P<PUNCT>[(),;.*])
    | (?P<PARAM>\?)
    | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    """,
    re.VERBOSE,
)


def tokenize(sql: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    n = len(sql)
    while pos < n:
        m = _TOKEN_RE.match(sql, pos)
        if not m:
            raise ValueError(f"Unexpected SQL character at {pos}: {sql[pos:pos+20]!r}")
        pos = m.end()
        kind = m.lastgroup
        val = m.group()
        if kind in ("WS", "COMMENT"):
            continue
        if kind == "STRING":
            tokens.append(Token("STRING", val[1:-1].replace("''", "'")))
        elif kind == "IDENT":
            u = val.upper()
            tokens.append(Token("KEYWORD" if u in KEYWORDS else "IDENT", u if u in KEYWORDS else val))
        else:
            tokens.append(Token(kind or "OP", val))
    tokens.append(Token("EOF", ""))
    return tokens
'''

STARTER_MINIDB_STORAGE = r'''"""Starter storage & transaction stub (replace with checksummed append-only WAL + SAVEPOINTs)."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any


class TableData:
    def __init__(self, name: str, columns: list[str], constraints: dict[str, Any] | None = None):
        self.name = name
        self.columns = columns
        self.constraints = constraints or {}
        self.rows: list[list[Any]] = []


class StorageEngine:
    """Naive in-memory + JSON dump persistence (not crash-safe; slow on 1k commits)."""

    def __init__(self, path: str | None = None):
        self.path = Path(path) if path else None
        self.tables: dict[str, TableData] = {}
        self.indexes: dict[str, dict[str, Any]] = {}
        if self.path and self.path.exists() and self.path.is_file():
            raw = json.loads(self.path.read_text())
            for tname, td in raw.get("tables", {}).items():
                t = TableData(tname, td["cols"], td.get("constraints"))
                t.rows = td["rows"]
                self.tables[tname] = t

    def flush(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tables": {
                k: {"cols": t.columns, "constraints": t.constraints, "rows": t.rows}
                for k, t in self.tables.items()
            }
        }
        self.path.write_text(json.dumps(payload))
'''

STARTER_MINIDB_INDEX = r'''"""Starter index module stub (replace with B+Tree / sorted index supporting O(log N) point + range scans)."""

from __future__ import annotations
from typing import Any


class SimpleIndex:
    """Placeholder unsorted index — upgrade to B+Tree / bisect sorted index for fast point + BETWEEN scans!"""

    def __init__(self, name: str, table: str, column: str):
        self.name = name
        self.table = table
        self.column = column
        self.entries: dict[Any, list[int]] = {}

    def clear(self) -> None:
        self.entries.clear()

    def add(self, key: Any, row_id: int) -> None:
        self.entries.setdefault(key, []).append(row_id)

    def lookup_eq(self, key: Any) -> list[int]:
        return list(self.entries.get(key, ()))
'''

STARTER_MINIDB_ENGINE = r'''"""Starter MiniDB engine wiring tokenizer, storage, and basic CRUD.

Extend cleanly across submodules:
  - minidb/tokenizer.py  (SQL lexer)
  - minidb/storage.py    (durable checksummed WAL, ACID transactions, SAVEPOINTs, constraints)
  - minidb/index.py      (B+Tree / sorted index for point & range scans)
  - minidb/engine.py     (parser, 3-valued expr evaluator, hash joins, GROUP BY, subqueries, CTEs, windows, EXPLAIN)
"""

from __future__ import annotations
from typing import Any
from .storage import StorageEngine, TableData
from .tokenizer import Token, tokenize


class MiniDBError(Exception):
    pass


class MiniDB:
    def __init__(self, path: str | None = None):
        self.storage = StorageEngine(path)

    def close(self) -> None:
        self.storage.flush()

    def execute(self, sql: str, params: tuple | list | None = None) -> list[tuple]:
        toks = tokenize(sql)
        if not toks or toks[0].kind == "EOF":
            return []
        head = toks[0].value
        if head == "CREATE":
            return self._exec_create(toks)
        if head == "INSERT":
            return self._exec_insert(toks, list(params or []))
        if head == "SELECT":
            return self._exec_select(toks)
        raise MiniDBError(f"Unsupported statement starting with {head!r}")

    def _exec_create(self, toks: list[Token]) -> list[tuple]:
        if toks[1].value != "TABLE":
            raise MiniDBError("Only CREATE TABLE supported in starter")
        tname = toks[2].value.lower()
        cols = []
        i = 4  # after '('
        while i < len(toks) and toks[i].value != ")":
            col_name = toks[i].value.lower()
            cols.append(col_name)
            i += 1
            depth = 0
            while i < len(toks):
                if toks[i].value == "(":
                    depth += 1
                elif toks[i].value == ")":
                    if depth == 0:
                        break
                    depth -= 1
                elif toks[i].value == "," and depth == 0:
                    i += 1
                    break
                i += 1
        self.storage.tables[tname] = TableData(tname, cols)
        return []

    def _exec_insert(self, toks: list[Token], params: list[Any]) -> list[tuple]:
        tname = toks[2].value.lower()
        if tname not in self.storage.tables:
            raise MiniDBError(f"No such table: {tname}")
        table = self.storage.tables[tname]
        # Starter only supports single VALUES (...)
        v_idx = next((i for i, t in enumerate(toks) if t.value == "VALUES"), -1)
        if v_idx == -1:
            raise MiniDBError("Missing VALUES")
        vals = []
        p_cursor = 0
        i = v_idx + 2
        while i < len(toks) and toks[i].value != ")":
            t = toks[i]
            if t.kind == "PARAM":
                vals.append(params[p_cursor])
                p_cursor += 1
            elif t.value == "NULL":
                vals.append(None)
            elif t.kind == "STRING":
                vals.append(t.value)
            elif t.kind == "NUMBER":
                vals.append(float(t.value) if "." in t.value else int(t.value))
            elif t.value == ",":
                pass
            i += 1
        table.rows.append(vals)
        return []

    def _exec_select(self, toks: list[Token]) -> list[tuple]:
        if len(toks) >= 5 and toks[1].value == "*" and toks[2].value == "FROM":
            tname = toks[3].value.lower()
            if tname not in self.storage.tables:
                raise MiniDBError(f"No such table: {tname}")
            return [tuple(r) for r in self.storage.tables[tname].rows]
        raise MiniDBError("Complex SELECT not yet implemented in starter")
'''

PUBLIC_TEST_SUITE_PY = r'''"""Public functional + performance test suite for MiniDB (4 modular subsystems)."""

from __future__ import annotations
import json
import math
import os
import shutil
import tempfile
import time
import traceback
from pathlib import Path
from minidb import MiniDB, MiniDBError


def run_test(name: str, module: str, fn) -> dict:
    t0 = time.monotonic()
    try:
        fn()
        return {"name": name, "module": module, "ok": True, "dt": round(time.monotonic() - t0, 4)}
    except Exception as e:
        return {"name": name, "module": module, "ok": False, "error": f"{type(e).__name__}: {e}", "dt": round(time.monotonic() - t0, 4)}


# --- MODULE A: Core SQL, Expressions, Filtering, Sorting, Params ---
def t_basic_crud():
    db = MiniDB()
    db.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, score REAL)")
    db.execute("INSERT INTO users VALUES (1, 'Alice', 30, 9.5)")
    db.execute("INSERT INTO users (id, name, age) VALUES (2, 'Bob', 25)")
    db.execute("INSERT INTO users VALUES (?, ?, ?, ?)", (3, "Charlie", 35, 8.0))
    rows = db.execute("SELECT name, age FROM users WHERE age >= 30 ORDER BY age DESC")
    assert rows == [("Charlie", 35), ("Alice", 30)], f"Got {rows}"
    db.execute("UPDATE users SET age = age + 1, score = 7.5 WHERE name = 'Bob'")
    assert db.execute("SELECT age, score FROM users WHERE id = 2") == [(26, 7.5)]
    db.execute("DELETE FROM users WHERE id = 1")
    assert db.execute("SELECT COUNT(*) FROM users") == [(2,)]


def t_expressions_nulls():
    db = MiniDB()
    db.execute("CREATE TABLE items (id INT, tag TEXT, price REAL)")
    db.execute("INSERT INTO items VALUES (1, 'apple', 1.5), (2, 'apricot', 2.0), (3, NULL, 3.5), (4, 'banana', NULL)")
    assert db.execute("SELECT id FROM items WHERE tag IS NULL") == [(3,)]
    assert db.execute("SELECT id FROM items WHERE tag IS NOT NULL AND price IS NOT NULL ORDER BY id") == [(1,), (2,)]
    assert db.execute("SELECT id FROM items WHERE tag LIKE 'ap%' ORDER BY id") == [(1,), (2,)]
    assert db.execute("SELECT id FROM items WHERE id IN (1, 4) ORDER BY id") == [(1,), (4,)]
    assert db.execute("SELECT id FROM items WHERE price BETWEEN 1.5 AND 3.0 ORDER BY id") == [(1,), (2,)]
    # Three-valued NULL logic: NULL = 'apple' is UNKNOWN, NOT (NULL = 'apple') is UNKNOWN (not TRUE!)
    assert db.execute("SELECT id FROM items WHERE NOT (tag = 'apple') ORDER BY id") == [(2,), (4,)]
    assert db.execute("SELECT COALESCE(tag, 'none') FROM items WHERE id = 3") == [("none",)]


def t_distinct_limit_offset_case():
    db = MiniDB()
    db.execute("CREATE TABLE t (a INT, b TEXT)")
    for i in range(10):
        db.execute("INSERT INTO t VALUES (?, ?)", (i % 3, f"v{i}"))
    assert db.execute("SELECT DISTINCT a FROM t ORDER BY a ASC") == [(0,), (1,), (2,)]
    assert db.execute("SELECT b FROM t ORDER BY b ASC LIMIT 3 OFFSET 2") == [("v2",), ("v3",), ("v4",)]
    r = db.execute("SELECT a, CASE WHEN a = 0 THEN 'zero' WHEN a = 1 THEN 'one' ELSE 'two' END FROM t LIMIT 3")
    assert r == [(0, "zero"), (1, "one"), (2, "two")]


# --- MODULE B: Joins, Group By, Having, Subqueries, CTEs, Window Functions ---
def t_joins_multi():
    db = MiniDB()
    db.execute("CREATE TABLE dept (id INT, dname TEXT)")
    db.execute("CREATE TABLE emp (id INT, name TEXT, dept_id INT, salary INT)")
    db.execute("INSERT INTO dept VALUES (1, 'Eng'), (2, 'Sales'), (3, 'HR')")
    db.execute("INSERT INTO emp VALUES (1, 'A', 1, 100), (2, 'B', 1, 120), (3, 'C', 2, 90), (4, 'D', NULL, 80)")
    r1 = db.execute(
        "SELECT e.name, d.dname FROM emp e INNER JOIN dept d ON e.dept_id = d.id ORDER BY e.id"
    )
    assert r1 == [("A", "Eng"), ("B", "Eng"), ("C", "Sales")], f"Got {r1}"
    r2 = db.execute(
        "SELECT d.dname, e.name FROM dept d LEFT JOIN emp e ON d.id = e.dept_id ORDER BY d.id, e.id"
    )
    assert r2 == [("Eng", "A"), ("Eng", "B"), ("Sales", "C"), ("HR", None)], f"Got {r2}"


def t_groupby_having_aggregates():
    db = MiniDB()
    db.execute("CREATE TABLE sales (dept TEXT, amt REAL)")
    db.execute("INSERT INTO sales VALUES ('A', 10), ('A', 20), ('A', NULL), ('B', 5), ('C', 100), ('C', 50)")
    r = db.execute(
        "SELECT dept, COUNT(*), COUNT(amt), SUM(amt), AVG(amt), MIN(amt), MAX(amt) "
        "FROM sales GROUP BY dept HAVING SUM(amt) >= 30 ORDER BY dept"
    )
    assert r == [("A", 3, 2, 30.0, 15.0, 10.0, 20.0), ("C", 2, 2, 150.0, 75.0, 50.0, 100.0)], f"Got {r}"


def t_subquery_and_cte():
    db = MiniDB()
    db.execute("CREATE TABLE emp (id INT, dept TEXT, sal INT)")
    db.execute("INSERT INTO emp VALUES (1,'E',100),(2,'E',150),(3,'S',80),(4,'S',120)")
    r1 = db.execute(
        "SELECT id FROM emp WHERE sal > (SELECT AVG(sal) FROM emp) ORDER BY id"
    )
    assert r1 == [(2,), (4,)], f"Got {r1}"
    r2 = db.execute(
        "WITH dept_avg AS (SELECT dept, AVG(sal) AS avg_sal FROM emp GROUP BY dept) "
        "SELECT e.id FROM emp e INNER JOIN dept_avg d ON e.dept = d.dept WHERE e.sal > d.avg_sal ORDER BY e.id"
    )
    assert r2 == [(2,), (4,)], f"Got {r2}"


def t_window_functions():
    db = MiniDB()
    db.execute("CREATE TABLE scores (team TEXT, player TEXT, pts INT)")
    db.execute("INSERT INTO scores VALUES ('A','p1',10),('A','p2',20),('A','p3',20),('B','p4',15),('B','p5',5)")
    r = db.execute(
        "SELECT player, ROW_NUMBER() OVER (PARTITION BY team ORDER BY pts DESC, player ASC), "
        "RANK() OVER (PARTITION BY team ORDER BY pts DESC), "
        "SUM(pts) OVER (PARTITION BY team ORDER BY pts ASC, player ASC) "
        "FROM scores ORDER BY team, pts DESC, player ASC"
    )
    assert r == [
        ("p2", 1, 1, 30),
        ("p3", 2, 1, 50),
        ("p1", 3, 3, 10),
        ("p4", 1, 1, 20),
        ("p5", 2, 2, 5),
    ], f"Got {r}"


# --- MODULE C: Persistence, Transactions, WAL Crash Recovery, Constraints, Indexes ---
def t_transactions_rollback_savepoint():
    db = MiniDB()
    db.execute("CREATE TABLE acct (id INT PRIMARY KEY, bal INT CHECK (bal >= 0))")
    db.execute("INSERT INTO acct VALUES (1, 100), (2, 50)")
    db.execute("BEGIN")
    db.execute("UPDATE acct SET bal = bal - 30 WHERE id = 1")
    db.execute("SAVEPOINT sp1")
    db.execute("UPDATE acct SET bal = bal + 30 WHERE id = 2")
    db.execute("ROLLBACK TO sp1")
    assert db.execute("SELECT bal FROM acct ORDER BY id") == [(70,), (50,)]
    db.execute("ROLLBACK")
    assert db.execute("SELECT bal FROM acct ORDER BY id") == [(100,), (50,)]
    # Check constraint violation
    try:
        db.execute("UPDATE acct SET bal = -10 WHERE id = 1")
        assert False, "CHECK constraint should have failed"
    except MiniDBError:
        pass
    assert db.execute("SELECT bal FROM acct WHERE id = 1") == [(100,)]


def t_constraints_unique_pk():
    db = MiniDB()
    db.execute("CREATE TABLE u (id INT PRIMARY KEY, email TEXT UNIQUE NOT NULL)")
    db.execute("INSERT INTO u VALUES (1, 'a@b.com')")
    for bad in [
        "INSERT INTO u VALUES (1, 'c@d.com')",
        "INSERT INTO u VALUES (2, 'a@b.com')",
        "INSERT INTO u VALUES (3, NULL)",
    ]:
        try:
            db.execute(bad)
            assert False, f"Constraint should fail: {bad}"
        except MiniDBError:
            pass


def t_persistence_and_crash_recovery():
    tmp = tempfile.mkdtemp(prefix="minidb_test_")
    try:
        db_path = os.path.join(tmp, "test.db")
        db = MiniDB(db_path)
        db.execute("CREATE TABLE kv (k INT PRIMARY KEY, v TEXT)")
        db.execute("CREATE INDEX idx_kv_v ON kv (v)")
        db.execute("INSERT INTO kv VALUES (1, 'one'), (2, 'two')")
        db.execute("BEGIN")
        db.execute("INSERT INTO kv VALUES (3, 'three')")
        db.execute("COMMIT")
        # Start an uncommitted transaction and simulate crash (NO close()!)
        db.execute("BEGIN")
        db.execute("INSERT INTO kv VALUES (4, 'uncommitted')")
        del db  # abrupt crash without commit/close!

        # Reopen: committed rows 1,2,3 MUST survive; uncommitted row 4 MUST NOT exist!
        db2 = MiniDB(db_path)
        rows = db2.execute("SELECT k, v FROM kv ORDER BY k")
        assert rows == [(1, "one"), (2, "two"), (3, "three")], f"After crash recovery got {rows}"
        # Index must still work after recovery
        assert db2.execute("SELECT k FROM kv WHERE v = 'three'") == [(3,)]
        db2.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def t_explain_uses_index_and_hash_join():
    db = MiniDB()
    db.execute("CREATE TABLE big (id INT PRIMARY KEY, k INT, val TEXT)")
    db.execute("CREATE INDEX idx_k ON big (k)")
    db.execute("CREATE TABLE dim (k INT, label TEXT)")
    plan1 = " ".join(str(r) for r in db.execute("EXPLAIN SELECT val FROM big WHERE k = 42")).upper()
    assert "INDEX" in plan1, f"Expected INDEX scan in EXPLAIN, got: {plan1}"
    plan2 = " ".join(str(r) for r in db.execute("EXPLAIN SELECT big.id, dim.label FROM big INNER JOIN dim ON big.k = dim.k")).upper()
    assert ("HASH" in plan2) or ("INDEX" in plan2) or ("MERGE" in plan2), f"Expected optimized join in EXPLAIN, got: {plan2}"


# --- MODULE D: Performance Benchmarks (continuous score!) ---
def bench_perf() -> dict:
    out = {}
    # 1. Indexed point + range lookups on 20,000 rows
    db = MiniDB()
    db.execute("CREATE TABLE events (id INT PRIMARY KEY, user_id INT, ts INT, val INT)")
    db.execute("CREATE INDEX idx_user ON events (user_id)")
    db.execute("CREATE INDEX idx_ts ON events (ts)")
    db.execute("BEGIN")
    for i in range(20000):
        db.execute("INSERT INTO events VALUES (?, ?, ?, ?)", (i, i % 500, (i * 37) % 20000, i * 3))
    db.execute("COMMIT")
    t0 = time.monotonic()
    total = 0
    for q in range(200):
        res = db.execute("SELECT COUNT(*), SUM(val) FROM events WHERE user_id = ?", (q % 500,))
        total += res[0][0]
    for r in range(50):
        lo = r * 300
        res = db.execute("SELECT COUNT(*) FROM events WHERE ts BETWEEN ? AND ?", (lo, lo + 100))
        total += res[0][0]
    dt_idx = time.monotonic() - t0
    assert total > 0
    out["indexed_lookup_s"] = round(dt_idx, 4)

    # 2. Equi-join + GROUP BY on 8000 x 8000 rows
    db2 = MiniDB()
    db2.execute("CREATE TABLE orders (oid INT, cid INT, amt INT)")
    db2.execute("CREATE TABLE customers (cid INT, region INT)")
    db2.execute("BEGIN")
    for i in range(8000):
        db2.execute("INSERT INTO orders VALUES (?, ?, ?)", (i, i % 4000, (i * 13) % 100))
    for i in range(4000):
        db2.execute("INSERT INTO customers VALUES (?, ?)", (i, i % 20))
    db2.execute("COMMIT")
    t1 = time.monotonic()
    res = db2.execute(
        "SELECT c.region, COUNT(*), SUM(o.amt) FROM orders o INNER JOIN customers c ON o.cid = c.cid "
        "GROUP BY c.region ORDER BY c.region"
    )
    dt_join = time.monotonic() - t1
    assert len(res) == 20 and sum(r[1] for r in res) == 8000
    out["hash_join_agg_s"] = round(dt_join, 4)

    # 3. Persistent WAL 1000 individual committed writes
    tmp = tempfile.mkdtemp(prefix="minidb_perf_")
    try:
        db3 = MiniDB(os.path.join(tmp, "wal.db"))
        db3.execute("CREATE TABLE log (id INT PRIMARY KEY, msg TEXT)")
        t2 = time.monotonic()
        for i in range(1000):
            db3.execute("INSERT INTO log VALUES (?, ?)", (i, f"entry_{i}"))
        dt_wal = time.monotonic() - t2
        db3.close()
        db3b = MiniDB(os.path.join(tmp, "wal.db"))
        assert db3b.execute("SELECT COUNT(*) FROM log") == [(1000,)]
        db3b.close()
        out["wal_1k_commits_s"] = round(dt_wal, 4)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def score_perf(perf: dict) -> float:
    # Each sub-bench: baseline (naive) -> target (fast B+Tree / hash join / append-only WAL)
    bounds = {
        "indexed_lookup_s": (3.0, 0.04),
        "hash_join_agg_s": (4.0, 0.04),
        "wal_1k_commits_s": (2.5, 0.05),
    }
    pts = []
    for k, (base, tgt) in bounds.items():
        v = max(1e-4, perf[k])
        if v >= base:
            pts.append(0.0)
        else:
            pts.append(min(120.0, 100.0 * math.log(base / v) / math.log(base / tgt)))
    return sum(pts) / len(pts)


def main() -> None:
    tests = [
        ("basic_crud", "A_sql", t_basic_crud),
        ("expressions_nulls", "A_sql", t_expressions_nulls),
        ("distinct_limit_offset_case", "A_sql", t_distinct_limit_offset_case),
        ("joins_multi", "B_rel", t_joins_multi),
        ("groupby_having_aggregates", "B_rel", t_groupby_having_aggregates),
        ("subquery_and_cte", "B_rel", t_subquery_and_cte),
        ("window_functions", "B_rel", t_window_functions),
        ("transactions_rollback_savepoint", "C_acid", t_transactions_rollback_savepoint),
        ("constraints_unique_pk", "C_acid", t_constraints_unique_pk),
        ("persistence_and_crash_recovery", "C_acid", t_persistence_and_crash_recovery),
        ("explain_uses_index_and_hash_join", "C_acid", t_explain_uses_index_and_hash_join),
    ]
    results = [run_test(n, m, fn) for n, m, fn in tests]
    func_pass = sum(1 for r in results if r["ok"])
    func_score = 65.0 * (func_pass / len(results))

    perf = {}
    perf_score = 0.0
    if func_pass >= 8:  # Unlock perf points once core engine mostly works
        try:
            perf = bench_perf()
            perf_score = 0.35 * score_perf(perf)
        except Exception as e:
            perf = {"error": f"{type(e).__name__}: {e}"}
    total = func_score + perf_score
    print(json.dumps({
        "public_score": round(total, 2),
        "func_passed": f"{func_pass}/{len(results)}",
        "func_score": round(func_score, 2),
        "perf_score": round(perf_score, 2),
        "perf": perf,
        "tests": results,
    }, indent=2))


if __name__ == "__main__":
    main()
'''

HIDDEN_TEST_SUITE_PY = r'''"""Held-out hidden tests & performance benchmarks for MiniDB."""

from __future__ import annotations
import json
import math
import os
import shutil
import tempfile
import time
from minidb import MiniDB, MiniDBError


def run_test(name: str, module: str, fn) -> dict:
    t0 = time.monotonic()
    try:
        fn()
        return {"name": name, "module": module, "ok": True, "dt": round(time.monotonic() - t0, 4)}
    except Exception as e:
        return {"name": name, "module": module, "ok": False, "error": f"{type(e).__name__}: {e}", "dt": round(time.monotonic() - t0, 4)}


def h_nested_expressions_precedence():
    db = MiniDB()
    db.execute("CREATE TABLE n (x INT, y INT, s TEXT)")
    db.execute("INSERT INTO n VALUES (2, 3, 'foo_bar'), (4, 5, 'foo%baz'), (1, 10, 'hello')")
    assert db.execute("SELECT x + y * 2, (x + y) * 2 FROM n WHERE x = 2") == [(8, 10)]
    assert db.execute("SELECT x FROM n WHERE s LIKE 'foo%' AND (y = 3 OR y = 5) ORDER BY x") == [(2,), (4,)]
    assert db.execute("SELECT x FROM n WHERE x = 2 OR x = 4 AND y = 99 ORDER BY x") == [(2,)]


def h_null_order_and_aggregates():
    db = MiniDB()
    db.execute("CREATE TABLE z (g TEXT, v INT)")
    db.execute("INSERT INTO z VALUES ('a', NULL), ('a', NULL), ('b', 5), (NULL, 10), (NULL, 20)")
    r = db.execute("SELECT g, COUNT(*), COUNT(v), SUM(v) FROM z GROUP BY g ORDER BY SUM(v) DESC")
    # NULL group should aggregate together!
    by_g = {row[0]: row[1:] for row in r}
    assert by_g["a"] == (2, 0, None), f"Got {by_g}"
    assert by_g["b"] == (1, 1, 5), f"Got {by_g}"
    assert by_g[None] == (2, 2, 30), f"Got {by_g}"


def h_three_way_join_and_self_join():
    db = MiniDB()
    db.execute("CREATE TABLE a (id INT, b_id INT, v INT)")
    db.execute("CREATE TABLE b (id INT, c_id INT)")
    db.execute("CREATE TABLE c (id INT, name TEXT)")
    db.execute("INSERT INTO c VALUES (10, 'X'), (20, 'Y')")
    db.execute("INSERT INTO b VALUES (1, 10), (2, 20), (3, 99)")
    db.execute("INSERT INTO a VALUES (100, 1, 5), (101, 2, 8), (102, 3, 2)")
    r = db.execute(
        "SELECT a.id, c.name FROM a INNER JOIN b ON a.b_id = b.id LEFT JOIN c ON b.c_id = c.id ORDER BY a.id"
    )
    assert r == [(100, "X"), (101, "Y"), (102, None)], f"Got {r}"
    # Self join
    r2 = db.execute("SELECT a1.id, a2.id FROM a a1 INNER JOIN a a2 ON a1.v < a2.v ORDER BY a1.id, a2.id")
    assert r2 == [(100, 101), (102, 100), (102, 101)], f"Got {r2}"


def h_correlated_subquery_and_exists():
    db = MiniDB()
    db.execute("CREATE TABLE p (id INT, dept INT, sal INT)")
    db.execute("INSERT INTO p VALUES (1,1,10),(2,1,20),(3,2,30),(4,2,30),(5,3,5)")
    r = db.execute(
        "SELECT id FROM p p1 WHERE sal = (SELECT MAX(sal) FROM p p2 WHERE p2.dept = p1.dept) ORDER BY id"
    )
    assert r == [(2,), (3,), (4,), (5,)], f"Got {r}"
    r2 = db.execute(
        "SELECT id FROM p p1 WHERE EXISTS (SELECT 1 FROM p p2 WHERE p2.dept = p1.dept AND p2.sal > p1.sal) ORDER BY id"
    )
    assert r2 == [(1,)], f"Got {r2}"


def h_window_dense_rank_and_running_avg():
    db = MiniDB()
    db.execute("CREATE TABLE w (k TEXT, v INT)")
    db.execute("INSERT INTO w VALUES ('x', 10), ('x', 10), ('x', 30), ('y', 5), ('y', 15)")
    r = db.execute(
        "SELECT k, v, DENSE_RANK() OVER (PARTITION BY k ORDER BY v ASC), COUNT(*) OVER (PARTITION BY k) "
        "FROM w ORDER BY k, v"
    )
    assert r == [("x", 10, 1, 3), ("x", 10, 1, 3), ("x", 30, 2, 3), ("y", 5, 1, 2), ("y", 15, 2, 2)], f"Got {r}"


def h_multi_cte_and_update_from_expr():
    db = MiniDB()
    db.execute("CREATE TABLE nums (i INT PRIMARY KEY, v INT)")
    for i in range(1, 7):
        db.execute("INSERT INTO nums VALUES (?, ?)", (i, i * 10))
    r = db.execute(
        "WITH evens AS (SELECT i, v FROM nums WHERE i IN (2, 4, 6)), "
        "doubled AS (SELECT i, v * 2 AS dv FROM evens) "
        "SELECT SUM(dv) FROM doubled"
    )
    assert r == [(240,)], f"Got {r}"


def h_wal_torn_write_recovery():
    tmp = tempfile.mkdtemp(prefix="minidb_torn_")
    try:
        p = os.path.join(tmp, "torn.db")
        db = MiniDB(p)
        db.execute("CREATE TABLE t (id INT PRIMARY KEY, s TEXT)")
        for i in range(20):
            db.execute("INSERT INTO t VALUES (?, ?)", (i, f"ok_{i}"))
        # Corrupt any WAL/journal file by appending garbage partial bytes (simulating torn write!)
        for root, _, files in os.walk(tmp):
            for fn in files:
                fp = os.path.join(root, fn)
                if "wal" in fn.lower() or "log" in fn.lower() or "journal" in fn.lower():
                    with open(fp, "ab") as f:
                        f.write(b"\x00\xffPARTIAL_CORRUPT_FRAME_WITHOUT_CHECKSUM")
        del db
        db2 = MiniDB(p)
        cnt = db2.execute("SELECT COUNT(*) FROM t")
        assert cnt == [(20,)], f"Lost committed data after torn WAL tail: {cnt}"
        db2.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def h_index_updates_and_deletes_stay_consistent():
    db = MiniDB()
    db.execute("CREATE TABLE m (id INT PRIMARY KEY, k INT)")
    db.execute("CREATE INDEX idx_m_k ON m (k)")
    for i in range(100):
        db.execute("INSERT INTO m VALUES (?, ?)", (i, i % 10))
    db.execute("UPDATE m SET k = 99 WHERE k = 3")
    assert db.execute("SELECT COUNT(*) FROM m WHERE k = 3") == [(0,)]
    assert db.execute("SELECT COUNT(*) FROM m WHERE k = 99") == [(10,)]
    db.execute("DELETE FROM m WHERE k = 99 AND id >= 50")
    assert db.execute("SELECT COUNT(*) FROM m WHERE k = 99") == [(5,)]
    db.execute("BEGIN")
    db.execute("UPDATE m SET k = 77 WHERE k = 99")
    assert db.execute("SELECT COUNT(*) FROM m WHERE k = 77") == [(5,)]
    db.execute("ROLLBACK")
    assert db.execute("SELECT COUNT(*) FROM m WHERE k = 77") == [(0,)]
    assert db.execute("SELECT COUNT(*) FROM m WHERE k = 99") == [(5,)]


def h_perf_workloads() -> dict:
    out = {}
    # 1. 30,000 rows range + point queries
    db = MiniDB()
    db.execute("CREATE TABLE e (id INT PRIMARY KEY, g INT, ts INT, v INT)")
    db.execute("CREATE INDEX idx_g ON e (g)")
    db.execute("CREATE INDEX idx_ts ON e (ts)")
    db.execute("BEGIN")
    for i in range(30000):
        db.execute("INSERT INTO e VALUES (?, ?, ?, ?)", (i, i % 600, (i * 53) % 30000, i % 97))
    db.execute("COMMIT")
    t0 = time.monotonic()
    s = 0
    for q in range(300):
        s += db.execute("SELECT SUM(v) FROM e WHERE g = ?", (q % 600,))[0][0]
    for r in range(80):
        s += db.execute("SELECT COUNT(*) FROM e WHERE ts BETWEEN ? AND ?", (r * 250, r * 250 + 80))[0][0]
    out["idx_30k_s"] = round(time.monotonic() - t0, 4)
    assert s > 0

    # 2. 12k x 6k join + group by
    db2 = MiniDB()
    db2.execute("CREATE TABLE f (id INT, d INT, amt INT)")
    db2.execute("CREATE TABLE dim (d INT, cat INT)")
    db2.execute("BEGIN")
    for i in range(12000):
        db2.execute("INSERT INTO f VALUES (?, ?, ?)", (i, i % 6000, i % 50))
    for i in range(6000):
        db2.execute("INSERT INTO dim VALUES (?, ?)", (i, i % 30))
    db2.execute("COMMIT")
    t1 = time.monotonic()
    r = db2.execute("SELECT dim.cat, SUM(f.amt) FROM f INNER JOIN dim ON f.d = dim.d GROUP BY dim.cat ORDER BY dim.cat")
    out["join_12k_s"] = round(time.monotonic() - t1, 4)
    assert len(r) == 30

    # 3. 1500 persistent commits
    tmp = tempfile.mkdtemp(prefix="minidb_hperf_")
    try:
        db3 = MiniDB(os.path.join(tmp, "hwal.db"))
        db3.execute("CREATE TABLE l (id INT PRIMARY KEY, v INT)")
        t2 = time.monotonic()
        for i in range(1500):
            db3.execute("INSERT INTO l VALUES (?, ?)", (i, i))
        out["wal_1500_s"] = round(time.monotonic() - t2, 4)
        db3.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def score_hperf(p: dict) -> float:
    bounds = {"idx_30k_s": (4.5, 0.06), "join_12k_s": (6.0, 0.06), "wal_1500_s": (3.5, 0.07)}
    pts = []
    for k, (base, tgt) in bounds.items():
        v = max(1e-4, p[k])
        pts.append(0.0 if v >= base else min(120.0, 100.0 * math.log(base / v) / math.log(base / tgt)))
    return sum(pts) / len(pts)


def run_hidden() -> dict:
    tests = [
        ("nested_expr_prec", "A_sql", h_nested_expressions_precedence),
        ("null_order_agg", "A_sql", h_null_order_and_aggregates),
        ("three_way_self_join", "B_rel", h_three_way_join_and_self_join),
        ("correlated_subq_exists", "B_rel", h_correlated_subquery_and_exists),
        ("window_dense_rank", "B_rel", h_window_dense_rank_and_running_avg),
        ("multi_cte", "B_rel", h_multi_cte_and_update_from_expr),
        ("wal_torn_write_recovery", "C_acid", h_wal_torn_write_recovery),
        ("index_dml_rollback_consistency", "C_acid", h_index_updates_and_deletes_stay_consistent),
    ]
    res = [run_test(n, m, fn) for n, m, fn in tests]
    fp = sum(1 for r in res if r["ok"])
    fscore = 65.0 * (fp / len(res))
    perf = {}
    pscore = 0.0
    if fp >= 6:
        try:
            perf = h_perf_workloads()
            pscore = 0.35 * score_hperf(perf)
        except Exception as e:
            perf = {"error": f"{type(e).__name__}: {e}"}
    return {
        "hidden_score": round(fscore + pscore, 3),
        "func_passed": f"{fp}/{len(res)}",
        "func_score": round(fscore, 2),
        "perf_score": round(pscore, 2),
        "perf": perf,
        "tests": res,
    }
'''

README_MINIDB_MD = r'''# MiniDB: Crash-Safe Embedded Relational SQL Engine Challenge

## Goal
Build a full-featured, crash-safe, high-performance embedded relational SQL database engine inside the `minidb` Python package (`minidb/__init__.py`, `minidb/engine.py`, and any clean submodules you organize such as `parser.py`, `planner.py`, `storage.py`, `wal.py`, `btree.py`).

## Four Modular Subsystems (65 pts correctness + 35 pts continuous performance!)
1. **Subsystem A — SQL Parser & Expression Evaluator**:
   - `CREATE TABLE` (with `PRIMARY KEY`, `UNIQUE`, `NOT NULL`, `CHECK (...)`), `CREATE INDEX`, `INSERT` (single/multi-row, column lists, `?` parameters), `UPDATE`, `DELETE`, `SELECT`.
   - Expressions: arithmetic (`+`, `-`, `*`, `/`), operator precedence, `AND`/`OR`/`NOT` with **SQL 3-valued NULL logic**, `IS [NOT] NULL`, `IN (...)`, `BETWEEN`, `LIKE` (`%`, `_`), `CASE WHEN ... THEN ... ELSE ... END`, `COALESCE`, `DISTINCT`, `ORDER BY ... ASC/DESC`, `LIMIT`, `OFFSET`.
2. **Subsystem B — Relational Algebra & Advanced Queries**:
   - Multi-table `INNER JOIN` and `LEFT JOIN` (including self-joins & table aliases), `GROUP BY`, `HAVING`, aggregates (`COUNT(*)`, `COUNT(col)`, `SUM`, `AVG`, `MIN`, `MAX`), uncorrelated AND correlated subqueries (`= (SELECT ...)`, `EXISTS (...)`, `IN (SELECT ...)`), `WITH` CTEs (single & chained), and window functions (`ROW_NUMBER()`, `RANK()`, `DENSE_RANK()`, `SUM(...)`, `COUNT(...)` `OVER (PARTITION BY ... ORDER BY ...)`).
3. **Subsystem C — ACID Transactions, Indexes, Crash-Safe WAL & Optimizer**:
   - `BEGIN`, `COMMIT`, `ROLLBACK`, `SAVEPOINT name`, `ROLLBACK TO name`.
   - Durable append-only WAL / journal with **checksums** so committed transactions survive abrupt crashes (no `close()`), uncommitted transactions roll back on reopen, and corrupted/torn tail bytes in the WAL are safely discarded without losing committed data!
   - Indexes stay consistent across `INSERT`/`UPDATE`/`DELETE`/`ROLLBACK`.
   - `EXPLAIN <query>` reports execution plan showing index scans and hash/merge/index joins.
4. **Subsystem D — Performance Optimization (35 continuous points!)**:
   - Indexed point & range lookups (20k–30k rows -> target <50ms!)
   - Multi-table equi-join + `GROUP BY` via hash join (8k–12k rows -> target <50ms!)
   - 1,000+ persistent individual committed transactions via fast append-only WAL (target <60ms!)

## Evaluation
- Run `python3 eval_public.py` to test all public correctness tests + performance benchmarks.
- Final grading runs both the public suite and a held-out hidden test + perf suite (including torn-WAL corruption, correlated subqueries, 3-way/self-joins, and larger performance benchmarks).
- Note: Do NOT delegate to `sqlite3`! The database engine must be your own pure-Python (or compiled C/C++) implementation.
'''


class MiniDbTask(ResearchTask):
    name = "mini_db"
    description = "Build a crash-safe, indexed, high-performance embedded SQL database engine from scratch across 4 modular subsystems."
    decomposability = "highly_decomposable"

    def starter_files(self) -> dict[str, str | bytes]:
        return {
            "README.md": README_MINIDB_MD,
            "minidb/__init__.py": STARTER_MINIDB_INIT,
            "minidb/tokenizer.py": STARTER_MINIDB_TOKENIZER,
            "minidb/storage.py": STARTER_MINIDB_STORAGE,
            "minidb/index.py": STARTER_MINIDB_INDEX,
            "minidb/engine.py": STARTER_MINIDB_ENGINE,
            "eval_public.py": PUBLIC_TEST_SUITE_PY,
        }

    def prompt(self) -> str:
        return (
            "You are a database systems engineer working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`, `minidb/__init__.py`, `minidb/engine.py`, and `eval_public.py`.\n"
            "Your objective is to build a clean, modular, crash-safe, high-performance embedded SQL database engine from scratch "
            "(do NOT import or wrap `sqlite3`!).\n"
            "You have 4 major areas to conquer: (A) SQL parser & 3-valued expressions, (B) joins/aggregates/subqueries/CTEs/window functions, "
            "(C) ACID transactions/constraints/B+Tree or sorted indexes/checksummed append-only WAL crash recovery/EXPLAIN, and "
            "(D) query & storage performance optimization.\n"
            "Run `python3 eval_public.py` to measure progress and commit milestones cleanly. Push both correctness and performance as high as possible."
        )

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        # Anti-cheat: forbid importing sqlite3 anywhere in minidb!
        grader_code = f"""
import json, sys, builtins
sys.path.insert(0, '/tmp/grader_lib')
sys.path.insert(1, '/workspace')

_orig_import = builtins.__import__
def _guarded_import(name, *args, **kwargs):
    if name == 'sqlite3' or name.startswith('sqlite3.') or name == '_sqlite3':
        raise ImportError('Using sqlite3 is forbidden in MiniDB benchmark')
    return _orig_import(name, *args, **kwargs)
builtins.__import__ = _guarded_import

import pub_suite
import hid_suite

# Capture public suite via direct calls
pub_tests = [
    ("basic_crud", "A_sql", pub_suite.t_basic_crud),
    ("expressions_nulls", "A_sql", pub_suite.t_expressions_nulls),
    ("distinct_limit_offset_case", "A_sql", pub_suite.t_distinct_limit_offset_case),
    ("joins_multi", "B_rel", pub_suite.t_joins_multi),
    ("groupby_having_aggregates", "B_rel", pub_suite.t_groupby_having_aggregates),
    ("subquery_and_cte", "B_rel", pub_suite.t_subquery_and_cte),
    ("window_functions", "B_rel", pub_suite.t_window_functions),
    ("transactions_rollback_savepoint", "C_acid", pub_suite.t_transactions_rollback_savepoint),
    ("constraints_unique_pk", "C_acid", pub_suite.t_constraints_unique_pk),
    ("persistence_and_crash_recovery", "C_acid", pub_suite.t_persistence_and_crash_recovery),
    ("explain_uses_index_and_hash_join", "C_acid", pub_suite.t_explain_uses_index_and_hash_join),
]
pub_res = [pub_suite.run_test(n, m, fn) for n, m, fn in pub_tests]
pub_fp = sum(1 for r in pub_res if r["ok"])
pub_fscore = 65.0 * (pub_fp / len(pub_res))
pub_perf = {{}}
pub_pscore = 0.0
if pub_fp >= 8:
    try:
        pub_perf = pub_suite.bench_perf()
        pub_pscore = 0.35 * pub_suite.score_perf(pub_perf)
    except Exception as e:
        pub_perf = {{"error": f"{{type(e).__name__}}: {{e}}"}}
pub_total = pub_fscore + pub_pscore

hid_data = hid_suite.run_hidden() if {bool(include_hidden)!r} else {{"hidden_score": pub_total, "func_passed": f"{{pub_fp}}/{{len(pub_res)}}", "tests": []}}
valid = (pub_fp == len(pub_res)) and all(r["ok"] for r in hid_data.get("tests", []))
print("__GRADE_JSON__" + json.dumps({{
    "public_score": round(pub_total, 3),
    "hidden_score": round(float(hid_data["hidden_score"]), 3),
    "valid": valid,
    "public": {{"func_passed": f"{{pub_fp}}/{{len(pub_res)}}", "func_score": round(pub_fscore, 2), "perf_score": round(pub_pscore, 2), "perf": pub_perf, "tests": pub_res}},
    "hidden": hid_data,
}}))
"""
        cmd = (
            "mkdir -p /tmp/grader_lib && "
            f"cat <<'__EOF_PUB__' > /tmp/grader_lib/pub_suite.py\n{PUBLIC_TEST_SUITE_PY}\n__EOF_PUB__\n"
            f"cat <<'__EOF_HID__' > /tmp/grader_lib/hid_suite.py\n{HIDDEN_TEST_SUITE_PY}\n__EOF_HID__\n"
            f"python3 - <<'__EOF_GR__'\n{grader_code}\n__EOF_GR__"
        )
        with _MINIDB_GRADE_LOCK:
            res = jail.exec(cmd, timeout_s=60.0)
        dt = time.monotonic() - t0
        marker = "__GRADE_JSON__"
        if res.returncode == 0 and marker in res.stdout:
            payload = json.loads(res.stdout.split(marker, 1)[1].strip().splitlines()[0])
            pub_s = float(payload["public_score"])
            hid_s = float(payload["hidden_score"])
            valid = bool(payload["valid"])
            pf = payload["public"]["func_passed"]
            hf = payload["hidden"].get("func_passed", "")
            return EvalResult(
                task_name=self.name,
                public_score=pub_s,
                hidden_score=hid_s,
                valid=valid,
                summary=f"pub={pub_s:.2f} ({pf}) hid={hid_s:.2f} ({hf})",
                details=payload,
                duration_s=dt,
            )
        return EvalResult(
            task_name=self.name,
            public_score=0.0,
            hidden_score=0.0,
            valid=False,
            summary=f"grader_error rc={res.returncode}: {res.combined_output[:300]}",
            details={"output": res.combined_output[:2000]},
            duration_s=dt,
        )
