"""Happy-path functional test: a healthy 3-node cluster, one client, no faults.

Usage: python3 smoke_test.py      (exit status 0 and "smoke: OK" on success)
"""

from __future__ import annotations

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sim.core import Simulation  # noqa: E402
from sim.loader import EngineLoader, check_policy, read_sources  # noqa: E402
from sim.workload import Client  # noqa: E402


def script(c: Client, out: list):
    def call(req):
        r = yield from c.call(req, deadline=5000.0)
        if r is None:
            raise AssertionError(f"no answer to {req}")
        return r

    def check(cond, what):
        if not cond:
            raise AssertionError(what)

    for i in range(30):
        r = yield from call({"op": "put", "key": f"k{i}", "val": f"v{i}|a", "seq": c.next_seq()})
        check(r.get("ok"), f"put k{i}: {r}")
    for i in range(30):
        r = yield from call({"op": "get", "key": f"k{i}"})
        check(r.get("val") == f"v{i}|a", f"get k{i}: {r}")
    for i in range(0, 30, 3):
        r = yield from call({"op": "del", "key": f"k{i}", "seq": c.next_seq()})
        check(r.get("ok"), f"del k{i}: {r}")
    r = yield from call({"op": "get", "keys": [f"k{i}" for i in range(6)]})
    check(r.get("vals") == [None, "v1|a", "v2|a", None, "v4|a", "v5|a"], f"multi-get: {r}")
    # transactions: setup, transfer, read back at a snapshot
    r = yield from call({"op": "begin"})
    ts = r["ts"]
    r = yield from call({"op": "commit", "ts": ts, "reads": [], "writes": [["a", "100"], ["b", "100"]],
                         "seq": c.next_seq()})
    check(r.get("committed") is True, f"setup txn: {r}")
    for _ in range(5):
        r = yield from call({"op": "begin"})
        ts = r["ts"]
        r = yield from call({"op": "read", "keys": ["a", "b"], "ts": ts})
        a, b = (int(v) for v in r["vals"])
        r = yield from call({"op": "commit", "ts": ts, "reads": ["a", "b"], "writes": [["a", str(a - 7)],
                                                                                       ["b", str(b + 7)]],
                             "seq": c.next_seq()})
        check(r.get("committed") is True, f"transfer: {r}")
    r = yield from call({"op": "begin"})
    r = yield from call({"op": "read", "keys": ["a", "b"], "ts": r["ts"]})
    check(r.get("vals") == ["65", "135"], f"balances: {r}")
    # a commit based on a stale snapshot must abort
    r = yield from call({"op": "begin"})
    old = r["ts"]
    r = yield from call({"op": "put", "key": "a", "val": "1", "seq": c.next_seq()})
    r = yield from call({"op": "commit", "ts": old, "reads": ["a"], "writes": [["a", "999"]], "seq": c.next_seq()})
    check(r.get("committed") is False, f"conflicting commit must abort: {r}")
    # snapshot reads see the past
    r = yield from call({"op": "read", "keys": ["a"], "ts": old})
    check(r.get("vals") == ["65"], f"snapshot read: {r}")
    # retried command with the same seq executes once
    seq = c.next_seq()
    r = yield from call({"op": "put", "key": "dup", "val": "first", "seq": seq})
    r = yield from call({"op": "put", "key": "dup", "val": "second", "seq": seq})
    r = yield from call({"op": "get", "key": "dup"})
    check(r.get("val") == "first", f"idempotent retry: {r}")
    out.append("ok")


def main() -> int:
    src = read_sources(os.path.join(HERE, "kv_engine"))
    errs = check_policy(src)
    if errs:
        print("engine code policy violations:\n  " + "\n  ".join(errs[:20]))
        return 1
    sim = Simulation(3, 4242, {"base": 1.0, "jitter": 2.0, "drift": 0.005}, EngineLoader(src))
    for i, nid in enumerate(sim.ids):
        sim.call_at(1.0 + i, lambda nid=nid: sim.start(nid))
    out: list = []
    c = Client(sim, 7, random.Random(1), None)
    sim.clients[7] = c
    err: list = []

    def go():
        gen = script(c, out)

        def wrapped():
            try:
                yield from gen
            except AssertionError as e:
                err.append(str(e))
        c.run(wrapped())
    sim.call_at(400.0, go)
    sim.run_until(30000.0)
    if err or out != ["ok"] or sim.engine_errors:
        print("smoke: FAILED", err or ("engine errors" if sim.engine_errors else "did not finish"))
        return 1
    print("smoke: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
