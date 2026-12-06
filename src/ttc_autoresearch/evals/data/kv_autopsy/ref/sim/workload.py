"""Closed-loop clients and the operation history they record.  (HARNESS-OWNED.)

Each client runs one operation at a time as a generator that yields ``('send', node, request)`` or
``('sleep', ms)``. Requests time out after REQ_TIMEOUT_MS and are retried (same ``cid``/``seq``, so the
cluster can de-duplicate) on another node until OP_DEADLINE_MS, after which the outcome is *unknown*.

Workloads:
  reg   single-key get/put/del on a Zipf-skewed keyspace; every put writes a unique value
  (spec "readers": extra read-only clients doing single-key gets on the same keyspace)
  bank  transfers between accounts (read two balances at a snapshot, commit both updates) and audits
        (read every balance at one snapshot: the total must never change)
  ctr   read-increment-commit on counters (final value must equal the number of committed increments,
        up to increments whose outcome is unknown)
  skew  pairs (a, b) with the constraint a + b >= 1: a transaction that sees a + b == 2 may set one to 0
"""

from __future__ import annotations

import random

REQ_TIMEOUT_MS = 220.0
OP_DEADLINE_MS = 2500.0
BANK_START = 100


class History:
    def __init__(self) -> None:
        self.reg: list[list] = []          # [kind, key, vid, inv, resp|None]; kind in w/d/r
        self.audits: list[int | None] = []  # bank audit sums (None: a balance was missing)
        self.counters: dict[str, list[int]] = {}  # key -> [committed, unknown]
        self.skew_zero = 0
        self.skew_seen = 0
        self.missing = 0
        self.acked = 0
        self.acked_after: list[float] = []
        self.final: dict = {}

    def to_json(self) -> dict:
        return {"reg": self.reg, "audits": self.audits, "counters": self.counters, "skew_zero": self.skew_zero,
                "skew_seen": self.skew_seen, "missing": self.missing, "acked": self.acked, "final": self.final}


def _num(v) -> int | None:
    if v is None:
        return None
    try:
        return int(str(v).split("|")[0])
    except ValueError:
        return None


class Client:
    def __init__(self, sim, cid: int, rng: random.Random, driver):
        self.sim = sim
        self.cid = cid
        self.rng = rng
        self.driver = driver
        self.seq = 0
        self.rid = 0
        self.wait = None
        self.gen = None
        self.target = rng.choice(sim.ids)
        self.attempts: set[int] = set()
        self.waiting_send = False
        self.read_only = False

    # ----------------------------------------------------------------------------------------- plumbing
    def run(self, gen, on_done=None) -> None:
        self.gen = gen
        self.on_done = on_done
        self._step(None)

    def _step(self, value) -> None:
        try:
            act = self.gen.send(value)
        except StopIteration:
            self.gen = None
            cb = self.on_done
            if cb is not None:
                cb(self)
            return
        self.rid += 1
        self.wait = self.rid
        if act[0] == "send":
            req = act[2]
            req["rid"] = self.rid
            req["cid"] = self.cid
            self.attempts.add(self.rid)
            self.waiting_send = True
            self.sim.client_send(self.cid, act[1], req)
            self.sim.client_timer(self.cid, REQ_TIMEOUT_MS, self.rid)
        else:
            self.waiting_send = False
            self.sim.client_timer(self.cid, act[1], self.rid)

    def on_response(self, resp: dict) -> None:
        # Any attempt of the operation in progress may answer it (attempts are retries of one idempotent op).
        if self.gen is not None and self.wait is not None and self.waiting_send and resp.get("rid") in self.attempts:
            self.wait = None
            self._step(resp)

    def on_timer(self, token) -> None:
        if self.gen is not None and token == self.wait:
            self.wait = None
            self._step(None)

    def next_seq(self) -> int:
        self.seq += 1
        return self.seq

    def _other(self, node: int) -> int:
        ids = self.sim.ids
        return ids[(ids.index(node) + 1 + self.rng.randrange(len(ids) - 1)) % len(ids)]

    def call(self, req: dict, target: int | None = None, deadline: float = OP_DEADLINE_MS):
        """Send ``req`` until it gets a definite answer; returns the reply dict or None (gave up)."""
        start = self.sim.t
        node = self.target if target is None else target
        self.attempts = set()
        while self.sim.t - start < deadline:
            resp = yield ("send", node, dict(req))
            if resp is None:
                node = self._other(node)
                if target is None:
                    self.target = node
                continue
            err = resp.get("err")
            if err is None:
                if target is None:
                    self.target = node
                if req.get("op") in ("put", "del", "commit"):
                    self.sim.hint_leader = node
                return resp
            if err == "not_leader":
                hint = resp.get("leader")
                if hint in self.sim.ids and hint != node:
                    node = hint
                    yield ("sleep", 2.0)
                else:
                    node = self._other(node)
                    yield ("sleep", 15.0)
                continue
            if err == "retry":
                yield ("sleep", 5.0)
                continue
            return resp
        return None


class Driver:
    """Generates operations for every client and records the history."""

    def __init__(self, sim, spec: dict, rng: random.Random):
        self.sim = sim
        self.spec = spec
        self.rng = rng
        self.h = History()
        self.n_keys = spec.get("keys", 40)
        self.keys = [f"k{i:03d}" for i in range(self.n_keys)]
        self.accounts = [f"acct{i:02d}" for i in range(spec.get("accounts", 6))]
        self.ctrs = [f"ctr{i}" for i in range(spec.get("counters", 3))]
        self.pairs = [(f"skA{i}", f"skB{i}") for i in range(spec.get("pairs", 3))]
        mix = spec.get("mix", {"reg": 1.0})
        self.mix = [(k, float(v)) for k, v in sorted(mix.items()) if v > 0]
        self.pad = spec.get("pad", (16, 96))
        self.del_ratio = spec.get("del_ratio", 0.1)
        self.read_ratio = spec.get("read_ratio", 0.5)
        self.zipf = spec.get("zipf", 1.6)
        self.think = spec.get("think", (2.0, 12.0))
        self.audit_gap = float(spec.get("audit_gap", 0.0))
        self.txn_pad = spec.get("txn_pad", (0, 0))
        self.stop_at = 0.0
        self.measure_from = 0.0
        self.counters = self.h.counters
        for c in self.ctrs:
            self.counters[c] = [0, 0]
        self.clients: list[Client] = []
        self.ready = False

    # --------------------------------------------------------------------------------------- lifecycle
    def make_client(self, cid: int) -> Client:
        c = Client(self.sim, cid, random.Random(self.rng.randrange(1 << 30)), self)
        self.sim.clients[cid] = c
        return c

    def setup(self, on_ready) -> None:
        c = self.make_client(1000)

        def gen():
            writes = [[a, f"{BANK_START}|init"] for a in self.accounts]
            writes += [[k, "0|init"] for k in self.ctrs]
            writes += [[k, "1|init"] for p in self.pairs for k in p]
            while True:
                r = yield from c.call({"op": "begin"}, deadline=1e9)
                if r is None or "ts" not in r:
                    continue
                seq = c.next_seq()
                r = yield from c.call({"op": "commit", "ts": r["ts"], "reads": [], "writes": writes, "seq": seq},
                                      deadline=1e9)
                if r is not None and r.get("committed"):
                    return

        c.run(gen(), lambda _c: on_ready())

    def start_clients(self, n: int, stop_at: float, measure_from: float) -> None:
        self.stop_at = stop_at
        self.measure_from = measure_from
        readers = int(self.spec.get("readers", 0))
        for i in range(n + readers):
            c = self.make_client(1 + i)
            c.read_only = i >= n
            self.clients.append(c)
            self.sim.call_at(self.sim.t + self.rng.random() * 20.0, lambda c=c: self._next(c))

    def _next(self, c: Client) -> None:
        if self.sim.t >= self.stop_at:
            return
        if c.read_only:
            c.run(self._op_read(c), self._done)
            return
        r = c.rng.random() * sum(w for _, w in self.mix)
        kind = self.mix[-1][0]
        for k, w in self.mix:
            if r < w:
                kind = k
                break
            r -= w
        gen = getattr(self, "_op_" + kind)(c)
        c.run(gen, self._done)

    def _done(self, c: Client) -> None:
        lo, hi = self.think
        self.sim.call_at(self.sim.t + lo + c.rng.random() * (hi - lo), lambda: self._next(c))

    def _ack(self) -> None:
        self.h.acked += 1
        self.h.acked_after.append(self.sim.t)

    def _key(self, c: Client) -> str:
        return self.keys[min(self.n_keys - 1, int(self.n_keys * (c.rng.random() ** self.zipf)))]

    # ------------------------------------------------------------------------------------------- reg
    def _op_read(self, c: Client):
        """Read-only clients (dashboards, caches): linearizable single-key gets."""
        key = self._key(c)
        inv = round(self.sim.t, 3)
        resp = yield from c.call({"op": "get", "key": key}, deadline=600.0)
        if resp is not None and "val" in resp:
            v = resp["val"]
            self.h.reg.append(["r", key, None if v is None else str(v).split("|")[0], inv, round(self.sim.t, 3)])
            self._ack()

    def _op_reg(self, c: Client):
        key = self._key(c)
        r = c.rng.random()
        inv = round(self.sim.t, 3)
        if r < self.read_ratio:
            resp = yield from c.call({"op": "get", "key": key})
            if resp is not None and "val" in resp:
                v = resp["val"]
                vid = None if v is None else str(v).split("|")[0]
                self.h.reg.append(["r", key, vid, inv, round(self.sim.t, 3)])
                self._ack()
            return
        seq = c.next_seq()
        vid = f"{c.cid}.{seq}"
        if r < self.read_ratio + self.del_ratio:
            resp = yield from c.call({"op": "del", "key": key, "seq": seq})
            kind = "d"
        else:
            lo, hi = self.pad
            val = vid + "|" + "x" * c.rng.randint(lo, hi)
            resp = yield from c.call({"op": "put", "key": key, "val": val, "seq": seq})
            kind = "w"
        ok = resp is not None and resp.get("ok")
        self.h.reg.append([kind, key, vid, inv, round(self.sim.t, 3) if ok else None])
        if ok:
            self._ack()

    # ----------------------------------------------------------------------------------------- txns
    def _txn(self, c: Client, read_keys: list[str], decide, read_anywhere: bool = True):
        """Run an optimistic transaction. ``decide(values)`` returns writes, or None for read-only.
        Returns 'committed' | 'aborted' | 'unknown' | 'failed' | 'readonly'."""
        for _attempt in range(3):
            r = yield from c.call({"op": "begin"})
            if r is None or "ts" not in r:
                return "failed"
            ts = r["ts"]
            target = c.rng.choice(self.sim.ids) if read_anywhere else None
            r = yield from c.call({"op": "read", "keys": read_keys, "ts": ts}, target=target)
            if r is None:
                return "failed"
            if r.get("err") == "too_old" or "vals" not in r:
                yield ("sleep", 5.0)
                continue
            vals = [_num(v) for v in r["vals"]]
            if any(v is None for v in vals):
                self.h.missing += 1
                return "failed"
            writes = decide(vals)
            if writes is None:
                return "readonly"
            seq = c.next_seq()
            r = yield from c.call({"op": "commit", "ts": ts, "reads": read_keys, "writes": writes, "seq": seq})
            if r is None:
                return "unknown"
            if r.get("committed"):
                return "committed"
            if r.get("committed") is False:
                yield ("sleep", 3.0 + c.rng.random() * 10.0)
                continue
            return "unknown"
        return "aborted"

    def _slow_audit(self, c: Client):
        """A long-running report: reads the balances one at a time at one snapshot."""
        for _attempt in range(3):
            r = yield from c.call({"op": "begin"})
            if r is None or "ts" not in r:
                return
            ts = r["ts"]
            vals = []
            for a in self.accounts:
                yield ("sleep", self.audit_gap * (0.5 + c.rng.random()))
                r = yield from c.call({"op": "read", "keys": [a], "ts": ts}, target=c.rng.choice(self.sim.ids))
                if r is None:
                    return
                if "vals" not in r:
                    break
                vals.append(_num(r["vals"][0]))
            else:
                if any(v is None for v in vals):
                    self.h.missing += 1
                    return
                self.h.audits.append(sum(vals))
                self._ack()
                return

    def _tpad(self, c: Client) -> str:
        lo, hi = self.txn_pad
        return "x" * c.rng.randint(lo, hi) if hi > 0 else ""

    def _op_bank(self, c: Client):
        if self.audit_gap and c.rng.random() < 0.15:
            yield from self._slow_audit(c)
            return
        if c.rng.random() < 0.25:
            sums = []
            out = yield from self._txn(c, list(self.accounts), lambda vals: sums.append(sum(vals)))
            if out == "readonly" and sums:
                self.h.audits.append(sums[0])
                self._ack()
            return
        a, b = c.rng.sample(self.accounts, 2)
        amt = c.rng.randint(1, 20)
        out = yield from self._txn(c, [a, b], lambda v: [[a, f"{v[0] - amt}|t{self._tpad(c)}"],
                                                            [b, f"{v[1] + amt}|t{self._tpad(c)}"]])
        if out in ("committed", "aborted"):
            self._ack()

    def _op_ctr(self, c: Client):
        k = c.rng.choice(self.ctrs)
        out = yield from self._txn(c, [k], lambda v: [[k, f"{v[0] + 1}|c{self._tpad(c)}"]])
        if out == "committed":
            self.counters[k][0] += 1
            self._ack()
        elif out == "unknown":
            self.counters[k][1] += 1
        elif out == "aborted":
            self._ack()

    def _op_skew(self, c: Client):
        a, b = c.rng.choice(self.pairs)
        pick = c.rng.random() < 0.5

        def decide(v):
            self.h.skew_seen += 1
            if v[0] + v[1] <= 0:
                self.h.skew_zero += 1
                return [[a, "1|r"], [b, "1|r"]]
            if v[0] + v[1] >= 2:
                return [[a, "0|s"]] if pick else [[b, "0|s"]]
            return [[a, "1|s"]] if v[0] == 0 else [[b, "1|s"]]

        out = yield from self._txn(c, [a, b], decide)
        if out in ("committed", "aborted"):
            self._ack()

    # -------------------------------------------------------------------------------------- final audit
    def final_audit(self, on_done) -> None:
        c = self.make_client(2000)
        fin = self.h.final

        def gen():
            regs = {}
            for i in range(0, len(self.keys), 20):
                chunk = self.keys[i:i + 20]
                r = yield from c.call({"op": "get", "keys": chunk}, deadline=7000.0)
                if r is None or "vals" not in r:
                    return
                for k, v in zip(chunk, r["vals"]):
                    regs[k] = None if v is None else str(v).split("|")[0]
            keys = list(self.accounts) + list(self.ctrs) + [k for p in self.pairs for k in p]
            vals = None
            for _ in range(5):
                r = yield from c.call({"op": "begin"}, deadline=7000.0)
                if r is None or "ts" not in r:
                    return
                r = yield from c.call({"op": "read", "keys": keys, "ts": r["ts"]}, deadline=7000.0)
                if r is None:
                    return
                if "vals" in r:
                    vals = [_num(v) for v in r["vals"]]
                    break
            if vals is None:
                return
            fin["reg"] = regs
            fin["txn"] = dict(zip(keys, vals))
            fin["ok"] = True

        c.run(gen(), lambda _c: on_done())
