"""Deterministic discrete-event cluster simulator.  (HARNESS-OWNED: the grader uses its own pristine copy.)

Models: per-node processes built by the engine loader; a lossy, reordering, duplicating network with
(possibly asymmetric) partitions; per-node monotonic clocks with bounded rate drift and wall clocks that can
be stepped; crashes that wipe process memory and unsynced disk state (with torn writes); restarts.
Time is in milliseconds of true (simulator) time.
"""

from __future__ import annotations

import heapq
import json
import random
import time
import types

from sim.disk import PowerLoss, SimDisk

EV_MSG, EV_TIMER, EV_CREQ, EV_CRESP, EV_CTIMER, EV_CALL = range(6)
MAX_PAYLOAD = 8 * 1024 * 1024


class WallClockExceeded(BaseException):
    """Raised when a scenario exceeds its real-time budget (runaway engine)."""


class Simulation:
    def __init__(self, n_nodes: int, seed: int, net: dict, loader, wall_budget_s: float = 60.0):
        self.seed = seed
        self.rng_net = random.Random(seed * 1000003 + 11)
        self.rng_disk = random.Random(seed * 1000003 + 23)
        rng_clk = random.Random(seed * 1000003 + 37)
        self.ids = list(range(1, n_nodes + 1))
        self.loader = loader
        self.t = 0.0
        self._q: list = []
        self._seq = 0
        self.disks = {i: SimDisk() for i in self.ids}
        self.nodes: dict[int, object | None] = {i: None for i in self.ids}
        self.incarnation = {i: 0 for i in self.ids}
        self.drift = {i: rng_clk.uniform(-net.get("drift", 0.01), net.get("drift", 0.01)) for i in self.ids}
        self.offset = {i: rng_clk.uniform(-40.0, 40.0) for i in self.ids}
        self.blocked: set[tuple[int, int]] = set()
        self.net = net
        self.clients: dict[int, object] = {}
        self.client_blocked: set[int] = set()
        self.client_reach: dict[int, set[int]] = {}   # clients stranded on one side of a partition
        self.engine_errors = 0
        self.error_kinds: dict[str, int] = {}
        self.torn = 0
        self.crashes = 0
        self.msgs = 0
        self.events = 0
        self.wall_deadline = time.monotonic() + wall_budget_s
        self.torn_prob = net.get("torn", 0.0)
        self.hint_leader: int | None = None

    # ------------------------------------------------------------------------------------------- scheduling
    def _push(self, t: float, kind: int, a, b=None, c=None) -> None:
        self._seq += 1
        heapq.heappush(self._q, (t, self._seq, kind, a, b, c))

    def call_at(self, t: float, fn) -> None:
        self._push(t, EV_CALL, fn)

    def run_until(self, t_end: float) -> None:
        q = self._q
        while q and q[0][0] <= t_end:
            t, _, kind, a, b, c = heapq.heappop(q)
            self.t = t
            self.events += 1
            if (self.events & 1023) == 0 and time.monotonic() > self.wall_deadline:
                raise WallClockExceeded()
            if kind == EV_MSG:
                self._deliver(a, b, c)
            elif kind == EV_TIMER:
                nid, inc = a
                node = self.nodes[nid]
                if node is not None and self.incarnation[nid] == inc:
                    self._guard(nid, node.on_timer, b)
            elif kind == EV_CREQ:
                nid, cid = a
                node = self.nodes[nid]
                if node is not None:
                    try:
                        req = json.loads(b)
                    except ValueError:
                        continue
                    self._guard(nid, node.on_client, cid, req)
            elif kind == EV_CRESP:
                cl = self.clients.get(a)
                if cl is not None:
                    cl.on_response(json.loads(b))
            elif kind == EV_CTIMER:
                cl = self.clients.get(a)
                if cl is not None:
                    cl.on_timer(b)
            elif kind == EV_CALL:
                a()
        self.t = max(self.t, t_end)

    # ---------------------------------------------------------------------------------------------- nodes
    def _guard(self, nid: int, fn, *args) -> None:
        try:
            fn(*args)
        except WallClockExceeded:
            raise
        except PowerLoss:
            self.torn += 1
            self._kill(nid)
        except Exception as e:  # an engine exception kills the process, like an uncaught error would
            self.engine_errors += 1
            k = type(e).__name__
            self.error_kinds[k] = self.error_kinds.get(k, 0) + 1
            if self.nodes.get(nid) is not None:
                self.crash(nid, torn=False)
                self.call_at(self.t + 300.0, lambda nid=nid: self.start(nid))

    def _env(self, nid: int, inc: int):
        sim = self
        peers = tuple(self.ids)

        def alive() -> bool:
            return sim.incarnation[nid] == inc and sim.nodes[nid] is not None

        def send(peer, payload) -> None:
            if not alive() or peer not in sim.nodes or peer == nid:
                return
            if type(payload) is not bytes:
                payload = bytes(payload)
            if len(payload) > MAX_PAYLOAD:
                return
            sim._net_send(nid, peer, payload)

        def reply(client, body) -> None:
            if not alive():
                return
            try:
                data = json.dumps(body)
            except (TypeError, ValueError):
                return
            sim._client_resp(nid, client, data)

        def set_timer(delay, tag) -> None:
            if not alive():
                return
            delay = float(delay)
            if not delay >= 0.05:
                delay = 0.05
            sim._push(sim.t + delay / (1.0 + sim.drift[nid]), EV_TIMER, (nid, inc), tag)

        def mono() -> float:
            return sim.t * (1.0 + sim.drift[nid])

        def now() -> float:
            return sim.t + sim.offset[nid] + 1.7e12

        return types.SimpleNamespace(node_id=nid, peers=peers, send=send, reply=reply, set_timer=set_timer,
                                     mono=mono, now=now, disk=self.disks[nid].api(),
                                     seed=(self.seed * 7919 + nid * 104729 + inc * 15485863) & 0x7FFFFFFF)

    def start(self, nid: int) -> None:
        if self.nodes[nid] is not None:
            return
        self.incarnation[nid] += 1
        inc = self.incarnation[nid]
        env = self._env(nid, inc)
        try:
            self.nodes[nid] = _Booting()
            node = self.loader.new_node(env)
        except WallClockExceeded:
            raise
        except PowerLoss:
            self.torn += 1
            self._kill(nid)
            self.call_at(self.t + 300.0, lambda: self.start(nid))
            return
        except Exception as e:
            self.nodes[nid] = None
            self.engine_errors += 1
            k = "boot:" + type(e).__name__
            self.error_kinds[k] = self.error_kinds.get(k, 0) + 1
            self.call_at(self.t + 500.0, lambda: self.start(nid))
            return
        if self.incarnation[nid] == inc:
            self.nodes[nid] = node

    def crash(self, nid: int, torn: bool = True) -> None:
        """Kill a node. With probability ``torn_prob`` power fails during its next disk append instead
        (within a short window), tearing that write."""
        if self.nodes[nid] is None:
            return
        if torn and self.rng_disk.random() < self.torn_prob:
            self.disks[nid].armed = random.Random(self.rng_disk.randrange(1 << 30))
            self.call_at(self.t + 40.0, lambda: self._power_loss_deadline(nid))
            return
        self._kill(nid)

    def _power_loss_deadline(self, nid: int) -> None:
        disk = self.disks[nid]
        if disk.armed is not None:
            disk.armed = None
            self._kill(nid)

    def _kill(self, nid: int) -> None:
        if self.nodes[nid] is None:
            return
        self.nodes[nid] = None
        self.incarnation[nid] += 1
        self.crashes += 1
        self.disks[nid].crash(self.rng_disk, 0.0)

    def is_up(self, nid: int) -> bool:
        return self.nodes[nid] is not None

    # -------------------------------------------------------------------------------------------- network
    def _delay(self) -> float:
        n = self.net
        d = n.get("base", 1.0) + self.rng_net.random() * n.get("jitter", 2.0)
        if self.rng_net.random() < n.get("spike_p", 0.0):
            d += self.rng_net.random() * n.get("spike", 50.0)
        return d

    def _net_send(self, src: int, dst: int, payload: bytes) -> None:
        self.msgs += 1
        if (src, dst) in self.blocked:
            return
        r = self.rng_net
        if r.random() < self.net.get("drop", 0.0):
            return
        self._push(self.t + self._delay(), EV_MSG, dst, src, payload)
        if r.random() < self.net.get("dup", 0.0):
            self._push(self.t + self._delay() * 3.0, EV_MSG, dst, src, payload)

    def _deliver(self, dst: int, src: int, payload: bytes) -> None:
        node = self.nodes[dst]
        if node is None or (src, dst) in self.blocked:
            return
        self._guard(dst, node.on_message, src, payload)

    def client_send(self, cid: int, nid: int, req: dict) -> None:
        if cid in self.client_blocked or nid not in self.nodes:
            return
        reach = self.client_reach.get(cid)
        if reach is not None and nid not in reach:
            return
        r = self.rng_net
        if r.random() < self.net.get("cdrop", 0.0):
            return
        data = json.dumps(req)
        self._push(self.t + self._delay(), EV_CREQ, (nid, cid), data)
        if r.random() < self.net.get("cdup", 0.0):
            self._push(self.t + self._delay() * 4.0 + r.random() * self.net.get("cdup_delay", 40.0), EV_CREQ,
                       (nid, cid), data)

    def _client_resp(self, nid: int, cid, data: str) -> None:
        if cid not in self.clients or cid in self.client_blocked:
            return
        reach = self.client_reach.get(cid)
        if reach is not None and nid not in reach:
            return
        if self.rng_net.random() < self.net.get("cdrop", 0.0):
            return
        self._push(self.t + self._delay(), EV_CRESP, cid, data)

    def client_timer(self, cid: int, delay: float, token) -> None:
        self._push(self.t + delay, EV_CTIMER, cid, token)

    # ------------------------------------------------------------------------------------------- faults
    def partition(self, groups: list[list[int]]) -> None:
        self.blocked = set()
        self.client_reach = {}
        for g in groups:
            for h in groups:
                if g is h:
                    continue
                for a in g:
                    for b in h:
                        self.blocked.add((a, b))

    def block_one_way(self, a: int, b: int) -> None:
        self.blocked.add((a, b))

    def heal(self) -> None:
        self.blocked = set()
        self.client_reach = {}

    def strand_clients(self, side: list[int], rest: list[int], rng: random.Random, frac: float) -> None:
        """Put roughly ``frac`` of the clients on ``side`` of a partition, the others on ``rest``."""
        self.client_reach = {}
        for cid in sorted(self.clients):
            self.client_reach[cid] = set(side) if rng.random() < frac else set(rest)

    def step_clock(self, nid: int, delta_ms: float) -> None:
        self.offset[nid] += delta_ms

    def disk_bytes(self) -> int:
        return sum(d.total for d in self.disks.values())


class _Booting:
    """Placeholder while a node's constructor runs (it may already send messages and set timers)."""

    def on_message(self, src, payload):
        pass

    def on_timer(self, tag):
        pass

    def on_client(self, client, req):
        pass
