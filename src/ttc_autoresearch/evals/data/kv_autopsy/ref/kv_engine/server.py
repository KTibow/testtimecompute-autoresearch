"""A cluster node: wires storage, consensus, leases and client handling to the host environment.

The host environment (``env``) is the only way a node talks to the outside world:
  env.node_id, env.peers          this node's id and every member id (including itself)
  env.send(peer, payload: bytes)  unreliable, unordered datagram to a peer
  env.reply(client, body: dict)   answer a client request
  env.set_timer(delay_ms, tag)    call ``on_timer(tag)`` after ``delay_ms`` of local monotonic time
  env.mono()                      local monotonic clock (ms); runs at a slightly node-specific rate
  env.now()                       local wall clock (ms); may be stepped by NTP at any time
  env.disk                        this node's private disk (see sim/disk.py for the exact semantics)
  env.seed                        an integer that differs per node and per process start

A crash discards the Node object and every unsynced byte on disk; the host then constructs a fresh Node
on the same disk.
"""

from __future__ import annotations

from kv_engine import config as cfg
from kv_engine.lease import LeaseTracker
from kv_engine.lsm import LSMStore
from kv_engine.metrics import Metrics
from kv_engine.mvcc import StateMachine
from kv_engine.proxy import ClientProxy
from kv_engine.raft import Raft, RaftLog
from kv_engine.sessions import SessionTable
from kv_engine.wal import HardState, WriteAheadLog


class Node:
    def __init__(self, env):
        self.env = env
        self.metrics = Metrics()
        disk = env.disk
        self.lsm = LSMStore(disk)
        meta = self.lsm.load()
        self.sessions = SessionTable()
        self.sm = StateMachine(self.lsm, self.sessions)
        self.sm.restore(meta)
        self.lsm.checkpoint = self.sm.checkpoint
        self.wal = WriteAheadLog(disk)
        recovered = self.wal.recover()
        entries = [e for e in recovered if e.index > self.sm.applied_index]
        if entries and entries[0].index != self.sm.applied_index + 1:
            entries = []
        log = RaftLog(self.sm.applied_index, self.sm.applied_term, entries)
        peers = [p for p in env.peers if p != env.node_id]
        self.lease = LeaseTracker(env, peers, cfg.LEASE_SECONDS * 1000)
        self.raft = Raft(self, env, self.wal, HardState(disk), log, self.lease)
        self.proxy = ClientProxy(self)
        self.metrics.incr("restarts")
        self.metrics.gauge("recovered_entries", len(entries))
        self.metrics.gauge("torn_frames", self.wal.torn_frames)
        self.apply_committed()
        env.set_timer(cfg.TICK_MS, "tick")

    # ------------------------------------------------------------------------------------------- host hooks
    def on_message(self, src: int, payload: bytes) -> None:
        self.metrics.incr("messages")
        self.raft.handle(src, payload)
        self.proxy.pump()

    def on_client(self, client, req: dict) -> None:
        self.metrics.incr("requests")
        self.proxy.handle(client, req)

    def on_timer(self, tag: str) -> None:
        if tag == "tick":
            self.raft.tick()
            self._background()
            self.proxy.pump()
            self.env.set_timer(cfg.TICK_MS, "tick")
        elif tag == "flush":
            self._flush()

    # ------------------------------------------------------------------------------------- raft callbacks
    def apply_committed(self) -> None:
        sm, raft = self.sm, self.raft
        while sm.applied_index < raft.commit_index:
            e = raft.log.entry(sm.applied_index + 1)
            result = sm.apply(e)
            self.proxy.on_applied(e, result)
        if self.lsm.frozen is None and self.lsm.mem_bytes >= cfg.MEMTABLE_FLUSH_BYTES:
            self.lsm.freeze()
            self.metrics.incr("freezes")
            self.env.set_timer(cfg.FLUSH_IO_MS, "flush")

    def install_snapshot(self, index: int, term: int, blob: bytes) -> None:
        self.metrics.incr("snapshots_installed")
        self.sm.install(blob, index, term)

    def on_become_leader(self) -> None:
        self.metrics.incr("leaderships")

    def on_step_down(self) -> None:
        self.metrics.incr("step_downs")
        self.proxy.on_step_down()

    # ----------------------------------------------------------------------------------------- background
    def _flush(self) -> None:
        """Background flush of the frozen memtable (completes FLUSH_IO_MS after the freeze)."""
        if self.lsm.frozen is not None:
            self.lsm.flush()
            self.raft.compact_log(self.lsm.meta["index"] - cfg.LOG_RETAIN_ENTRIES)

    def _background(self) -> None:
        if self.lsm.frozen is None and self.lsm.needs_compaction():
            self.lsm.compact(self.sm.horizon)
            self.metrics.incr("compactions")

    def stats(self) -> dict:
        return dict(self.metrics.snapshot(), role=self.raft.role, term=self.raft.term,
                    commit=self.raft.commit_index, applied=self.sm.applied_index)
