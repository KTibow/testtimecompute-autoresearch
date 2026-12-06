"""Raft consensus: leader election, log replication, commitment, log compaction and snapshot transfer.

Differences from the textbook protocol worth knowing about:
  * Leader stickiness: a node that heard from a live leader within ``ELECTION_MIN_MS`` (or that restarted
    less than ``BOOT_QUIET_MS`` ago) ignores vote requests entirely, without adopting their term. This is
    what makes leader read leases safe, and it keeps rejoining nodes from deposing a healthy leader.
  * Check-quorum: a leader that has not had a round acknowledged by a quorum for ``ELECTION_MIN_MS``
    steps down.
  * Replication is pipelined: ``next_index`` advances optimistically when entries are sent; every heartbeat
    rewinds it to ``match_index + 1`` so anything lost in flight is retransmitted.
  * The log is compacted up to the storage engine's last flushed checkpoint (minus a retention window);
    followers that fall behind the compaction point receive the full state machine as a snapshot.
"""

from __future__ import annotations

import random

from kv_engine import config as cfg
from kv_engine.codec import (AppendRequest, AppendResponse, CodecError, Entry, SnapshotRequest, VoteRequest,
                             VoteResponse, decode_message, encode_append, encode_append_resp, encode_snapshot,
                             encode_vote, encode_vote_resp)

FOLLOWER, CANDIDATE, LEADER = "follower", "candidate", "leader"
_NEVER = float("-inf")


class RaftLog:
    """In-memory log suffix after the last compaction point (``snap_index``/``snap_term``)."""

    def __init__(self, snap_index: int, snap_term: int, entries: list[Entry]):
        self.snap_index = snap_index
        self.snap_term = snap_term
        self.entries = entries

    @property
    def last_index(self) -> int:
        return self.snap_index + len(self.entries)

    @property
    def last_term(self) -> int:
        return self.entries[-1].term if self.entries else self.snap_term

    def term_at(self, index: int) -> int | None:
        if index == self.snap_index:
            return self.snap_term
        if self.snap_index < index <= self.last_index:
            return self.entries[index - self.snap_index - 1].term
        return None

    def entry(self, index: int) -> Entry:
        return self.entries[index - self.snap_index - 1]

    def slice(self, lo: int, hi: int) -> list[Entry]:
        base = self.snap_index + 1
        return self.entries[max(lo - base, 0):max(hi - base, 0)]

    def append(self, entries: list[Entry]) -> None:
        self.entries.extend(entries)

    def truncate_from(self, index: int) -> None:
        del self.entries[index - self.snap_index - 1:]

    def compact_to(self, index: int, term: int) -> None:
        del self.entries[:index - self.snap_index]
        self.snap_index = index
        self.snap_term = term

    def reset(self, index: int, term: int) -> None:
        self.entries = []
        self.snap_index = index
        self.snap_term = term


class Raft:
    def __init__(self, node, env, wal, hardstate, log: RaftLog, lease):
        self.node = node
        self.env = env
        self.id = env.node_id
        self.peers = [p for p in env.peers if p != self.id]
        self.quorum = (len(self.peers) + 1) // 2 + 1
        self.wal = wal
        self.hardstate = hardstate
        self.log = log
        self.lease = lease
        self.term, self.voted_for = hardstate.load()
        self.role = FOLLOWER
        self.leader_id: int | None = None
        self.commit_index = log.snap_index
        self.rng = random.Random(env.seed)
        self.started = env.mono()
        self.last_leader_contact = _NEVER
        self.election_deadline = 0.0
        self._reset_election_timer()
        self.votes: set[int] = set()
        self.next_index: dict[int, int] = {}
        self.match_index: dict[int, int] = {}
        self.probing: dict[int, bool] = {}
        self.snapshot_sent: dict[int, float] = {}
        self.noop_index = 0
        self.last_heartbeat = _NEVER
        self.leader_since = _NEVER
        self.elections = 0

    # ----------------------------------------------------------------------------------------------- basics
    def is_leader(self) -> bool:
        return self.role == LEADER

    def _persist(self) -> None:
        self.hardstate.save(self.term, self.voted_for)

    def _reset_election_timer(self) -> None:
        self.election_deadline = self.env.mono() + cfg.ELECTION_MIN_MS + self.rng.random() * cfg.ELECTION_JITTER_MS

    def _become_follower(self, term: int, leader: int | None) -> None:
        if term > self.term:
            self.term = term
            self.voted_for = None
            self._persist()
        was_leader = self.role == LEADER
        self.role = FOLLOWER
        self.leader_id = leader
        if was_leader:
            self.node.on_step_down()

    def _accept_leader(self, term: int, leader: int) -> None:
        if term > self.term or self.role != FOLLOWER:
            self._become_follower(term, leader)
        self.leader_id = leader
        self.last_leader_contact = self.env.mono()
        self._reset_election_timer()

    def _sticky(self, now: float) -> bool:
        if self.role == LEADER:
            return True
        return (now - self.last_leader_contact < cfg.ELECTION_MIN_MS) or (now - self.started < cfg.BOOT_QUIET_MS)

    # ------------------------------------------------------------------------------------------------- timer
    def tick(self) -> None:
        now = self.env.mono()
        if self.role == LEADER:
            if self.lease.now() - max(self.lease.quorum_contact(), self.leader_since) > cfg.ELECTION_MIN_MS:
                self._become_follower(self.term, None)
                self._reset_election_timer()
                return
            if now - self.last_heartbeat >= cfg.HEARTBEAT_MS:
                self.broadcast()
            self.lease.expire_rounds(cfg.ROUND_HISTORY_MS)
        elif now >= self.election_deadline:
            self._start_election()

    # ---------------------------------------------------------------------------------------------- election
    def _start_election(self) -> None:
        self.term += 1
        self.role = CANDIDATE
        self.voted_for = self.id
        self.leader_id = None
        self._persist()
        self.votes = {self.id}
        self.elections += 1
        self._reset_election_timer()
        if len(self.votes) >= self.quorum:
            self._become_leader()
            return
        msg = encode_vote(VoteRequest(self.term, self.id, self.log.last_index, self.log.last_term))
        for p in self.peers:
            self.env.send(p, msg)

    def _on_vote(self, src: int, m: VoteRequest) -> None:
        now = self.env.mono()
        if m.term < self.term:
            self.env.send(src, encode_vote_resp(VoteResponse(self.term, False)))
            return
        if m.term > self.term:
            if self._sticky(now):
                self.env.send(src, encode_vote_resp(VoteResponse(self.term, False)))
                return
            self._become_follower(m.term, None)
        up_to_date = (m.last_term > self.log.last_term or
                      (m.last_term == self.log.last_term and m.last_index >= self.log.last_index))
        grant = up_to_date and self.voted_for in (None, m.candidate) and now - self.started >= cfg.BOOT_QUIET_MS
        if grant:
            self.voted_for = m.candidate
            self._persist()
            self._reset_election_timer()
        self.env.send(src, encode_vote_resp(VoteResponse(self.term, grant)))

    def _on_vote_resp(self, src: int, m: VoteResponse) -> None:
        if m.term > self.term:
            self._become_follower(m.term, None)
            self._reset_election_timer()
            return
        if self.role == CANDIDATE and m.term == self.term and m.granted:
            self.votes.add(src)
            if len(self.votes) >= self.quorum:
                self._become_leader()

    def _become_leader(self) -> None:
        self.role = LEADER
        self.leader_id = self.id
        self.leader_since = self.lease.now()
        nxt = self.log.last_index + 1
        self.next_index = {p: nxt for p in self.peers}
        self.match_index = {p: 0 for p in self.peers}
        self.probing = {p: True for p in self.peers}
        self.snapshot_sent = {}
        self.lease.reset()
        self.noop_index = self.propose(cfg.ENTRY_NOOP, b"", replicate=False)
        self.broadcast()
        self.node.on_become_leader()

    # ------------------------------------------------------------------------------------------- replication
    def propose(self, kind: int, data: bytes, replicate: bool = True) -> int | None:
        if self.role != LEADER:
            return None
        e = Entry(self.term, self.log.last_index + 1, kind, data)
        self.log.append([e])
        self.wal.append([e])
        if replicate:
            for p in self.peers:
                if self.next_index[p] == e.index:
                    self._send_append(p)
        self._maybe_commit()
        return e.index

    def broadcast(self) -> None:
        self.last_heartbeat = self.env.mono()
        for p in self.peers:
            if not self.probing[p]:
                self.next_index[p] = self.match_index[p] + 1
            self._send_append(p)

    def _send_append(self, p: int) -> None:
        ni = self.next_index[p]
        if ni <= self.log.snap_index:
            self._send_snapshot(p)
            return
        prev = ni - 1
        entries = self.log.slice(ni, ni + cfg.MAX_APPEND_BATCH)
        rnd = self.lease.next_round()
        msg = AppendRequest(self.term, self.id, prev, self.log.term_at(prev), self.commit_index, rnd, entries)
        self.env.send(p, encode_append(msg))
        if entries:
            self.next_index[p] = entries[-1].index + 1

    def _send_snapshot(self, p: int) -> None:
        now = self.env.mono()
        if now - self.snapshot_sent.get(p, _NEVER) < cfg.SNAPSHOT_RETRY_MS:
            return
        index = self.node.sm.applied_index
        term = self.log.term_at(index)
        if term is None:
            return
        self.snapshot_sent[p] = now
        blob = self.node.sm.snapshot_blob()
        rnd = self.lease.next_round()
        self.env.send(p, encode_snapshot(SnapshotRequest(self.term, self.id, index, term, rnd, blob)))
        self.next_index[p] = index + 1

    def _on_append(self, src: int, m: AppendRequest) -> None:
        if m.term < self.term:
            self.env.send(src, encode_append_resp(AppendResponse(self.term, False, 0, 0, m.round)))
            return
        self._accept_leader(m.term, src)
        log = self.log
        if m.prev_index > log.last_index:
            self._reject(src, m, log.last_index + 1)
            return
        entries = m.entries
        if m.prev_index < log.snap_index:
            entries = entries[log.snap_index - m.prev_index:]
        elif log.term_at(m.prev_index) != m.prev_term:
            conflict_term = log.term_at(m.prev_index)
            i = m.prev_index
            floor = max(log.snap_index, self.commit_index)
            while i - 1 > floor and log.term_at(i - 1) == conflict_term:
                i -= 1
            self._reject(src, m, i)
            return
        start = None
        for j, e in enumerate(entries):
            if e.index > log.last_index:
                start = j
                break
            if log.term_at(e.index) != e.term:
                log.truncate_from(e.index)
                self.wal.truncate_from(e.index)
                start = j
                break
        if start is not None:
            new = entries[start:]
            log.append(new)
            self.wal.append(new)
        last_new = m.prev_index + len(m.entries)
        if m.commit > self.commit_index:
            target = min(m.commit, last_new)
            if target > self.commit_index:
                self.commit_index = target
                self.node.apply_committed()
        self.env.send(src, encode_append_resp(AppendResponse(self.term, True, last_new, 0, m.round)))

    def _reject(self, src: int, m: AppendRequest, hint: int) -> None:
        self.env.send(src, encode_append_resp(AppendResponse(self.term, False, 0, hint, m.round)))

    def _on_append_resp(self, src: int, m: AppendResponse) -> None:
        if m.term > self.term:
            self._become_follower(m.term, None)
            self._reset_election_timer()
            return
        if self.role != LEADER or m.term != self.term or src not in self.next_index:
            return
        self.lease.on_ack(src, m.round)
        if m.success:
            self.probing[src] = False
            if m.match > self.match_index[src]:
                self.match_index[src] = m.match
            if self.next_index[src] <= m.match:
                self.next_index[src] = m.match + 1
            self._maybe_commit()
            if self.role == LEADER and self.next_index[src] <= self.log.last_index:
                self._send_append(src)
        else:
            if m.hint == 0:
                return
            self.next_index[src] = max(self.match_index[src] + 1, min(m.hint, self.log.last_index + 1))
            self._send_append(src)

    def _on_snapshot(self, src: int, m: SnapshotRequest) -> None:
        if m.term < self.term:
            self.env.send(src, encode_append_resp(AppendResponse(self.term, False, 0, 0, m.round)))
            return
        self._accept_leader(m.term, src)
        if m.index <= self.commit_index:
            match = self.commit_index
        else:
            self.node.install_snapshot(m.index, m.last_term, m.blob)
            if self.log.term_at(m.index) == m.last_term:
                self.log.compact_to(m.index, m.last_term)
            else:
                self.log.reset(m.index, m.last_term)
            self.wal.reset(self.log.entries)
            self.commit_index = m.index
            match = m.index
        self.env.send(src, encode_append_resp(AppendResponse(self.term, True, match, 0, m.round)))

    def _maybe_commit(self) -> None:
        if self.role != LEADER:
            return
        matches = sorted([self.log.last_index] + [self.match_index[p] for p in self.peers], reverse=True)
        n = matches[self.quorum - 1]
        if n > self.commit_index and self.log.term_at(n) == self.term:
            self.commit_index = n
            self.node.apply_committed()

    # -------------------------------------------------------------------------------------------- compaction
    def compact_log(self, upto: int) -> None:
        """Forget entries <= ``upto`` (already durable in the storage engine's checkpoint)."""
        upto = min(upto, self.commit_index)
        if upto - self.log.snap_index < cfg.LOG_COMPACT_MIN_ENTRIES:
            return
        term = self.log.term_at(upto)
        if term is None:
            return
        self.log.compact_to(upto, term)
        self.wal.compact(upto)

    # ---------------------------------------------------------------------------------------------- dispatch
    def handle(self, src: int, payload: bytes) -> None:
        try:
            m = decode_message(payload)
        except CodecError:
            return
        if isinstance(m, AppendRequest):
            self._on_append(src, m)
        elif isinstance(m, AppendResponse):
            self._on_append_resp(src, m)
        elif isinstance(m, VoteRequest):
            self._on_vote(src, m)
        elif isinstance(m, VoteResponse):
            self._on_vote_resp(src, m)
        elif isinstance(m, SnapshotRequest):
            self._on_snapshot(src, m)
