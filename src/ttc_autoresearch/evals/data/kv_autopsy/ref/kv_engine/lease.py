"""Leader read leases and quorum-contact tracking.

Every AppendEntries/InstallSnapshot a leader sends carries a round number; the leader remembers when it sent
each round and followers echo it back. The newest round time acknowledged by a quorum (counting the leader
itself) is the last moment the leader *knew* it still led. Followers refuse to vote for anyone else for
``ELECTION_MIN_MS`` after hearing from a leader, so a leader may serve reads locally until that moment plus
the lease duration (which is shorter, to cover clock-rate drift). Without a lease, reads wait for a round
sent after the read arrived to be acknowledged by a quorum (read-index).
"""

from __future__ import annotations

_NEVER = float("-inf")


class LeaseTracker:
    def __init__(self, env, peers: list[int], lease_duration: float):
        self.clock = env.mono
        self.peers = peers
        self.lease_duration = lease_duration
        self.round = 0
        self.sent_at: dict[int, float] = {}
        self.acked: dict[int, float] = {p: _NEVER for p in peers}

    def reset(self) -> None:
        """Called when this node becomes leader: nothing acknowledged yet in the new term."""
        self.sent_at.clear()
        self.acked = {p: _NEVER for p in self.peers}

    def next_round(self) -> int:
        self.round += 1
        self.sent_at[self.round] = self.clock()
        return self.round

    def on_ack(self, peer: int, round_: int) -> None:
        t = self.sent_at.get(round_)
        if t is not None and t > self.acked.get(peer, _NEVER):
            self.acked[peer] = t

    def quorum_contact(self) -> float:
        """Latest send time of a round that a quorum (including us) has acknowledged."""
        times = sorted(self.acked.values(), reverse=True)
        need = (len(self.peers) + 1) // 2 + 1
        if need <= 1:
            return self.clock()
        return times[need - 2]

    def valid(self) -> bool:
        return self.clock() < self.quorum_contact() + self.lease_duration

    def now(self) -> float:
        return self.clock()

    def expire_rounds(self, keep_ms: float) -> None:
        cutoff = self.clock() - keep_ms
        stale = [r for r, t in self.sent_at.items() if t < cutoff]
        for r in stale:
            del self.sent_at[r]
