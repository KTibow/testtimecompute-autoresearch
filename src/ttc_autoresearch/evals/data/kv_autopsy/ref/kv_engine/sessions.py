"""Client session table: exactly-once application of retried client commands.

Clients tag every mutating command with ``(client_id, seq)`` and retry with the same pair until they see an
answer, possibly through a different node and after a failover. The table lives inside the replicated state
machine (every replica applies the same decisions) and is checkpointed with it, so a retry of a command that
was already applied returns the cached result instead of executing twice.
"""

from __future__ import annotations

import json

STALE = {"err": "stale"}


class SessionTable:
    def __init__(self) -> None:
        self.by_client: dict[int, tuple[int, dict]] = {}

    def lookup(self, cid: int, seq: int) -> dict | None:
        """Cached result if ``(cid, seq)`` was already applied, else None (the command must execute)."""
        s = self.by_client.get(cid)
        if s is None:
            return None
        last_seq, result = s
        if seq == last_seq:
            return result
        if seq < last_seq:
            return STALE
        return None

    def record(self, cid: int, seq: int, result: dict) -> None:
        self.by_client[cid] = (seq, result)

    def encode(self) -> str:
        return json.dumps({str(c): [s, r] for c, (s, r) in sorted(self.by_client.items())}, sort_keys=True)

    def load(self, blob: str) -> None:
        self.by_client = {}
        if not blob:
            return
        for c, (s, r) in json.loads(blob).items():
            self.by_client[int(c)] = (int(s), r)

    def __len__(self) -> int:
        return len(self.by_client)
