"""Replicated MVCC state machine.

Every committed log entry is applied in index order on every replica. The entry's log index is the commit
timestamp of the versions it writes, so all replicas agree on version order. Transactions are optimistic:
the client reads at a snapshot timestamp, then submits its read and write sets; at apply time the commit is
validated (serializable: nothing it read or writes may have changed after its snapshot) and either
installs its writes at the entry's index or aborts. Duplicate submissions are filtered by the session table.
"""

from __future__ import annotations

import json

from kv_engine import config as cfg
from kv_engine.codec import Entry, decode_del, decode_put, decode_txn
from kv_engine.lsm import LSMStore
from kv_engine.sessions import SessionTable


class SnapshotTooOld(Exception):
    pass


class StateMachine:
    def __init__(self, lsm: LSMStore, sessions: SessionTable):
        self.lsm = lsm
        self.sessions = sessions
        self.applied_index = 0
        self.applied_term = 0
        self.horizon = 0
        self.commits = 0
        self.aborts = 0

    # ------------------------------------------------------------------------------------- checkpointing
    def checkpoint(self) -> dict:
        return {"index": self.applied_index, "term": self.applied_term, "horizon": self.horizon,
                "sessions": self.sessions.encode()}

    def restore(self, meta: dict) -> None:
        self.applied_index = int(meta.get("index", 0))
        self.applied_term = int(meta.get("term", 0))
        self.horizon = int(meta.get("horizon", 0))
        self.sessions.load(meta.get("sessions", ""))

    # ---------------------------------------------------------------------------------------------- apply
    def apply(self, e: Entry) -> dict | None:
        """Apply one committed entry; returns the client-visible result (None for internal entries)."""
        result = None
        if e.kind == cfg.ENTRY_PUT:
            cid, seq, key, value = decode_put(e.data)
            result = self.sessions.lookup(cid, seq)
            if result is None:
                self.lsm.put(key, e.index, value)
                result = {"ok": True}
                self.sessions.record(cid, seq, result)
        elif e.kind == cfg.ENTRY_DEL:
            cid, seq, key = decode_del(e.data)
            result = self.sessions.lookup(cid, seq)
            if result is None:
                self.lsm.put(key, e.index, None)
                result = {"ok": True}
                self.sessions.record(cid, seq, result)
        elif e.kind == cfg.ENTRY_TXN:
            txn = decode_txn(e.data)
            result = self.sessions.lookup(txn.cid, txn.seq)
            if result is None:
                result = self._commit(txn, e.index)
                self.sessions.record(txn.cid, txn.seq, result)
        self.applied_index = e.index
        self.applied_term = e.term
        self.horizon = max(self.horizon, e.index - cfg.MVCC_RETAIN_ENTRIES)
        return result

    def _commit(self, txn, commit_ts: int) -> dict:
        touched = set(txn.reads)
        touched.update(k for k, _ in txn.writes)
        for key in touched:
            if self.lsm.latest_ts(key) > txn.ts:
                self.aborts += 1
                return {"committed": False}
        for key, value in txn.writes:
            self.lsm.put(key, commit_ts, value)
        self.commits += 1
        return {"committed": True, "ts": commit_ts}

    # ---------------------------------------------------------------------------------------------- reads
    def read(self, key: str, ts: int) -> str | None:
        if ts < self.horizon:
            raise SnapshotTooOld(ts)
        v = self.lsm.get(key, ts)
        return None if v is None else v[1]

    # ------------------------------------------------------------------------------------------ snapshots
    def snapshot_blob(self) -> bytes:
        index = self.lsm.export()
        doc = {"meta": self.checkpoint(),
               "data": [[k, [[ts, val] for ts, val in vs]] for k, vs in sorted(index.items())]}
        return json.dumps(doc, separators=(",", ":")).encode()

    def install(self, blob: bytes, index: int, term: int) -> None:
        doc = json.loads(blob.decode())
        table = {k: [(int(ts), val) for ts, val in vs] for k, vs in doc["data"]}
        meta = dict(doc["meta"])
        meta["index"], meta["term"] = index, term
        self.lsm.install(table, meta)
        self.restore(meta)
