"""Client request handling on a node.

Client protocol (JSON-like dicts; every request carries ``rid``, echoed in the reply):
  put    {key, val, cid, seq}            -> {ok}
  del    {key, cid, seq}                 -> {ok}
  get    {key} or {keys}                 -> {val} or {vals}       linearizable read
  begin  {}                              -> {ts}                  snapshot timestamp for a transaction
  read   {keys, ts}                      -> {vals}                snapshot read (any replica that applied ts)
  commit {ts, reads, writes, cid, seq}   -> {committed[, ts]}
Errors: {err: not_leader, leader}, {err: retry}, {err: too_old}, {err: bad_request}.

Mutations are proposed to Raft and answered when their entry is applied. Linearizable reads are served by the
leader immediately while it holds a read lease, otherwise once a heartbeat round sent after the read arrived
has been acknowledged by a quorum (read-index).
"""

from __future__ import annotations

from kv_engine import config as cfg
from kv_engine.codec import TxnCommand, encode_del, encode_put, encode_txn
from kv_engine.mvcc import SnapshotTooOld


class ClientProxy:
    def __init__(self, node):
        self.node = node
        self.env = node.env
        self.pending: dict[int, tuple[int, object, object]] = {}
        self.reads: list[tuple[float, int, object, dict]] = []
        self.ts_waits: list[tuple[int, object, dict]] = []
        self.served = 0

    # ---------------------------------------------------------------------------------------------- replies
    def _reply(self, client, req: dict, body: dict) -> None:
        body["rid"] = req.get("rid")
        self.env.reply(client, body)

    def _redirect(self, client, req: dict) -> None:
        self._reply(client, req, {"err": "not_leader", "leader": self.node.raft.leader_id})

    # ---------------------------------------------------------------------------------------------- entry
    def handle(self, client, req: dict) -> None:
        op = req.get("op")
        try:
            if op in ("put", "del", "commit"):
                self._propose(client, req)
            elif op in ("get", "begin"):
                self._linearizable(client, req)
            elif op == "read":
                self._snapshot_read(client, req)
            else:
                self._reply(client, req, {"err": "bad_request"})
        except (KeyError, TypeError, ValueError):
            self._reply(client, req, {"err": "bad_request"})

    def _propose(self, client, req: dict) -> None:
        raft = self.node.raft
        if not raft.is_leader():
            self._redirect(client, req)
            return
        cid, seq, op = int(req["cid"]), int(req["seq"]), req["op"]
        if op == "put":
            kind, data = cfg.ENTRY_PUT, encode_put(cid, seq, str(req["key"]), str(req["val"]))
        elif op == "del":
            kind, data = cfg.ENTRY_DEL, encode_del(cid, seq, str(req["key"]))
        else:
            writes = [(str(k), None if v is None else str(v)) for k, v in req["writes"]]
            txn = TxnCommand(cid, seq, int(req["ts"]), [str(k) for k in req["reads"]], writes)
            kind, data = cfg.ENTRY_TXN, encode_txn(txn)
        index = raft.log.last_index + 1
        self.pending[index] = (raft.term, client, req.get("rid"))
        raft.propose(kind, data)

    def on_applied(self, entry, result: dict | None) -> None:
        p = self.pending.pop(entry.index, None)
        if p is None:
            return
        term, client, rid = p
        if term != entry.term:
            body = {"err": "retry"}
        else:
            body = dict(result) if result else {"ok": True}
        body["rid"] = rid
        self.env.reply(client, body)

    # ---------------------------------------------------------------------------------------------- reads
    def _can_serve_locally(self) -> bool:
        raft = self.node.raft
        return (raft.is_leader() and self.node.sm.applied_index >= raft.noop_index
                and self.node.lease.valid())

    def _linearizable(self, client, req: dict) -> None:
        raft = self.node.raft
        if not raft.is_leader():
            self._redirect(client, req)
            return
        if self._can_serve_locally():
            self._serve_latest(client, req)
            return
        self.reads.append((self.node.lease.now(), raft.commit_index, client, req))

    def _serve_latest(self, client, req: dict) -> None:
        sm = self.node.sm
        self.served += 1
        if req["op"] == "begin":
            self._reply(client, req, {"ts": sm.applied_index})
        elif "keys" in req:
            self._reply(client, req, {"vals": [sm.read(str(k), sm.applied_index) for k in req["keys"]]})
        else:
            self._reply(client, req, {"val": sm.read(str(req["key"]), sm.applied_index)})

    def _snapshot_read(self, client, req: dict) -> None:
        sm = self.node.sm
        ts = int(req["ts"])
        if sm.applied_index >= ts:
            self._serve_at(client, req, ts)
        elif self.node.raft.is_leader():
            self.ts_waits.append((ts, client, req))
        else:
            self._redirect(client, req)

    def _serve_at(self, client, req: dict, ts: int) -> None:
        sm = self.node.sm
        try:
            vals = [sm.read(str(k), ts) for k in req["keys"]]
        except SnapshotTooOld:
            self._reply(client, req, {"err": "too_old"})
            return
        self.served += 1
        self._reply(client, req, {"vals": vals})

    def pump(self) -> None:
        """Serve queued reads whose preconditions now hold."""
        if not self.reads and not self.ts_waits:
            return
        raft = self.node.raft
        if not raft.is_leader():
            self.on_step_down()
            return
        if self.reads:
            contact = self.node.lease.quorum_contact()
            applied = self.node.sm.applied_index
            keep = []
            for item in self.reads:
                arrived, read_index, client, req = item
                if contact >= arrived and applied >= max(read_index, raft.noop_index):
                    self._serve_latest(client, req)
                else:
                    keep.append(item)
            self.reads = keep
        if self.ts_waits:
            applied = self.node.sm.applied_index
            keep_ts = []
            for item in self.ts_waits:
                ts, client, req = item
                if applied >= ts:
                    self._serve_at(client, req, ts)
                else:
                    keep_ts.append(item)
            self.ts_waits = keep_ts

    def on_step_down(self) -> None:
        reads, waits = self.reads, self.ts_waits
        self.reads, self.ts_waits = [], []
        for _, _, client, req in reads:
            self._redirect(client, req)
        for _, client, req in waits:
            self._redirect(client, req)
