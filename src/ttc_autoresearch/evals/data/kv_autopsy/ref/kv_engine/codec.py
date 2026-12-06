"""Binary wire codec for inter-node messages and replicated log entries.

Every peer message is ``tag:u8`` followed by a fixed big-endian header and, for some messages, a body.
Log entries travel inside AppendEntries and are also the payload of WAL frames, so the entry encoding is
shared by the network and the disk layers.
"""

from __future__ import annotations

import struct

from kv_engine import config as cfg

_U16 = struct.Struct(">H")
_U32 = struct.Struct(">I")
_U64 = struct.Struct(">Q")
_ENTRY_HDR = struct.Struct(">QQBI")          # term, index, kind, data length
_VOTE = struct.Struct(">QIQQ")               # term, candidate, last log index, last log term
_VOTE_RESP = struct.Struct(">QB")            # term, granted
_APPEND_HDR = struct.Struct(">QIQQQQH")      # term, leader, prev index, prev term, leader commit, round, n
_APPEND_RESP = struct.Struct(">QBQQQ")       # term, success, match index, hint, round
_SNAP_HDR = struct.Struct(">QIQQQI")         # term, leader, last included index, its term, round, blob len


class CodecError(ValueError):
    pass


class Entry:
    __slots__ = ("term", "index", "kind", "data")

    def __init__(self, term: int, index: int, kind: int, data: bytes = b""):
        self.term = term
        self.index = index
        self.kind = kind
        self.data = data

    def __repr__(self) -> str:
        return f"Entry(t={self.term}, i={self.index}, k={self.kind}, {len(self.data)}B)"


# ------------------------------------------------------------------------------------------------ primitives
class Writer:
    __slots__ = ("parts",)

    def __init__(self) -> None:
        self.parts: list[bytes] = []

    def u8(self, v: int) -> "Writer":
        self.parts.append(bytes((v,)))
        return self

    def u16(self, v: int) -> "Writer":
        self.parts.append(_U16.pack(v))
        return self

    def u32(self, v: int) -> "Writer":
        self.parts.append(_U32.pack(v))
        return self

    def u64(self, v: int) -> "Writer":
        self.parts.append(_U64.pack(v))
        return self

    def text(self, s: str) -> "Writer":
        b = s.encode()
        self.parts.append(_U16.pack(len(b)))
        self.parts.append(b)
        return self

    def blob(self, b: bytes) -> "Writer":
        self.parts.append(_U32.pack(len(b)))
        self.parts.append(b)
        return self

    def opt_blob(self, b: bytes | None) -> "Writer":
        if b is None:
            self.parts.append(b"\x00")
        else:
            self.parts.append(b"\x01")
            self.parts.append(_U32.pack(len(b)))
            self.parts.append(b)
        return self

    def raw(self, b: bytes) -> "Writer":
        self.parts.append(b)
        return self

    def getvalue(self) -> bytes:
        return b"".join(self.parts)


class Reader:
    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes, pos: int = 0):
        self.buf = buf
        self.pos = pos

    def _take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.buf):
            raise CodecError("short buffer")
        b = self.buf[self.pos:end]
        self.pos = end
        return b

    def u8(self) -> int:
        if self.pos >= len(self.buf):
            raise CodecError("short buffer")
        v = self.buf[self.pos]
        self.pos += 1
        return v

    def u16(self) -> int:
        return _U16.unpack(self._take(2))[0]

    def u32(self) -> int:
        return _U32.unpack(self._take(4))[0]

    def u64(self) -> int:
        return _U64.unpack(self._take(8))[0]

    def text(self) -> str:
        return self._take(self.u16()).decode()

    def blob(self) -> bytes:
        return self._take(self.u32())

    def opt_blob(self) -> bytes | None:
        if self.u8() == 0:
            return None
        return self._take(self.u32())

    def done(self) -> bool:
        return self.pos >= len(self.buf)


# --------------------------------------------------------------------------------------------------- entries
def encode_entry(e: Entry) -> bytes:
    return _ENTRY_HDR.pack(e.term, e.index, e.kind, len(e.data)) + e.data


def decode_entry_at(buf: bytes, pos: int) -> tuple[Entry, int]:
    if pos + _ENTRY_HDR.size > len(buf):
        raise CodecError("short entry header")
    term, index, kind, n = _ENTRY_HDR.unpack_from(buf, pos)
    pos += _ENTRY_HDR.size
    if pos + n > len(buf):
        raise CodecError("short entry body")
    return Entry(term, index, kind, bytes(buf[pos:pos + n])), pos + n


def decode_entry(buf: bytes) -> Entry:
    e, _ = decode_entry_at(buf, 0)
    return e


# -------------------------------------------------------------------------------------------------- messages
class VoteRequest:
    __slots__ = ("term", "candidate", "last_index", "last_term")

    def __init__(self, term, candidate, last_index, last_term):
        self.term, self.candidate, self.last_index, self.last_term = term, candidate, last_index, last_term


class VoteResponse:
    __slots__ = ("term", "granted")

    def __init__(self, term, granted):
        self.term, self.granted = term, granted


class AppendRequest:
    __slots__ = ("term", "leader", "prev_index", "prev_term", "commit", "round", "entries")

    def __init__(self, term, leader, prev_index, prev_term, commit, round_, entries):
        self.term, self.leader, self.prev_index, self.prev_term = term, leader, prev_index, prev_term
        self.commit, self.round, self.entries = commit, round_, entries


class AppendResponse:
    __slots__ = ("term", "success", "match", "hint", "round")

    def __init__(self, term, success, match, hint, round_):
        self.term, self.success, self.match, self.hint, self.round = term, success, match, hint, round_


class SnapshotRequest:
    __slots__ = ("term", "leader", "index", "last_term", "round", "blob")

    def __init__(self, term, leader, index, last_term, round_, blob):
        self.term, self.leader, self.index, self.last_term = term, leader, index, last_term
        self.round, self.blob = round_, blob


def encode_vote(m: VoteRequest) -> bytes:
    return bytes((cfg.MSG_VOTE,)) + _VOTE.pack(m.term, m.candidate, m.last_index, m.last_term)


def encode_vote_resp(m: VoteResponse) -> bytes:
    return bytes((cfg.MSG_VOTE_RESP,)) + _VOTE_RESP.pack(m.term, 1 if m.granted else 0)


def encode_append(m: AppendRequest) -> bytes:
    head = _APPEND_HDR.pack(m.term, m.leader, m.prev_index, m.prev_term, m.commit, m.round, len(m.entries))
    return bytes((cfg.MSG_APPEND,)) + head + b"".join(encode_entry(e) for e in m.entries)


def encode_append_resp(m: AppendResponse) -> bytes:
    return bytes((cfg.MSG_APPEND_RESP,)) + _APPEND_RESP.pack(m.term, 1 if m.success else 0, m.match, m.hint,
                                                              m.round)


def encode_snapshot(m: SnapshotRequest) -> bytes:
    head = _SNAP_HDR.pack(m.term, m.leader, m.index, m.last_term, m.round, len(m.blob))
    return bytes((cfg.MSG_SNAPSHOT,)) + head + m.blob


def decode_message(buf: bytes):
    """Decode one peer message. Raises CodecError on malformed input."""
    if not buf:
        raise CodecError("empty message")
    tag = buf[0]
    try:
        if tag == cfg.MSG_VOTE:
            term, cand, last_index, last_term = _VOTE.unpack_from(buf, 1)
            return VoteRequest(term, cand, last_index, last_term)
        if tag == cfg.MSG_VOTE_RESP:
            term, granted = _VOTE_RESP.unpack_from(buf, 1)
            return VoteResponse(term, bool(granted))
        if tag == cfg.MSG_APPEND:
            term, leader, prev_index, prev_term, commit, round_, n = _APPEND_HDR.unpack_from(buf, 1)
            pos = 1 + _APPEND_HDR.size
            entries = []
            for _ in range(n):
                e, pos = decode_entry_at(buf, pos)
                entries.append(e)
            return AppendRequest(term, leader, prev_index, prev_term, commit, round_, entries)
        if tag == cfg.MSG_APPEND_RESP:
            term, ok, match, hint, round_ = _APPEND_RESP.unpack_from(buf, 1)
            return AppendResponse(term, bool(ok), match, hint, round_)
        if tag == cfg.MSG_SNAPSHOT:
            term, leader, index, last_term, round_, n = _SNAP_HDR.unpack_from(buf, 1)
            pos = 1 + _SNAP_HDR.size
            if pos + n > len(buf):
                raise CodecError("short snapshot")
            return SnapshotRequest(term, leader, index, last_term, round_, bytes(buf[pos:pos + n]))
    except struct.error as e:
        raise CodecError(str(e)) from None
    raise CodecError(f"unknown tag {tag}")


# --------------------------------------------------------------------------------------- command payloads
def encode_put(cid: int, seq: int, key: str, value: str) -> bytes:
    return Writer().u64(cid).u64(seq).text(key).blob(value.encode()).getvalue()


def encode_del(cid: int, seq: int, key: str) -> bytes:
    return Writer().u64(cid).u64(seq).text(key).getvalue()


def decode_put(data: bytes) -> tuple[int, int, str, str]:
    r = Reader(data)
    return r.u64(), r.u64(), r.text(), r.blob().decode()


def decode_del(data: bytes) -> tuple[int, int, str]:
    r = Reader(data)
    return r.u64(), r.u64(), r.text()


class TxnCommand:
    __slots__ = ("cid", "seq", "ts", "reads", "writes")

    def __init__(self, cid: int, seq: int, ts: int, reads: list[str], writes: list[tuple[str, str | None]]):
        self.cid, self.seq, self.ts, self.reads, self.writes = cid, seq, ts, reads, writes


def encode_txn(t: TxnCommand) -> bytes:
    w = Writer().u64(t.cid).u64(t.seq).u64(t.ts).u16(len(t.reads))
    for k in t.reads:
        w.text(k)
    w.u16(len(t.writes))
    for k, v in t.writes:
        w.text(k).opt_blob(None if v is None else v.encode())
    return w.getvalue()


def decode_txn(data: bytes) -> TxnCommand:
    r = Reader(data)
    cid, seq, ts = r.u64(), r.u64(), r.u64()
    reads = [r.text() for _ in range(r.u16())]
    writes = []
    for _ in range(r.u16()):
        k = r.text()
        v = r.opt_blob()
        writes.append((k, None if v is None else v.decode()))
    return TxnCommand(cid, seq, ts, reads, writes)
