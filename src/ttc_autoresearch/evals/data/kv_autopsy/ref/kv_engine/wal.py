"""Segmented write-ahead log for Raft entries, plus the durable hard state (current term and vote).

Frame layout: ``magic:u16 kind:u8 length:u32 crc:u32 payload``. The CRC covers kind, length and payload.
ENTRY frames carry one encoded log entry; TRUNCATE frames carry an index from which all earlier-written
entries must be discarded (a follower overwriting an uncommitted suffix). Segments are named after the
first index written into them and are rolled once they exceed ``WAL_SEGMENT_BYTES``.
"""

from __future__ import annotations

import struct
import zlib

from kv_engine import config as cfg
from kv_engine.codec import CodecError, Entry, decode_entry, encode_entry

FRAME_ENTRY = 1
FRAME_TRUNCATE = 2
_HDR = struct.Struct(">HBII")
_KL = struct.Struct(">BI")
_IDX = struct.Struct(">Q")
_HS = struct.Struct(">HQqI")

SEGMENT_PREFIX = "wal-"
SEGMENT_SUFFIX = ".log"


def _frame(kind: int, payload: bytes) -> bytes:
    crc = zlib.crc32(_KL.pack(kind, len(payload)) + payload)
    return _HDR.pack(cfg.WAL_FRAME_MAGIC, kind, len(payload), crc) + payload


def _segment_name(number: int) -> str:
    return f"{SEGMENT_PREFIX}{number:010d}{SEGMENT_SUFFIX}"


class Segment:
    __slots__ = ("name", "max_index", "size")

    def __init__(self, name: str, max_index: int = 0, size: int = 0):
        self.name = name
        self.max_index = max_index
        self.size = size


class WriteAheadLog:
    def __init__(self, disk):
        self.disk = disk
        self.segments: list[Segment] = []
        self.next_number = 1
        self.torn_frames = 0

    # ------------------------------------------------------------------------------------------- recovery
    def recover(self) -> list[Entry]:
        """Replay every segment in order and return the surviving entries (contiguous, ascending)."""
        names = sorted(n for n in self.disk.list() if n.startswith(SEGMENT_PREFIX) and n.endswith(SEGMENT_SUFFIX))
        entries: list[Entry] = []
        self.segments = []
        stop = False
        for name in names:
            if stop:
                self.disk.delete(name)
                continue
            self.next_number = max(self.next_number, int(name[len(SEGMENT_PREFIX):-len(SEGMENT_SUFFIX)]) + 1)
            data = self.disk.read(name) or b""
            seg = Segment(name)
            pos = 0
            while pos + _HDR.size <= len(data):
                magic, kind, length, crc = _HDR.unpack_from(data, pos)
                end = pos + _HDR.size + length
                if magic != cfg.WAL_FRAME_MAGIC or end > len(data):
                    break
                payload = data[pos + _HDR.size:end]
                if zlib.crc32(_KL.pack(kind, length) + payload) != crc:
                    break
                if kind == FRAME_ENTRY:
                    try:
                        e = decode_entry(payload)
                    except CodecError:
                        break
                    if entries and e.index != entries[-1].index + 1:
                        if e.index <= entries[-1].index:
                            del entries[e.index - entries[0].index:]
                        else:
                            entries.clear()
                    entries.append(e)
                    seg.max_index = max(seg.max_index, e.index)
                elif kind == FRAME_TRUNCATE:
                    (idx,) = _IDX.unpack(payload)
                    while entries and entries[-1].index >= idx:
                        entries.pop()
                pos = end
            if pos < len(data):
                # A torn or partially written frame: everything after it is unusable.
                self.torn_frames += 1
                self.disk.truncate(name, pos)
                self.disk.sync(name)
                stop = True
            seg.size = pos
            self.segments.append(seg)
        return entries

    # ----------------------------------------------------------------------------------------------- writes
    def _roll(self) -> Segment:
        seg = Segment(_segment_name(self.next_number))
        self.next_number += 1
        self.segments.append(seg)
        return seg

    def _active(self) -> Segment:
        return self.segments[-1] if self.segments else self._roll()

    def append(self, entries: list[Entry], sync: bool = True) -> None:
        if not entries:
            return
        seg = self._active()
        for e in entries:
            frame = _frame(FRAME_ENTRY, encode_entry(e))
            self.disk.append(seg.name, frame)
            seg.size += len(frame)
            seg.max_index = max(seg.max_index, e.index)
        if sync:
            self.disk.sync(seg.name)
        if seg.size >= cfg.WAL_SEGMENT_BYTES:
            self.disk.sync(seg.name)
            self._roll()

    def sync(self) -> None:
        if self.segments:
            self.disk.sync(self.segments[-1].name)

    def truncate_from(self, index: int) -> None:
        """Durably discard every entry with index >= ``index``."""
        seg = self._active()
        frame = _frame(FRAME_TRUNCATE, _IDX.pack(index))
        self.disk.append(seg.name, frame)
        seg.size += len(frame)
        self.disk.sync(seg.name)

    def compact(self, upto: int) -> int:
        """Delete closed segments whose entries are all <= ``upto``. Returns the number of segments removed."""
        removed = 0
        while len(self.segments) > 1 and self.segments[0].max_index <= upto:
            self.disk.delete(self.segments.pop(0).name)
            removed += 1
        return removed

    def reset(self, entries: list[Entry]) -> None:
        """Replace the whole log (snapshot installation): drop every segment and write ``entries`` fresh."""
        for seg in self.segments:
            self.disk.delete(seg.name)
        self.segments = []
        for name in self.disk.list():
            if name.startswith(SEGMENT_PREFIX):
                self.disk.delete(name)
        if entries:
            self.append(entries)

    def bytes_on_disk(self) -> int:
        return sum(s.size for s in self.segments)


class HardState:
    """Current term and vote. Rewritten atomically (write temp, fsync, rename) on every change."""

    NAME = "hardstate"

    def __init__(self, disk):
        self.disk = disk

    def load(self) -> tuple[int, int | None]:
        data = self.disk.read(self.NAME)
        if not data or len(data) != _HS.size:
            return 0, None
        magic, term, vote, crc = _HS.unpack(data)
        if magic != cfg.HARDSTATE_MAGIC or zlib.crc32(data[:-4]) != crc:
            return 0, None
        return term, (None if vote < 0 else vote)

    def save(self, term: int, vote: int | None) -> None:
        body = _HS.pack(cfg.HARDSTATE_MAGIC, term, -1 if vote is None else vote, 0)[:-4]
        data = body + struct.pack(">I", zlib.crc32(body))
        tmp = self.NAME + ".tmp"
        self.disk.write(tmp, data)
        self.disk.sync(tmp)
        self.disk.rename(tmp, self.NAME)
