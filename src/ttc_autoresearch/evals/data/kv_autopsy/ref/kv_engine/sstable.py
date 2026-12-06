"""Immutable sorted tables of MVCC versions.

On disk: ``magic:u32 count:u32`` then ``count`` records ``key:text ts:u64 value:opt_blob`` sorted by
(key ascending, ts descending), then a CRC32 of everything before it. A ``None`` value is a tombstone.
In memory a table is a dict from key to its versions, newest first.
"""

from __future__ import annotations

import zlib

from kv_engine import config as cfg
from kv_engine.codec import Reader, Writer

Versions = list  # list[tuple[int, str | None]], newest first


class SSTable:
    __slots__ = ("name", "index", "size", "min_ts", "max_ts")

    def __init__(self, name: str, index: dict, size: int):
        self.name = name
        self.index = index
        self.size = size
        tss = [v[0] for vs in index.values() for v in vs]
        self.min_ts = min(tss) if tss else 0
        self.max_ts = max(tss) if tss else 0

    def get(self, key: str, ts: int):
        """Newest version of ``key`` with timestamp <= ``ts`` as ``(ts, value)``, or None."""
        versions = self.index.get(key)
        if versions:
            for v in versions:
                if v[0] <= ts:
                    return v
        return None

    def latest_ts(self, key: str) -> int:
        versions = self.index.get(key)
        return versions[0][0] if versions else 0

    def __len__(self) -> int:
        return len(self.index)


def encode_table(index: dict) -> bytes:
    w = Writer().u32(cfg.SST_MAGIC).u32(sum(len(v) for v in index.values()))
    for key in sorted(index):
        for ts, val in index[key]:
            w.text(key).u64(ts).opt_blob(None if val is None else val.encode())
    body = w.getvalue()
    return body + zlib.crc32(body).to_bytes(4, "big")


def decode_table(name: str, data: bytes) -> SSTable | None:
    if len(data) < 12 or zlib.crc32(data[:-4]) != int.from_bytes(data[-4:], "big"):
        return None
    r = Reader(data[:-4])
    if r.u32() != cfg.SST_MAGIC:
        return None
    index: dict = {}
    for _ in range(r.u32()):
        key = r.text()
        ts = r.u64()
        raw = r.opt_blob()
        index.setdefault(key, []).append((ts, None if raw is None else raw.decode()))
    for vs in index.values():
        vs.sort(key=lambda v: -v[0])
    return SSTable(name, index, len(data))
