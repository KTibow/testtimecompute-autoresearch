"""Two-level LSM store of MVCC versions.

Writes land in the active memtable. When it grows past ``MEMTABLE_FLUSH_BYTES`` it is frozen together
with a checkpoint of the state machine (applied index/term, MVCC horizon, client sessions) and written out
as an L0 table on the next background tick. Once ``L0_COMPACTION_TRIGGER`` L0 tables exist they are merged:
into a single L0 table (minor) or, when L0 is large relative to L1, together with L1 into a new L1 (major).
Merges garbage-collect versions that no snapshot at or above the MVCC horizon can observe.

The MANIFEST names the live tables and the checkpoint they correspond to; it is replaced atomically.
"""

from __future__ import annotations

import json

from kv_engine import config as cfg
from kv_engine.sstable import SSTable, decode_table, encode_table

MANIFEST = "MANIFEST"
SST_PREFIX = "sst-"
_NEVER = (1 << 63)


def _table_index(mem: dict) -> dict:
    """Memtable (versions oldest first) -> table index (versions newest first)."""
    return {k: vs[::-1] for k, vs in mem.items()}


class LSMStore:
    def __init__(self, disk, checkpoint=None):
        self.disk = disk
        self.checkpoint = checkpoint
        self.mem: dict[str, list] = {}
        self.mem_bytes = 0
        self.frozen: dict | None = None
        self.frozen_meta: dict | None = None
        self.l0: list[SSTable] = []          # oldest first
        self.l1: list[SSTable] = []
        self.next_file = 1
        self.meta: dict = {"index": 0, "term": 0, "horizon": 0, "sessions": ""}
        self.flushes = 0
        self.compactions = 0

    # -------------------------------------------------------------------------------------------- recovery
    def load(self) -> dict:
        raw = self.disk.read(MANIFEST)
        manifest = None
        if raw:
            try:
                manifest = json.loads(raw.decode())
            except ValueError:
                manifest = None
        live = set()
        if manifest:
            self.next_file = int(manifest.get("next", 1))
            self.meta = dict(manifest.get("meta", self.meta))
            for level, names in ((self.l0, manifest.get("l0", [])), (self.l1, manifest.get("l1", []))):
                for name in names:
                    t = decode_table(name, self.disk.read(name) or b"")
                    if t is not None:
                        level.append(t)
                        live.add(name)
        for name in self.disk.list():
            if name.startswith(SST_PREFIX) and name not in live:
                self.disk.delete(name)
        return self.meta

    def _new_name(self) -> str:
        name = f"{SST_PREFIX}{self.next_file:08d}"
        self.next_file += 1
        return name

    def _write_manifest(self) -> None:
        doc = {"next": self.next_file, "meta": self.meta,
               "l0": [t.name for t in self.l0], "l1": [t.name for t in self.l1]}
        tmp = MANIFEST + ".tmp"
        self.disk.write(tmp, json.dumps(doc, sort_keys=True).encode())
        self.disk.sync(tmp)
        self.disk.rename(tmp, MANIFEST)

    def _write_table(self, index: dict) -> SSTable:
        name = self._new_name()
        data = encode_table(index)
        self.disk.write(name, data)
        self.disk.sync(name)
        return SSTable(name, index, len(data))

    # ------------------------------------------------------------------------------------------ point ops
    def put(self, key: str, ts: int, value: str | None) -> None:
        vs = self.mem.get(key)
        if vs is None:
            vs = self.mem[key] = []
        vs.append((ts, value))
        self.mem_bytes += len(key) + 16 + (len(value) if value is not None else 0)

    @staticmethod
    def _mem_get(mem: dict, key: str, ts: int):
        vs = mem.get(key)
        if vs:
            for i in range(len(vs) - 1, -1, -1):
                if vs[i][0] <= ts:
                    return vs[i]
        return None

    def get(self, key: str, ts: int):
        """Newest version of ``key`` visible at ``ts`` as ``(version_ts, value)``, or None."""
        v = self._mem_get(self.mem, key, ts)
        if v is not None:
            return v
        if self.frozen is not None:
            v = self._mem_get(self.frozen, key, ts)
            if v is not None:
                return v
        for t in reversed(self.l0):
            v = t.get(key, ts)
            if v is not None:
                return v
        for t in self.l1:
            v = t.get(key, ts)
            if v is not None:
                return v
        return None

    def latest_ts(self, key: str) -> int:
        v = self.get(key, _NEVER)
        return v[0] if v is not None else 0

    # ------------------------------------------------------------------------------------ flush/compaction
    def freeze(self) -> None:
        """Seal the active memtable together with the state-machine checkpoint it is consistent with."""
        self.frozen = self.mem
        self.frozen_meta = self.checkpoint()
        self.mem = {}
        self.mem_bytes = 0

    def flush(self) -> None:
        if self.frozen is None:
            return
        table = self._write_table(_table_index(self.frozen))
        self.l0.append(table)
        self.meta = self.frozen_meta
        self.frozen = None
        self.frozen_meta = None
        self.flushes += 1
        self._write_manifest()

    def needs_compaction(self) -> bool:
        return len(self.l0) >= cfg.L0_COMPACTION_TRIGGER

    def compact(self, horizon: int) -> None:
        l0_bytes = sum(t.size for t in self.l0)
        l1_bytes = sum(t.size for t in self.l1)
        major = not self.l1 or l0_bytes >= cfg.L1_MERGE_RATIO * l1_bytes
        inputs = (list(self.l1) if major else []) + list(self.l0)
        merged = self._merge(inputs, horizon, bottommost=major)
        table = self._write_table(merged)
        if major:
            self.l1 = [table]
            self.l0 = []
        else:
            self.l0 = [table]
        self.compactions += 1
        self._write_manifest()
        for t in inputs:
            self.disk.delete(t.name)

    @staticmethod
    def _merge(tables: list[SSTable], horizon: int, bottommost: bool) -> dict:
        """Merge tables (oldest first). Keeps every version above ``horizon`` plus the newest version at or
        below it, which snapshots at the horizon still read. A tombstone in that position is only dropped
        when nothing older can exist underneath the merged tables."""
        acc: dict[str, dict] = {}
        for t in tables:
            for key, vs in t.index.items():
                d = acc.get(key)
                if d is None:
                    d = acc[key] = {}
                for ts, val in vs:
                    d[ts] = val
        out = {}
        for key, d in acc.items():
            kept = []
            for ts in sorted(d, reverse=True):
                val = d[ts]
                if ts > horizon:
                    kept.append((ts, val))
                    continue
                if not (val is None and bottommost):
                    kept.append((ts, val))
                break
            if kept:
                out[key] = kept
        return out

    # ------------------------------------------------------------------------------------------- snapshots
    def export(self) -> dict:
        """Every stored version, as a table index (used to build a replication snapshot)."""
        tables = list(self.l1) + list(self.l0)
        if self.frozen is not None:
            tables.append(SSTable("frozen", _table_index(self.frozen), 0))
        tables.append(SSTable("mem", _table_index(self.mem), 0))
        return self._merge(tables, -1, bottommost=False)

    def install(self, index: dict, meta: dict) -> None:
        """Replace the whole store with a snapshot received from the leader."""
        table = self._write_table(index)
        old = list(self.l0) + list(self.l1)
        self.l0 = []
        self.l1 = [table]
        self.mem = {}
        self.mem_bytes = 0
        self.frozen = None
        self.frozen_meta = None
        self.meta = meta
        self._write_manifest()
        for t in old:
            self.disk.delete(t.name)
