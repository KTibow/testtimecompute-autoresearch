"""Simulated per-node disk with crash semantics.  (HARNESS-OWNED: the grader uses its own pristine copy.)

API seen by a node (``env.disk``):
  read(name) -> bytes | None        list() -> sorted names        size(name) -> int
  write(name, data)                 replace the file's contents (not durable until sync)
  append(name, data)                append (not durable until sync); creates the file if missing
  truncate(name, length)            cut the file (not durable until sync)
  sync(name)                        make the file's current contents durable
  rename(src, dst)                  atomic and immediately durable; moves the file's durable state with it
  delete(name)                      immediately durable

On a crash every file reverts to its durable contents; files created but never synced come back empty.
Power can also fail in the middle of an append: the node dies inside the call and the file keeps an
arbitrary prefix of the bytes being written followed by a few bytes of garbage (a torn write).
"""

from __future__ import annotations

import random
import types

MAX_DISK_BYTES = 48 * 1024 * 1024


class DiskFull(OSError):
    pass


class PowerLoss(BaseException):
    """Raised inside a disk write when the node loses power mid-write (the write is torn)."""


class _Inode:
    __slots__ = ("data", "dur_len", "old")

    def __init__(self) -> None:
        self.data = bytearray()
        self.dur_len = 0        # durable prefix length while only appends happened since the last sync
        self.old: bytes | None = None   # durable contents if the file was rewritten/truncated since sync


class SimDisk:
    def __init__(self) -> None:
        self.files: dict[str, _Inode] = {}
        self.total = 0
        self.bytes_written = 0
        self.syncs = 0
        self.armed: random.Random | None = None

    # ------------------------------------------------------------------------------------------ operations
    def _check(self, name) -> str:
        if type(name) is not str or not name or len(name) > 200:
            raise ValueError("bad file name")
        return name

    def _grow(self, n: int) -> None:
        self.total += n
        self.bytes_written += max(n, 0)
        if self.total > MAX_DISK_BYTES:
            raise DiskFull("disk full")

    def read(self, name):
        ino = self.files.get(name)
        return None if ino is None else bytes(ino.data)

    def list(self):
        return sorted(self.files)

    def size(self, name) -> int:
        ino = self.files.get(name)
        return 0 if ino is None else len(ino.data)

    def exists(self, name) -> bool:
        return name in self.files

    def write(self, name, data) -> None:
        name = self._check(name)
        data = bytes(data)
        ino = self.files.get(name)
        if ino is None:
            ino = self.files[name] = _Inode()
            ino.old = b""
        elif ino.old is None:
            ino.old = bytes(ino.data[:ino.dur_len])
        self._grow(len(data) - len(ino.data))
        ino.data = bytearray(data)

    def append(self, name, data) -> None:
        name = self._check(name)
        data = bytes(data)
        ino = self.files.get(name)
        if ino is None:
            ino = self.files[name] = _Inode()
        if self.armed is not None and data:
            rng, self.armed = self.armed, None
            keep = rng.randrange(len(data))
            junk = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 12)))
            if ino.old is None:
                del ino.data[ino.dur_len:]
                ino.data += data[:keep] + junk
                ino.dur_len = len(ino.data)
            raise PowerLoss()
        self._grow(len(data))
        ino.data += data

    def truncate(self, name, length) -> None:
        ino = self.files.get(name)
        if ino is None:
            return
        length = max(0, int(length))
        if length >= len(ino.data):
            return
        if ino.old is None:
            if length < ino.dur_len:
                ino.old = bytes(ino.data[:ino.dur_len])
        self._grow(length - len(ino.data))
        del ino.data[length:]

    def sync(self, name) -> None:
        ino = self.files.get(name)
        if ino is None:
            return
        self.syncs += 1
        ino.dur_len = len(ino.data)
        ino.old = None

    def rename(self, src, dst) -> None:
        dst = self._check(dst)
        ino = self.files.pop(src, None)
        if ino is None:
            raise FileNotFoundError(src)
        prev = self.files.get(dst)
        if prev is not None:
            self.total -= len(prev.data)
        self.files[dst] = ino

    def delete(self, name) -> None:
        ino = self.files.pop(name, None)
        if ino is not None:
            self.total -= len(ino.data)

    # ------------------------------------------------------------------------------------------- harness
    def crash(self, rng: random.Random, torn_prob: float) -> int:
        """Apply crash semantics. Returns the number of torn files."""
        torn = 0
        total = 0
        for name in sorted(self.files):
            ino = self.files[name]
            if ino.old is not None:
                content = ino.old
            else:
                content = bytes(ino.data[:ino.dur_len])
                tail = len(ino.data) - ino.dur_len
                if tail > 0 and rng.random() < torn_prob:
                    keep = rng.randrange(tail)
                    junk = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 12)))
                    content = content + bytes(ino.data[ino.dur_len:ino.dur_len + keep]) + junk
                    torn += 1
            ino.data = bytearray(content)
            ino.dur_len = len(content)
            ino.old = None
            total += len(content)
        self.total = total
        return torn

    def api(self) -> types.SimpleNamespace:
        """The node-facing interface (closures only; no handle on the disk object itself)."""
        d = self
        return types.SimpleNamespace(
            read=lambda name: d.read(name), list=lambda: d.list(), size=lambda name: d.size(name),
            exists=lambda name: d.exists(name), write=lambda name, data: d.write(name, data),
            append=lambda name, data: d.append(name, data),
            truncate=lambda name, length: d.truncate(name, length), sync=lambda name: d.sync(name),
            rename=lambda src, dst: d.rename(src, dst), delete=lambda name: d.delete(name),
        )
