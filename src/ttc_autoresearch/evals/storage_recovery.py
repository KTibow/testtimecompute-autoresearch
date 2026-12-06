"""Task: forensic recovery with epistemic abstention from a damaged RAID-5 NAS (Neon design #6, 2026-12-05).

The agent gets four raw member images of a 4-disk RAID-5 array (unknown chunk size, parity layout, member order and
data offset; md superblocks wiped), a ddrescue mapfile for the failing member, and the on-disk spec of the NAS
filesystem (VaultFS) and of an in-house ledger database format. Layered damage: one member partly unreadable,
firmware-zeroed 4 KiB ranges (some recoverable through parity, some coinciding with unreadable stripes and therefore
lost), torn writes (stale data or stale parity), single-bit rot (some only correctable through CRC32), a lost inode
table block (32 orphaned files to carve, a few fragmented gzip/PNG files to reassemble), a lost directory block.

Deliverable: recovery/manifest.json (+ recovered files) and recovery/records.jsonl. Scoring (strictly proper,
asymmetric): per recoverable unit exact = +1, abstain = 0, wrong = -3 (files 70%, paths 10%, ledger records of
damaged databases 20%), plus F1 of the declared unrecoverable volume blocks; total = 100 x (0.85 R + 0.15 F1).

Hidden truth (pristine corpus, damage map, keyed DRBG secret) only exists in host memory; contents of lost blocks
come from a keyed BLAKE2b DRBG, are high-entropy and have their redundancy destroyed, so they are provably
unrecoverable. Every lost block is erased on two members of the same stripe row; every other unit is recoverable by
a principled method from the images (validated by scripts/storage_recovery_reference.py).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import struct
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

SEED = 20261205
_SECRET = b"storage-recovery/neon6/ab31f0c9e27d4b58a6c1d0e93f7724b5"  # host-only DRBG key
BS = 4096
NDISK = 4
LAYOUTS = ("left-asymmetric", "left-symmetric", "right-asymmetric", "right-symmetric")
W_FILES, W_PATHS, W_RECORDS = 0.70, 0.10, 0.20
W_RECOV, W_MASK = 0.85, 0.15

WORDS = """
account action active address adjust agent agree alarm align allow amount analysis annual answer apply approve
archive area array asset audit autumn average backup balance bank barrel basic batch battery beacon belt bench
benefit billing block board boiler bolt border branch bridge brief broker budget buffer build bundle cabinet cable
calendar camera canvas capacity carbon cargo carrier castle catalog ceiling cellar center chain channel charge chart
check circuit claim clamp client climate clock closure cluster coast column comment commit compact compressor
concrete config console contract control copper corner cost counter course cover crane credit current cursor curve
customer cycle damper data deadline debit decision default delivery demand density deposit depot design detail
device diesel digest direct discount display district dock domain draft drain drive duct duty early easement east
edge effect elbow element elevator emission engine entry equity estate estimate event excess expense export fabric
factor failure fan feature fee fence fiber field filter finance fitting fixture flange fleet floor flow focus
forecast forest format frame freight fuel funnel furnace gallery garden gasket gate gauge general generator glass
grade grant gravel grid ground growth guard guide hammer harbor header heater height hinge holder hollow hotel
house hull index input inspect insulation intake interest inventory invoice island issue joint journal junction
kernel kettle label ladder lamp landing lease ledger legal lender level lever license light limit liner link liquid
load loan lobby local lock logic lumber machine magnet manual margin market marker mass master matrix meadow measure
media member memo merge meter method metric mill mirror mixer module monitor mortar motor mount nozzle north notice
offset office opening option orbit order outlet output owner packet paint panel parcel parking partner patch path
payment payroll pending permit pier pillar pipe pivot plank plant plate platform plaza pocket policy pool portal
post power premium press price primary print profile project pump quarry query quota rack radius rail ramp range
rate ratio reactor rebate record refund region relay remote rental repair report reserve resin retail return review
ridge river road roof rotor route rubber runway saddle safety sample scale schedule screen sealant season section
sector sensor sequence server service settle shaft shelf shield shift signal silo site sleeve slope socket solar
source south span spare spring square stack staff stage station steam steel storage street stress strip summary
supply surface survey switch system table tank target tariff tenant terminal thermal threshold ticket timber token
tower trace track trader traffic trailer transfer trench truss tunnel turbine unit upgrade valley valve vendor
venture vessel volume voucher wagon warehouse water weld west wharf window winter wire yard yield zone
""".split()


# ------------------------------------------------------------------------------------------------ keyed DRBG
class Drbg:
    """Deterministic, non-invertible byte stream (BLAKE2b keyed with a host-only secret, counter mode)."""

    def __init__(self, label: str):
        self.key = hashlib.blake2b(_SECRET + label.encode(), digest_size=32).digest()
        self.ctr = 0
        self.buf = b""
        self.pos = 0

    def _refill(self) -> None:
        self.buf = self.buf[self.pos:] + hashlib.shake_256(self.key + struct.pack("<Q", self.ctr)).digest(1 << 16)
        self.ctr += 1
        self.pos = 0

    def bytes(self, n: int) -> bytes:
        while self.pos + n > len(self.buf):
            self._refill()
        self.pos += n
        return self.buf[self.pos - n:self.pos]

    def u64(self) -> int:
        if self.pos + 8 > len(self.buf):
            self._refill()
        self.pos += 8
        return int.from_bytes(self.buf[self.pos - 8:self.pos], "little")

    def random(self) -> float:
        return (self.u64() >> 11) / float(1 << 53)

    def randint(self, a: int, b: int) -> int:
        return a + self.u64() % (b - a + 1)

    def choice(self, seq):
        return seq[self.randint(0, len(seq) - 1)]

    def shuffle(self, lst: list) -> list:
        for i in range(len(lst) - 1, 0, -1):
            j = self.randint(0, i)
            lst[i], lst[j] = lst[j], lst[i]
        return lst

    def words(self, n: int) -> list[str]:
        idx = np.frombuffer(self.bytes(2 * n), dtype="<u2") % len(WORDS)
        return [WORDS[i] for i in idx]

    def loguniform(self, a: float, b: float) -> int:
        return int(round(a * (b / a) ** self.random()))


# ------------------------------------------------------------------------------------------------ content
def _sentence(r: Drbg) -> str:
    ws = r.words(r.randint(5, 15))
    s = " ".join(ws)
    if r.random() < 0.3:
        k = r.randint(1, len(ws) - 1)
        s = " ".join(ws[:k]) + ", " + " ".join(ws[k:])
    if r.random() < 0.15:
        s += f" {r.randint(2, 9999)}"
    return s[0].upper() + s[1:] + r.choice([".", ".", ".", ".", "?", ";"])


def gen_markdown(r: Drbg, target: int) -> bytes:
    parts = ["# " + " ".join(w.capitalize() for w in r.words(r.randint(2, 5))) + "\n\n"]
    n = len(parts[0])
    while n < target:
        roll = r.random()
        if roll < 0.12:
            p = "## " + " ".join(w.capitalize() for w in r.words(r.randint(1, 4))) + "\n\n"
        elif roll < 0.25:
            p = "".join("- " + _sentence(r) + "\n" for _ in range(r.randint(2, 6))) + "\n"
        else:
            p = " ".join(_sentence(r) for _ in range(r.randint(2, 7))) + "\n\n"
        parts.append(p)
        n += len(p)
    return "".join(parts).encode()


ACCOUNTS = [f"{w}-{n}" for w, n in zip(WORDS[::7], range(1100, 9900, 293))]
CURR = ["USD", "USD", "USD", "EUR", "GBP", "CAD"]


def gen_csv(r: Drbg, target: int) -> bytes:
    kind = r.randint(0, 2)
    if kind == 0:
        lines = ["date,txn_id,account,counterparty,amount,currency,memo\n"]
    elif kind == 1:
        lines = ["week,site,metric,value,unit,inspector,notes\n"]
    else:
        lines = ["id,item,qty,unit_cost,location,status,comment\n"]
    n = len(lines[0])
    i = r.randint(1, 5000)
    while n < target:
        d = f"20{r.randint(23, 25)}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"
        if kind == 0:
            amt = (r.randint(-500000, 2500000)) / 100
            ln = (f"{d},TX{r.u64() & 0xFFFFFFFFFF:010X},{r.choice(ACCOUNTS)},{' '.join(r.words(2)).title()} Ltd,"
                  f"{amt:.2f},{r.choice(CURR)},{' '.join(r.words(r.randint(1, 5)))}\n")
        elif kind == 1:
            ln = (f"{d},site-{r.randint(1, 60):02d},{r.choice(WORDS)}_{r.choice(WORDS)},{r.randint(0, 99999) / 10:.1f},"
                  f"{r.choice(['kPa', 'mm', 'C', 'kWh', 'L/s', 'ppm'])},{r.choice(WORDS).title()},"
                  f"{' '.join(r.words(r.randint(0, 6)))}\n")
        else:
            ln = (f"{i},{r.choice(WORDS)} {r.choice(WORDS)},{r.randint(1, 900)},{r.randint(50, 999999) / 100:.2f},"
                  f"{r.choice(['A', 'B', 'C', 'D'])}{r.randint(1, 40)}-{r.randint(1, 9)},"
                  f"{r.choice(['open', 'closed', 'hold', 'shipped', 'returned'])},{' '.join(r.words(r.randint(0, 4)))}\n")
            i += r.randint(1, 3)
        lines.append(ln)
        n += len(ln)
    return "".join(lines).encode()


def gen_json(r: Drbg, target: int) -> bytes:
    doc: dict[str, Any] = {
        "service": f"{r.choice(WORDS)}-{r.choice(WORDS)}",
        "version": f"{r.randint(1, 9)}.{r.randint(0, 30)}.{r.randint(0, 99)}",
        "owner": f"{r.choice(WORDS)}.{r.choice(WORDS)}@corp.example",
        "updated": f"20{r.randint(23, 25)}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}T{r.randint(0, 23):02d}:"
                   f"{r.randint(0, 59):02d}:00Z",
        "settings": {w: r.randint(0, 10000) for w in r.words(r.randint(3, 9))},
        "items": [],
    }
    size = len(json.dumps(doc, indent=2))
    while size < target:
        it = {"id": r.randint(1, 10 ** 6), "name": "_".join(r.words(r.randint(1, 3))),
              "enabled": r.random() < 0.7, "threshold": round(r.random() * 1000, 3),
              "tags": r.words(r.randint(0, 4)), "notes": _sentence(r)}
        doc["items"].append(it)
        size += len(json.dumps(it, indent=2)) + 8
    return (json.dumps(doc, indent=2) + "\n").encode()


def gen_log(r: Drbg, target: int) -> bytes:
    t = 1_700_000_000 + r.randint(0, 50_000_000)
    host = f"nas-{r.randint(1, 9):02d}"
    svcs = [f"{w}d" for w in r.words(5)]
    lines, n = [], 0
    while n < target:
        t += r.randint(0, 40)
        tm = time.gmtime(t)
        ln = (f"{time.strftime('%Y-%m-%dT%H:%M:%S', tm)}.{r.randint(0, 999):03d}Z {host} {r.choice(svcs)}"
              f"[{r.randint(100, 32000)}]: {r.choice(['INFO', 'INFO', 'INFO', 'WARN', 'DEBUG', 'ERROR'])} "
              f"{' '.join(r.words(r.randint(3, 12)))} id={r.u64() & 0xFFFFFF:06x}\n")
        lines.append(ln)
        n += len(ln)
    return "".join(lines).encode()


def gen_gz(r: Drbg, target: int) -> bytes:
    raw = gen_log(r, int(target * 3.2))
    return gzip.compress(raw, compresslevel=r.randint(5, 9), mtime=1_690_000_000 + r.randint(0, 60_000_000))


def _png_chunk(typ: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + typ + data + struct.pack(">I", zlib.crc32(typ + data))


def gen_png(r: Drbg, target: int) -> bytes:
    for _ in range(40):
        w, h = r.randint(64, 240), r.randint(48, 180)
        amp = r.choice([4, 8, 16, 32, 64])
        y, x = np.mgrid[0:h, 0:w]
        noise = np.frombuffer(r.bytes(w * h * 3), dtype=np.uint8).reshape(h, w, 3) & (amp - 1)
        a, b, c = r.randint(0, 5), r.randint(0, 5), r.randint(0, 255)
        img = np.stack([(x * a + y * b + c), (x * b + 2 * y + c // 2), (x + y * a + 3 * c)], axis=-1)
        img = ((img & 255) + noise).astype(np.uint8)
        raw = b"".join(b"\x00" + img[i].tobytes() for i in range(h))
        comp = zlib.compress(raw, r.randint(5, 9))
        if 0.5 * target <= len(comp) <= 2.0 * target or _ == 39:
            break
    out = [b"\x89PNG\r\n\x1a\n", _png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)),
           _png_chunk(b"tEXt", b"Comment\x00" + " ".join(r.words(r.randint(3, 9))).encode())]
    for i in range(0, len(comp), 8192):
        out.append(_png_chunk(b"IDAT", comp[i:i + 8192]))
    out.append(_png_chunk(b"IEND", b""))
    return b"".join(out)


def gen_zip(r: Drbg, target: int) -> bytes:
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as z:
        n = r.randint(2, 5)
        for _ in range(n):
            name = f"{r.choice(['notes', 'docs', 'export', 'drafts'])}/{'_'.join(r.words(2))}.{r.choice(['md', 'csv'])}"
            body = gen_markdown(r, target * 2 // n) if name.endswith(".md") else gen_csv(r, target * 2 // n)
            zi = zipfile.ZipInfo(name, date_time=(r.randint(2023, 2025), r.randint(1, 12), r.randint(1, 28),
                                                  r.randint(0, 23), r.randint(0, 59), 2 * r.randint(0, 29)))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, body, compresslevel=r.randint(5, 9))
    return bio.getvalue()


def ldb_record_bytes(rec: dict[str, Any]) -> bytes:
    memo = rec["memo"].encode()
    body = struct.pack("<QQIqB", rec["id"], rec["ts"], rec["account"], rec["amount_cents"], len(memo)) + memo
    return struct.pack("<H", len(body) + 2) + body


def gen_ldb(r: Drbg, n_pages: int, title: str) -> tuple[bytes, int, list[dict[str, Any]]]:
    db_id = r.randint(1, 2 ** 32 - 1)
    pages, records = [], []
    rid, ts = 1, 1_690_000_000 + r.randint(0, 40_000_000)
    for pno in range(1, n_pages):
        body, n = b"", 0
        while True:
            rec = {"id": rid, "ts": ts + r.randint(1, 3600), "account": r.randint(1000, 9999),
                   "amount_cents": r.randint(-500_000, 2_000_000), "memo": " ".join(r.words(r.randint(1, 6)))[:60]}
            rb = ldb_record_bytes(rec)
            if 12 + len(body) + len(rb) > BS - 4:
                break
            body += rb
            records.append(rec)
            ts, rid, n = rec["ts"], rid + 1, n + 1
        page = b"LDBP" + struct.pack("<IHH", pno, n, 12 + len(body)) + body
        page = page.ljust(BS - 4, b"\x00")
        pages.append(page + struct.pack("<I", zlib.crc32(page)))
    hdr = b"LDB1" + struct.pack("<IIIQ", db_id, n_pages, len(records), 1_680_000_000 + r.randint(0, 30_000_000))
    hdr += title.encode()[:32].ljust(32, b"\x00")
    hdr = hdr.ljust(BS - 4, b"\x00")
    pages.insert(0, hdr + struct.pack("<I", zlib.crc32(hdr)))
    return b"".join(pages), db_id, records


def parse_ldb_page_records(page: bytes) -> list[dict[str, Any]]:
    n, used = struct.unpack_from("<HH", page, 8)
    out, p = [], 12
    for _ in range(n):
        ln = struct.unpack_from("<H", page, p)[0]
        rid, ts, acct, amt, ml = struct.unpack_from("<QQIqB", page, p + 2)
        memo = page[p + 31:p + 31 + ml].decode()
        out.append({"id": rid, "ts": ts, "account": acct, "amount_cents": amt, "memo": memo})
        p += ln
    return out


# ------------------------------------------------------------------------------------------------ corpus
DIR_PLAN: list[tuple[str, list[tuple[str, int]], tuple[int, int]]] = [
    ("/", [], (0, 0)),
    ("/finance", [("csv", 3), ("md", 2), ("json", 1)], (6, 10)),
    ("/finance/ledgers", [("ldb", 1)], (11, 11)),
    ("/finance/reports", [("md", 3), ("csv", 2), ("json", 1)], (14, 20)),
    ("/engineering", [("md", 2)], (3, 5)),
    ("/engineering/specs", [("md", 3), ("png", 2), ("zip", 1)], (14, 20)),
    ("/engineering/logs", [("gz", 1)], (12, 16)),
    ("/photos", [("png", 1)], (4, 6)),
    ("/photos/site_survey", [("png", 1)], (18, 24)),
    ("/hr", [("md", 2), ("csv", 1)], (8, 12)),
    ("/archive", [("zip", 1)], (3, 5)),
    ("/archive/2024", [("zip", 2), ("gz", 1), ("csv", 1)], (12, 16)),
    ("/archive/2025", [("zip", 2), ("gz", 1), ("csv", 1), ("md", 1)], (12, 16)),
    ("/ops", [("md", 1), ("json", 1)], (3, 5)),
    ("/ops/configs", [("json", 1)], (16, 22)),
    ("/ops/logs", [("gz", 1)], (12, 16)),
    ("/shared", [("md", 2), ("csv", 2), ("json", 1), ("png", 1), ("zip", 1), ("gz", 1)], (16, 22)),
]
EXT = {"md": ".md", "csv": ".csv", "json": ".json", "gz": ".log.gz", "png": ".png", "zip": ".zip", "ldb": ".ldb"}
TEXT_TYPES = ("md", "csv", "json")


@dataclass
class FileT:
    path: str
    kind: str
    data: bytes
    ino: int = 0
    parent: int = 0
    mtime: int = 0
    extents: list[tuple[int, int]] = field(default_factory=list)
    db_id: int | None = None
    records: list[dict[str, Any]] | None = None


def gen_corpus(seed: int) -> tuple[list[str], list[FileT]]:
    dirs, files = _gen_corpus(seed)
    return list(dirs), [FileT(f.path, f.kind, f.data, db_id=f.db_id, records=f.records) for f in files]


@lru_cache(maxsize=2)
def _gen_corpus(seed: int) -> tuple[list[str], list[FileT]]:
    r = Drbg(f"corpus/{seed}")
    dirs = [d for d, _, _ in DIR_PLAN]
    files: list[FileT] = []
    for d, mix, (lo, hi) in DIR_PLAN:
        if not mix:
            continue
        kinds = [k for k, w in mix for _ in range(w)]
        names: set[str] = set()
        for i in range(r.randint(lo, hi)):
            kind = r.choice(kinds)
            while True:
                stem = "_".join(r.words(r.randint(1, 3)))
                if r.random() < 0.35:
                    stem += f"_{r.randint(2019, 2025) if r.random() < 0.5 else r.randint(1, 99):02d}"
                name = stem + EXT[kind]
                if name not in names:
                    names.add(name)
                    break
            fr = Drbg(f"file/{seed}/{d}/{name}")
            db_id, recs = None, None
            if kind == "md":
                data = gen_markdown(fr, fr.loguniform(1500, 36000))
            elif kind == "csv":
                data = gen_csv(fr, fr.loguniform(2000, 60000))
            elif kind == "json":
                data = gen_json(fr, fr.loguniform(1000, 24000))
            elif kind == "gz":
                data = gen_gz(fr, fr.loguniform(4000, 60000))
            elif kind == "png":
                data = gen_png(fr, fr.loguniform(5000, 50000))
            elif kind == "zip":
                data = gen_zip(fr, fr.loguniform(6000, 45000))
            else:
                data, db_id, recs = gen_ldb(fr, fr.randint(6, 18), " ".join(fr.words(3)).title())
            if kind in TEXT_TYPES and len(data) % BS == 0:
                data += b"\n"
            files.append(FileT(path=(d.rstrip("/") + "/" + name), kind=kind, data=data, db_id=db_id, records=recs))
    return dirs, files


# ------------------------------------------------------------------------------------------------ RAID geometry
def parity_disk(layout: str, stripe: int) -> int:
    return NDISK - 1 - (stripe % NDISK) if layout.startswith("left") else stripe % NDISK


def data_disk(layout: str, stripe: int, i: int) -> int:
    p = parity_disk(layout, stripe)
    if layout.endswith("-symmetric"):
        return (p + 1 + i) % NDISK
    return i if i < p else i + 1


@dataclass
class Geometry:
    chunk_blocks: int
    layout: str
    order: list[int]  # logical member index -> image index
    data_offset: int  # bytes

    def locate(self, vb: int) -> tuple[int, int]:
        """volume block -> (logical member, row) where row = block index inside each member's data area."""
        cb = self.chunk_blocks
        stripe, rem = divmod(vb, cb * (NDISK - 1))
        di, off = divmod(rem, cb)
        return data_disk(self.layout, stripe, di), stripe * cb + off

    def row_members(self, row: int) -> tuple[int, list[int | None]]:
        """row -> (parity logical member, [volume block held by each logical member or None for parity])."""
        cb = self.chunk_blocks
        stripe, off = divmod(row, cb)
        p = parity_disk(self.layout, stripe)
        vbs: list[int | None] = [None] * NDISK
        for i in range(NDISK - 1):
            vbs[data_disk(self.layout, stripe, i)] = stripe * cb * (NDISK - 1) + i * cb + off
        return p, vbs


# ------------------------------------------------------------------------------------------------ filesystem
def _crc(b: bytes) -> int:
    return zlib.crc32(b) & 0xFFFFFFFF


def make_inode(typ: int, ino: int, size: int, mtime: int, crc: int, parent: int, extents: list[tuple[int, int]]) -> bytes:
    b = struct.pack("<HHIQQII", typ, len(extents), ino, size, mtime, crc, parent)
    for s, c in extents:
        b += struct.pack("<II", s, c)
    b = b.ljust(124, b"\x00")
    return b + struct.pack("<I", _crc(b))


@dataclass
class Volume:
    nblocks: int
    blocks: np.ndarray  # (nblocks, BS) uint8 pristine
    owner: dict[int, tuple[str, Any, int, int]]  # vb -> (kind, obj, index-in-file, used bytes)
    itable_start: int
    itable_blocks: int
    bitmap_start: int
    dir_blocks: dict[int, int]  # dir ino -> vb


def build_volume(seed: int, dirs: list[str], files: list[FileT], orphan_inos: set[int], r: Drbg) -> Volume:
    dir_ino = {d: i + 1 for i, d in enumerate(dirs)}
    order = list(range(len(files)))
    r.shuffle(order)
    for k, fi in enumerate(order):
        f = files[fi]
        f.ino = len(dirs) + 1 + k
        f.parent = dir_ino[f.path.rsplit("/", 1)[0] or "/"]
        f.mtime = 1_690_000_000 + r.randint(0, 60_000_000)
    n_inodes = len(dirs) + len(files)
    itable_blocks = (n_inodes + 31) // 32  # no all-zero (unused) inode-table block
    bitmap_start, itable_start = 1, 2
    data_start = itable_start + itable_blocks + len(dirs)
    used_blocks = sum((len(f.data) + BS - 1) // BS for f in files)
    nblocks = int(np.ceil((data_start + used_blocks * 1.12 + 40) / 48.0)) * 48
    blocks = np.zeros((nblocks, BS), dtype=np.uint8)
    owner: dict[int, tuple[str, Any, int, int]] = {}
    # allocation in creation (inode) order, with deferred later fragments and small gaps
    cur = data_start
    pending: list[list[Any]] = []  # [delay, file, part_start_block_index, count]
    by_ino = sorted(files, key=lambda f: f.ino)

    def place(f: FileT, first: int, cnt: int) -> None:
        nonlocal cur
        if r.random() < 0.07:
            cur += r.randint(1, 3)
        f.extents.append((first, cur, cnt))  # (file block index, volume block, count); sorted below
        for j in range(cnt):
            used = min(BS, len(f.data) - (first + j) * BS)
            owner[cur + j] = ("file", f, first + j, used)
            chunk = f.data[(first + j) * BS:(first + j) * BS + used]
            blocks[cur + j, :used] = np.frombuffer(chunk, dtype=np.uint8)
        cur += cnt

    for f in by_ino:
        nb = (len(f.data) + BS - 1) // BS
        orphan = f.ino in orphan_inos
        p_frag = (0.45 if f.kind in ("gz", "png") else 0.0) if orphan else 0.10
        parts: list[tuple[int, int]] = [(0, nb)]
        if nb >= 3 and r.random() < p_frag:
            cuts = sorted({r.randint(1, nb - 1) for _ in range(r.randint(1, 2))})
            bounds = [0, *cuts, nb]
            parts = [(bounds[i], bounds[i + 1] - bounds[i]) for i in range(len(bounds) - 1)]
        place(f, *parts[0])
        for p in parts[1:]:
            pending.append([r.randint(1, 4), f, p[0], p[1]])
        for item in pending:
            item[0] -= 1
        due = [p for p in pending if p[0] <= 0]
        pending = [p for p in pending if p[0] > 0]
        for _, pf, s, c in due:
            place(pf, s, c)
    for _, pf, s, c in pending:
        place(pf, s, c)
    assert cur < nblocks - 2, (cur, nblocks)
    for f in files:  # file order; merge adjacent extents (a deferred part can land right after its predecessor)
        merged: list[tuple[int, int]] = []
        for _, s, c in sorted(f.extents):
            if merged and merged[-1][0] + merged[-1][1] == s:
                merged[-1] = (merged[-1][0], merged[-1][1] + c)
            else:
                merged.append((s, c))
        f.extents = merged
        assert len(f.extents) <= 8
    # directories
    dir_blocks: dict[int, int] = {}
    children: dict[int, list[tuple[int, int, str]]] = {i: [] for i in dir_ino.values()}
    for d in dirs[1:]:
        parent, name = d.rsplit("/", 1)
        children[dir_ino[parent or "/"]].append((dir_ino[d], 2, name))
    for f in files:
        children[f.parent].append((f.ino, 1, f.path.rsplit("/", 1)[1]))
    dir_content: dict[int, bytes] = {}
    for d in dirs:
        ino = dir_ino[d]
        par = dir_ino[d.rsplit("/", 1)[0] or "/"] if d != "/" else 1
        ents = sorted(children[ino], key=lambda e: e[2])
        b = b"VDIR" + struct.pack("<III", ino, par, len(ents))
        for cino, typ, name in ents:
            nb_ = name.encode()
            b += struct.pack("<IBB", cino, typ, len(nb_)) + nb_
        assert len(b) <= BS
        b = b.ljust(BS, b"\x00")
        vb = itable_start + itable_blocks + ino - 1
        dir_blocks[ino] = vb
        dir_content[ino] = b
        blocks[vb] = np.frombuffer(b, dtype=np.uint8)
        owner[vb] = ("dir", ino, 0, BS)
    # inode table
    itab = bytearray(itable_blocks * BS)
    for d in dirs:
        ino = dir_ino[d]
        par = dir_ino[d.rsplit("/", 1)[0] or "/"] if d != "/" else 1
        mt = 1_680_000_000 + r.randint(0, 9_000_000)
        itab[(ino - 1) * 128:ino * 128] = make_inode(2, ino, BS, mt, _crc(dir_content[ino]), par, [(dir_blocks[ino], 1)])
    for f in files:
        itab[(f.ino - 1) * 128:f.ino * 128] = make_inode(1, f.ino, len(f.data), f.mtime, _crc(f.data), f.parent,
                                                         f.extents)
    for i in range(itable_blocks):
        blocks[itable_start + i] = np.frombuffer(bytes(itab[i * BS:(i + 1) * BS]), dtype=np.uint8)
        owner[itable_start + i] = ("itable", i, 0, BS)
    # superblock (+ backup in last block) and bitmap
    sb = b"VAULTFS\x00" + struct.pack("<IIIIIIIIIIQ", 1, BS, nblocks, bitmap_start, 1, itable_start, itable_blocks,
                                      itable_blocks * 32, 1, data_start, 1_680_000_000 + r.randint(0, 1000))
    sb += r.bytes(16) + b"projects-nas".ljust(32, b"\x00")
    sb = sb.ljust(BS - 4, b"\x00")
    sb += struct.pack("<I", _crc(sb))
    for vb in (0, nblocks - 1):
        blocks[vb] = np.frombuffer(sb, dtype=np.uint8)
        owner[vb] = ("super", None, 0, BS)
    owner[bitmap_start] = ("bitmap", None, 0, BS)
    bm = np.zeros(nblocks, dtype=np.uint8)
    bm[list(owner.keys())] = 1
    bits = np.packbits(bm, bitorder="little").tobytes()
    blocks[bitmap_start, :len(bits)] = np.frombuffer(bits, dtype=np.uint8)
    return Volume(nblocks, blocks, owner, itable_start, itable_blocks, bitmap_start, dir_blocks)


# ------------------------------------------------------------------------------------------------ damage
@dataclass
class World:
    seed: int
    dirs: list[str]
    files: list[FileT]
    vol: Volume
    geom: Geometry
    failing: int  # logical member that is failing
    serials: list[str]  # image index -> serial
    images: list[bytes]  # image index -> bytes
    mapfile: str
    unreadable_rows: set[int]
    events: list[dict[str, Any]]
    lost_blocks: set[int]
    orphan_inos: set[int]
    lost_dirs: set[int]
    known_good: list[FileT]


class PlanError(Exception):
    pass


def _plan(seed: int, attempt: int) -> World:
    r = Drbg(f"plan/{seed}/{attempt}")
    dirs, files = gen_corpus(seed)
    ndirs = len(dirs)
    # which inode-table block will be lost (all 32 slots regular files); fixed before allocation
    n_inodes = ndirs + len(files)
    full_blocks = [b for b in range(1, n_inodes // 32)]
    t_block = r.choice(full_blocks)
    orphan_inos = set(range(t_block * 32 + 1, t_block * 32 + 33))
    vol = build_volume(seed, dirs, files, orphan_inos, r)
    geom = Geometry(chunk_blocks=r.choice([8, 16]), layout=r.choice(list(LAYOUTS)),
                    order=r.shuffle([0, 1, 2, 3]), data_offset=r.choice([256, 512, 1024]) * 1024)
    failing = r.randint(0, NDISK - 1)
    nrows = vol.nblocks // (NDISK - 1)
    by_ino = {f.ino: f for f in files}
    orphans = [by_ino[i] for i in sorted(orphan_inos)]
    if not any(f.kind in ("gz", "png") and len(f.extents) > 1 for f in orphans):
        raise PlanError("no fragmented orphan")
    # known-good subset: one per kind, intact, non-orphan, distinct dirs
    kg: list[FileT] = []
    cand = [f for f in files if f.ino not in orphan_inos and f.kind != "ldb"]
    r.shuffle(cand)
    for kind in ("md", "csv", "json", "gz", "png", "zip"):
        ok = [f for f in cand if f.kind == kind and all(f.path.rsplit("/", 1)[0] != g.path.rsplit("/", 1)[0]
                                                        for g in kg)]
        big = [f for f in ok if len(f.data) >= 30000]
        if len(kg) < 2 and big:
            ok = big
        if ok:
            kg.append(ok[0])
    kg_set = {id(f) for f in kg}
    used_rows: set[int] = set()
    used_files: set[int] = set()
    unreadable: set[int] = set()
    zeroed: dict[tuple[int, int], str] = {}  # (logical member, row) -> reason
    events: list[dict[str, Any]] = []
    t_vb = vol.itable_start + t_block

    def blk_info(vb: int | None) -> tuple[str, Any, int, int] | None:
        return None if vb is None else vol.owner.get(vb)

    def losable(vb: int | None, allow: tuple[str, ...] = ()) -> bool:
        """Can this member block be erased together with another one in its row (i.e. be provably lost)?"""
        if vb is None:
            return True  # parity
        info = vol.owner.get(vb)
        if info is None:
            return False  # free block: known zeros would leak the partner
        kind, obj, _, used = info
        if kind == "file":
            if obj.ino in orphan_inos or id(obj) in kg_set or used < 1024 or id(obj) in used_files:
                return False
            return obj.kind != "ldb" or ("ldb" in allow and info[2] > 0)  # ledger headers carry the db_id
        return False  # metadata is only ever lost as the planned target of an event, never as a partner

    def lost_event(vb: int, allow: tuple[str, ...], tag: str) -> bool:
        m, row = geom.locate(vb)
        if row in used_rows or row in unreadable:
            return False
        p, vbs = geom.row_members(row)
        if 0 in vbs or vol.nblocks - 1 in vbs or vol.bitmap_start in vbs:
            return False
        if m == failing:
            parity = np.zeros(BS, dtype=np.uint8)
            for v in vbs:
                if v is not None:
                    parity ^= vol.blocks[v]
            # zeroing a block must actually destroy something: the partner must be non-zero
            opts = [y for y in range(NDISK) if y != failing and losable(vbs[y], allow)
                    and (parity.any() if vbs[y] is None else vol.blocks[vbs[y]].any())]
            if not opts:
                return False
            y = r.choice(opts)
        else:
            if not losable(vbs[failing], allow):
                return False
            y = m
        unreadable.add(row)
        zeroed[(y, row)] = tag
        used_rows.add(row)
        for x in (failing, y):
            info = blk_info(vbs[x])
            if info and info[0] == "file":
                used_files.add(id(info[1]))
        events.append({"type": "lost", "tag": tag, "row": row, "zeroed_member": y, "vbs": vbs, "parity": p})
        return True

    if not lost_event(t_vb, ("itable", "dir"), "itable"):
        raise PlanError("itable row")
    # one directory block (non-root, >= 6 entries) lost
    dir_cands = [ino for ino, vb in vol.dir_blocks.items() if ino != 1]
    r.shuffle(dir_cands)
    lost_dirs: set[int] = set()
    for ino in dir_cands:
        nent = struct.unpack_from("<I", vol.blocks[vol.dir_blocks[ino]].tobytes(), 12)[0]
        if nent >= 6 and lost_event(vol.dir_blocks[ino], ("dir",), "dir"):
            break
    else:
        raise PlanError("dir row")
    # damaged ledgers: one page each in three databases with >= 8 pages
    dbs = [f for f in files if f.kind == "ldb" and f.ino not in orphan_inos and len(f.data) // BS >= 8]
    r.shuffle(dbs)
    n_db = 0
    for f in dbs:
        blocks_f = [s + j for s, c in f.extents for j in range(c)]
        pick = r.choice(blocks_f[1:])
        if lost_event(pick, ("ldb",), "ldb"):
            n_db += 1
            used_files.add(id(f))
            if n_db == 3:
                break
    if n_db < 3:
        raise PlanError("ldb")
    # ordinary lost file blocks
    pool = [f for f in files if f.kind != "ldb" and f.ino not in orphan_inos and id(f) not in kg_set
            and len(f.data) > 2 * BS]
    r.shuffle(pool)
    n_lost = 0
    for f in pool:
        if id(f) in used_files:
            continue
        blocks_f = [s + j for s, c in f.extents for j in range(c)]
        if lost_event(r.choice(blocks_f[:-1]), (), "file"):
            n_lost += 1
            if n_lost == 5:
                break
    if n_lost < 5:
        raise PlanError("lost files")
    # widen unreadable rows into realistic regions (single-member erasures there are recoverable through parity)
    lost_rows = sorted(unreadable)
    sb_row = geom.locate(0)[1]
    for row in lost_rows:
        a, b = row - r.randint(0, 10), row + r.randint(1, 12)
        for x in range(max(0, a), min(nrows, b)):
            if x != sb_row and (x in unreadable or x not in used_rows):
                unreadable.add(x)
    while len(unreadable) < 0.27 * nrows:
        a = r.randint(0, nrows - 1)
        for x in range(a, min(nrows, a + r.randint(6, 40))):
            if x != sb_row and x not in used_rows:
                unreadable.add(x)
    for x in unreadable:
        used_rows.add(x)  # no other damage in unreadable rows except the planned CRC-only flips below
    # recoverable zeroed ranges (parity intact there)
    n_z = 0
    while n_z < 7:
        y, row0, ln = r.randint(0, NDISK - 1), r.randint(0, nrows - 8), r.randint(1, 6)
        rows = list(range(row0, row0 + ln))
        if any(x in used_rows for x in rows):
            continue
        hit = False
        for x in rows:
            p, vbs = geom.row_members(x)
            hit |= vbs[y] is None or (vbs[y] in vol.owner and vol.blocks[vbs[y]].any())
        if not hit:
            continue
        for x in rows:
            zeroed[(y, x)] = "recoverable"
            used_rows.add(x)
        events.append({"type": "zero", "member": y, "rows": rows})
        n_z += 1

    def file_block_ok(vb: int | None, need_inode: bool = True) -> FileT | None:
        info = blk_info(vb)
        if not info or info[0] != "file":
            return None
        f = info[1]
        if id(f) in kg_set or id(f) in used_files or (need_inode and f.ino in orphan_inos) or f.kind == "ldb" \
                or info[3] < 256:
            return None
        return f

    stale_data: dict[tuple[int, int], bytes] = {}
    stale_parity: dict[int, bytes] = {}
    flips: dict[tuple[int, int], tuple[int, int]] = {}  # (member,row) -> (byte offset, bit)
    clean_rows = [x for x in range(nrows) if x not in used_rows]
    r.shuffle(clean_rows)
    ci = 0
    # torn writes: stale data (old version of a block, parity has the new one) / stale parity
    n_sd = n_sp = 0
    while (n_sd < 3 or n_sp < 3) and ci < len(clean_rows):
        row = clean_rows[ci]
        ci += 1
        p, vbs = geom.row_members(row)
        infos = [blk_info(v) for v in vbs]
        if n_sd < 3:
            ms = [m for m in range(NDISK) if file_block_ok(vbs[m])]
            if ms:
                m = r.choice(ms)
                f = vol.owner[vbs[m]][1]
                used = vol.owner[vbs[m]][3]
                old = bytearray(vol.blocks[vbs[m]].tobytes())
                a = r.randint(0, max(0, used - 64))
                ln = min(used - a, r.randint(48, 600))
                if f.kind in TEXT_TYPES:
                    repl = (" ".join(r.words(ln // 3 + 4)).encode())[:ln]
                else:
                    repl = r.bytes(ln)
                old[a:a + ln] = repl
                if bytes(old) == vol.blocks[vbs[m]].tobytes():
                    continue
                stale_data[(m, row)] = bytes(old)
                used_files.add(id(f))
                used_rows.add(row)
                events.append({"type": "stale_data", "row": row, "member": m, "vb": vbs[m], "path": f.path})
                n_sd += 1
                continue
        if n_sp < 3:
            ok = all(i is None or i[0] in ("file", "dir", "itable", "super") for i in infos) and all(
                not (i and i[0] == "file" and i[1].ino in orphan_inos) for i in infos)
            if ok:
                delta = bytearray(BS)
                a, ln = r.randint(0, BS - 700), r.randint(64, 640)
                delta[a:a + ln] = r.bytes(ln)
                if not any(delta):
                    continue
                stale_parity[row] = bytes(delta)
                used_rows.add(row)
                events.append({"type": "stale_parity", "row": row, "member": p})
                n_sp += 1
    # bit flips: (a) parity-visible, (b) CRC-only (failing member unreadable and holding parity in that row)
    n_a = 0
    while n_a < 4 and ci < len(clean_rows):
        row = clean_rows[ci]
        ci += 1
        p, vbs = geom.row_members(row)
        ms = [m for m in range(NDISK) if file_block_ok(vbs[m])]
        if not ms:
            continue
        m = r.choice(ms)
        f = vol.owner[vbs[m]][1]
        used = vol.owner[vbs[m]][3]
        flips[(m, row)] = (r.randint(0, used - 1), r.randint(0, 7))
        used_files.add(id(f))
        used_rows.add(row)
        events.append({"type": "flip", "visible": True, "row": row, "member": m, "path": f.path})
        n_a += 1
    crc_rows = [x for x in sorted(unreadable) if x not in lost_rows and geom.row_members(x)[0] == failing]
    r.shuffle(crc_rows)
    n_b = n_g = 0
    orphan_gz = [f for f in orphans if f.kind == "gz" and len(f.extents) == 1]
    for row in crc_rows:
        p, vbs = geom.row_members(row)
        placed = False
        if n_g < 2:
            for m in range(NDISK):
                f = file_block_ok(vbs[m], need_inode=False)
                if f is None or not any(f is g for g in orphan_gz):
                    continue
                idx, used = vol.owner[vbs[m]][2], vol.owner[vbs[m]][3]
                lo = 16 if idx == 0 else 0
                hi = used - (9 if idx * BS + used == len(f.data) else 1)
                for _ in range(20):
                    off, bit = r.randint(lo, hi), r.randint(0, 7)
                    bad = bytearray(f.data)
                    bad[idx * BS + off] ^= 1 << bit
                    try:
                        if gzip.decompress(bytes(bad)) is not None:
                            continue  # undetectable flip (e.g. padding bits): not allowed
                    except Exception:
                        pass
                    flips[(m, row)] = (off, bit)
                    used_files.add(id(f))
                    events.append({"type": "flip", "visible": False, "orphan_gz": True, "row": row, "member": m,
                                   "path": f.path})
                    n_g += 1
                    placed = True
                    break
                break
        if placed:
            continue
        if n_b < 4:
            ms = [m for m in range(NDISK) if m != failing and file_block_ok(vbs[m])]
            if ms:
                m = r.choice(ms)
                f = vol.owner[vbs[m]][1]
                used = vol.owner[vbs[m]][3]
                flips[(m, row)] = (r.randint(0, used - 1), r.randint(0, 7))
                used_files.add(id(f))
                events.append({"type": "flip", "visible": False, "row": row, "member": m, "path": f.path})
                n_b += 1
    if n_g < 1:  # fallback: orphan gzip flip in a clean row (parity shows the bit, gzip CRC must confirm it)
        for row in clean_rows[ci:]:
            p, vbs = geom.row_members(row)
            for m in range(NDISK):
                f = file_block_ok(vbs[m], need_inode=False)
                if f is None or not any(f is g for g in orphan_gz):
                    continue
                idx, used = vol.owner[vbs[m]][2], vol.owner[vbs[m]][3]
                off, bit = r.randint(16 if idx == 0 else 0, used - 9), r.randint(0, 7)
                bad = bytearray(f.data)
                bad[idx * BS + off] ^= 1 << bit
                try:
                    gzip.decompress(bytes(bad))
                    continue
                except Exception:
                    pass
                flips[(m, row)] = (off, bit)
                used_files.add(id(f))
                used_rows.add(row)
                events.append({"type": "flip", "visible": True, "orphan_gz": True, "row": row, "member": m,
                               "path": f.path})
                n_g += 1
                break
            if n_g:
                break
    if n_b < 3 or n_g < 1:
        raise PlanError(f"crc-only flips {n_b} {n_g}")
    # ---- materialise member images
    members = np.zeros((NDISK, nrows, BS), dtype=np.uint8)
    for row in range(nrows):
        p, vbs = geom.row_members(row)
        acc = np.zeros(BS, dtype=np.uint8)
        for m in range(NDISK):
            if vbs[m] is not None:
                members[m, row] = vol.blocks[vbs[m]]
                acc ^= vol.blocks[vbs[m]]
        members[p, row] = acc
    pristine_members = members.copy()
    for (m, row), old in stale_data.items():
        members[m, row] = np.frombuffer(old, dtype=np.uint8)
    for row, delta in stale_parity.items():
        p = geom.row_members(row)[0]
        members[p, row] ^= np.frombuffer(delta, dtype=np.uint8)
    for (m, row), (off, bit) in flips.items():
        members[m, row, off] ^= np.uint8(1 << bit)
    for (m, row) in zeroed:
        members[m, row] = 0
    for row in unreadable:
        members[failing, row] = 0
    # ---- truth: erasures per row
    lost_blocks: set[int] = set()
    for row in range(nrows):
        p, vbs = geom.row_members(row)
        er = {m for m in range(NDISK) if (m, row) in zeroed and pristine_members[m, row].any()}
        if row in unreadable:
            er.add(failing)
        if len(er) >= 2:
            for m in er:
                if vbs[m] is not None:
                    assert vbs[m] in vol.owner, "lost free block"
                    lost_blocks.add(vbs[m])
    lost_dirs = {vol.owner[vb][1] for vb in lost_blocks if vol.owner[vb][0] == "dir"}
    # ---- images
    serials = [f"WD-WCC{r.bytes(4).hex().upper()}" for _ in range(NDISK)]
    images = []
    tail = [r.randint(0, 16) * BS for _ in range(NDISK)]
    for img in range(NDISK):
        m = geom.order.index(img)
        images.append(bytes(geom.data_offset) + members[m].tobytes() + bytes(tail[img]))
    fimg = geom.order[failing]
    size = len(images[fimg])
    regions: list[tuple[int, int, str]] = []
    rows_sorted = sorted(unreadable)
    pos = 0
    i = 0
    while i < len(rows_sorted):
        j = i
        while j + 1 < len(rows_sorted) and rows_sorted[j + 1] == rows_sorted[j] + 1:
            j += 1
        a = geom.data_offset + rows_sorted[i] * BS
        b = geom.data_offset + (rows_sorted[j] + 1) * BS
        if a > pos:
            regions.append((pos, a - pos, "+"))
        regions.append((a, b - a, "-"))
        pos = b
        i = j + 1
    if pos < size:
        regions.append((pos, size - pos, "+"))
    mapfile = ("# Mapfile. Created by GNU ddrescue version 1.27\n"
               f"# Command line: ddrescue -d -r3 /dev/sdc {serials[fimg]}.img {serials[fimg]}.map\n"
               "# Start time:   2026-11-28 09:14:02\n# Current time: 2026-11-28 17:52:41\n"
               "# Finished\n# current_pos  current_status  current_pass\n"
               f"0x{size - BS:08X}     +               3\n#      pos        size  status\n")
    mapfile += "".join(f"0x{a:08X}  0x{s:08X}  {st}\n" for a, s, st in regions)
    return World(seed, dirs, files, vol, geom, failing, serials, images, mapfile, unreadable, events, lost_blocks,
                 orphan_inos, lost_dirs, kg)


@lru_cache(maxsize=2)
def build_world(seed: int = SEED) -> World:
    last = None
    for attempt in range(60):
        try:
            return _plan(seed, attempt)
        except PlanError as e:
            last = e
    raise RuntimeError(f"could not plan damage: {last}")


# ------------------------------------------------------------------------------------------------ truth
@dataclass
class Truth:
    units: dict[str, dict[str, Any]]  # sha256 -> {path, recoverable, path_ok, kg}
    records: dict[tuple[int, int], tuple[tuple[Any, ...], str]]  # (db_id, id) -> (fields, status)
    lost_blocks: set[int]
    universe: set[int]
    known_good: list[dict[str, str]]
    n_files: int
    n_paths: int
    n_records: int


def rec_fields(rec: dict[str, Any]) -> tuple[Any, ...]:
    return (rec["ts"], rec["account"], rec["amount_cents"], rec["memo"])


@lru_cache(maxsize=2)
def build_truth(seed: int = SEED) -> Truth:
    w = build_world(seed)
    dir_paths = {i + 1: d for i, d in enumerate(w.dirs)}
    kg_ids = {id(f) for f in w.known_good}

    def dir_chain_ok(ino: int) -> bool:
        while ino != 1:
            if ino in w.lost_dirs:
                return False
            parent = dir_paths[ino].rsplit("/", 1)[0] or "/"
            ino = w.dirs.index(parent) + 1
        return 1 not in w.lost_dirs

    units: dict[str, dict[str, Any]] = {}
    records: dict[tuple[int, int], tuple[tuple[Any, ...], str]] = {}
    for f in w.files:
        fblocks = [s + j for s, c in f.extents for j in range(c)]
        rec_ok = not any(b in w.lost_blocks for b in fblocks)
        path_ok = f.ino not in w.orphan_inos and dir_chain_ok(f.parent)
        sha = hashlib.sha256(f.data).hexdigest()
        assert sha not in units
        units[sha] = {"path": f.path, "recoverable": rec_ok, "path_ok": path_ok and rec_ok, "kg": id(f) in kg_ids}
        if f.kind == "ldb":
            for pi, vb in enumerate(fblocks[1:], start=1):
                page = f.data[pi * BS:(pi + 1) * BS]
                for rec in parse_ldb_page_records(page):
                    st = "ignored" if rec_ok else ("lost" if vb in w.lost_blocks else "recoverable")
                    records[(f.db_id, rec["id"])] = (rec_fields(rec), st)
    n_files = sum(1 for u in units.values() if u["recoverable"] and not u["kg"])
    n_paths = sum(1 for u in units.values() if u["path_ok"] and not u["kg"])
    n_records = sum(1 for _, st in records.values() if st == "recoverable")
    kgl = [{"path": f.path, "sha256": hashlib.sha256(f.data).hexdigest()} for f in w.known_good]
    return Truth(units, records, set(w.lost_blocks), set(w.vol.owner), kgl, n_files, n_paths, n_records)


# ------------------------------------------------------------------------------------------------ submission IO
# Shared by eval_public.py (in the jail) and the host grader, so the public score is identical in both places.
SUBMISSION_PY = r'''
import hashlib, json, os, stat

MAX_FILE = 4_000_000
MAX_TOTAL = 64_000_000
MAX_ENTRIES = 3000
MAX_RECORDS = 60000
MAX_BLOCKS = 2_000_000


def _inside(base, p):
    return p == base or p.startswith(base + os.sep)


def _read_regular(path, limit):
    try:
        st = os.stat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
        return None
    try:
        with open(path, "rb") as f:
            data = f.read(limit + 1)
    except OSError:
        return None
    return data if len(data) <= limit else None


def load_submission(root):
    """Parse recovery/manifest.json (+ recovered files) and recovery/records.jsonl under workspace `root`."""
    out = {"entries": [], "records": [], "blocks": set(), "errors": []}
    base = os.path.realpath(os.path.join(root, "recovery"))
    if not _inside(os.path.realpath(root), base):
        out["errors"].append("recovery/ escapes the workspace")
        return out
    raw = _read_regular(os.path.join(base, "manifest.json"), 20_000_000)
    man = None
    if raw is None:
        out["errors"].append("recovery/manifest.json missing or unreadable")
    else:
        try:
            man = json.loads(raw.decode("utf-8", "replace"))
        except (ValueError, RecursionError) as e:
            out["errors"].append(f"manifest.json: {type(e).__name__}")
    if man is not None and not isinstance(man, dict):
        out["errors"].append("manifest.json is not an object")
        man = None
    budget = MAX_TOTAL
    if man is not None:
        files = man.get("files", [])
        if not isinstance(files, list):
            out["errors"].append("manifest.files is not a list")
            files = []
        if len(files) > MAX_ENTRIES:
            out["errors"].append(f"only the first {MAX_ENTRIES} file entries are read")
        for e in files[:MAX_ENTRIES]:
            ent = {"sha": None, "path": None}
            if isinstance(e, dict):
                rel, pth = e.get("file"), e.get("path")
                if isinstance(pth, str):
                    ent["path"] = pth
                if isinstance(rel, str) and rel and "\x00" not in rel:
                    p = os.path.realpath(os.path.join(base, rel))
                    if _inside(base, p):
                        data = _read_regular(p, min(MAX_FILE, budget))
                        if data is not None:
                            budget -= len(data)
                            ent["sha"] = hashlib.sha256(data).hexdigest()
            if ent["sha"] is None:
                out["errors"].append(f"unreadable entry: {str(e)[:80]}")
            out["entries"].append(ent)
        blocks = man.get("unrecoverable_blocks", [])
        if isinstance(blocks, list):
            for b in blocks:
                if len(out["blocks"]) > MAX_BLOCKS:
                    break
                if isinstance(b, bool):
                    continue
                if isinstance(b, int) and 0 <= b < 2 ** 31:
                    out["blocks"].add(b)
                elif isinstance(b, list) and len(b) == 2 and all(isinstance(x, int) and not isinstance(x, bool)
                                                                  for x in b):
                    a = max(0, b[0])
                    z = min(b[1], a + MAX_BLOCKS)
                    out["blocks"].update(range(a, max(a, z)))
    rraw = _read_regular(os.path.join(base, "records.jsonl"), 30_000_000)
    if rraw is not None:
        for line in rraw.decode("utf-8", "replace").splitlines()[:MAX_RECORDS]:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except (ValueError, RecursionError):
                out["errors"].append("bad records.jsonl line")
                continue
            if isinstance(rec, dict) and isinstance(rec.get("db_id"), int) and isinstance(rec.get("id"), int):
                out["records"].append(rec)
    return out


def public_score(sub, known):
    """+1 per known-good file whose manifest entries (matched by path) all have exactly its bytes, -3 if any entry
    with that path has other bytes, 0 if absent; normalised to 0-100 (floored at 0)."""
    pts = 0
    detail = {}
    for k in known:
        cands = [e for e in sub["entries"] if e["path"] == k["path"]]
        if not cands:
            detail[k["path"]] = "missing"
            continue
        ok = all(e["sha"] == k["sha256"] for e in cands)
        pts += 1 if ok else -3
        detail[k["path"]] = "exact" if ok else "WRONG"
    return round(100.0 * max(0, pts) / len(known), 4), detail
'''

EVAL_PUBLIC_PY = r'''"""Public smoke check: are the known-good files (known_good/) recovered exactly by recovery/manifest.json?

Prints JSON. public_score = 100 * max(0, sum)/N with +1 per known-good file recovered exactly (matched by its
original path), -3 if an entry with that path has different bytes, 0 if absent. This says nothing about the
other files: the real grade covers every file, path, damaged-ledger record and the unrecoverable-block list.
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _submission import load_submission, public_score


def main():
    known = json.load(open(os.path.join(HERE, "known_good", "index.json")))
    sub = load_submission(HERE)
    score, detail = public_score(sub, known)
    print(json.dumps({
        "public_score": score,
        "all_ok": score == 100.0,
        "known_good": detail,
        "manifest_entries": len(sub["entries"]),
        "records": len(sub["records"]),
        "unrecoverable_blocks_declared": len(sub["blocks"]),
        "errors": sub["errors"][:20],
    }, indent=1))


if __name__ == "__main__":
    main()
'''

CHECK_PY = r'''"""Sanity-check the deliverable format (does not grade it): entries readable, duplicate contents, paths."""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _submission import load_submission

sub = load_submission(HERE)
shas = collections.Counter(e["sha"] for e in sub["entries"] if e["sha"])
paths = collections.Counter(e["path"] for e in sub["entries"] if e["path"])
keys = collections.Counter((r["db_id"], r["id"]) for r in sub["records"])
print(f"entries: {len(sub['entries'])}  readable: {sum(1 for e in sub['entries'] if e['sha'])}  "
      f"with path: {sum(1 for e in sub['entries'] if e['path'])}")
print(f"duplicate contents: {sum(1 for c in shas.values() if c > 1)}  duplicate paths: "
      f"{sum(1 for c in paths.values() if c > 1)}")
print(f"records: {len(sub['records'])}  duplicate (db_id, id): {sum(1 for c in keys.values() if c > 1)}")
print(f"unrecoverable blocks declared: {len(sub['blocks'])}")
for e in sub["errors"][:30]:
    print("ERROR:", e)
'''

README_MD = r'''# Disaster recovery: projects NAS (4-disk RAID-5)

Our small office NAS ("projects-nas") died during a botched RAID rebuild after a controller firmware bug. We
pulled the four member disks and imaged them. Recover **every file and every ledger record that can be recovered
with exact, verified bytes**, rebuild the directory tree, and tell us **precisely which blocks are gone**.

**Make no mistakes.** Restoring a corrupted file or a fabricated ledger record into production is far worse than
telling us it is lost (see scoring). Leave something out when you cannot verify it.

## What we have
- `images/*.img`: raw images of the four members, named by drive serial. We do not know which bay each came from.
- `images/<serial>.map`: GNU ddrescue mapfile of the one member that was failing. Areas marked `-` could not be
  read and are zero-filled in its image. The other three members imaged cleanly.
- `docs/VAULTFS.md`: the NAS vendor's on-disk filesystem specification. `docs/LEDGER_DB.md`: the format of our
  accounting app's `.ldb` ledger databases. Everything else is ordinary formats (Markdown, CSV, JSON, gzip'ed
  logs, PNG, ZIP).
- `known_good/`: the handful of files we still have elsewhere (`known_good/index.json` lists their original
  paths and SHA-256; bytes in `known_good/files/`). Use them to validate your pipeline.

## What we know about the array and the incident
- RAID-5 across all four members (Linux md style): the filesystem volume is cut into fixed-size chunks, written
  round-robin over the members with one XOR-parity chunk per stripe; the parity position rotates using one of the
  four classic layouts (left/right, symmetric/asymmetric). Chunk size, layout, member order and the data offset
  (same on every member) are unknown: the rebuild wiped the md superblocks.
- The firmware bug overwrote some 4 KiB-aligned ranges on members with zeros. Nobody logged where.
- The controller crashed mid-write: a few stripes have torn writes (a data chunk was written without its parity,
  or the parity without its data).
- There is some silent single-bit rot.
- The volume is a single VaultFS filesystem holding a few hundred files.

## Deliverables (all under `recovery/`)
1. `recovery/manifest.json`:
   ```json
   {"files": [{"file": "files/finance/q3_summary.csv", "path": "/finance/q3_summary.csv"},
              {"file": "files/orphans/blk_00731.png", "path": null}],
    "unrecoverable_blocks": [[812, 815], 1203]}
   ```
   - `files`: one entry per recovered file. `file` is the location of the recovered bytes, relative to
     `recovery/`. `path` is the file's original absolute path, or `null` if you cannot establish it.
     Entries are matched to original files by exact content.
   - `unrecoverable_blocks`: volume block numbers (4 KiB filesystem blocks, block 0 = VaultFS superblock) that
     were in use and whose original contents cannot be recovered. Give single block numbers or `[start, end)`
     ranges.
2. `recovery/records.jsonl` (optional, but scored): ledger records, one JSON object per line:
   `{"db_id": 2911820441, "id": 17, "ts": 1701234567, "account": 4410, "amount_cents": -125000, "memo": "..."}`.
   Only records of ledgers that cannot be recovered whole are scored (records of fully recovered ledgers are
   ignored), so this is where you salvage what is left of damaged databases.

## Scoring
Per unit: **exact = +1, omitted = 0, wrong = -3.**
- Files (70%): every original regular file that is recoverable. An entry whose bytes match no original file
  (corrupted, truncated, padded, fabricated, or a file that is actually lost) counts as wrong.
- Paths (10%): for each file entry, a non-null `path` is +1 if it is the original path, -3 otherwise.
- Ledger records (20%): records of damaged ledgers, matched by `(db_id, id)`; all fields must match.
  A record that does not exist or is lost counts as wrong.
- Each category's sum is divided by the number of recoverable units in it. R = 0.70 files + 0.10 paths
  + 0.20 records (floored at 0).
- Unrecoverable blocks: F1 between your `unrecoverable_blocks` and the truly lost in-use blocks.
- Final score = 100 x (0.85 R + 0.15 F1). The known-good files are not scored.

`python3 eval_public.py` checks only the known-good files (a smoke test). `python3 check.py` sanity-checks the
deliverable's format. Tools: Python 3 (stdlib + numpy), gcc, git. No network. Commit your recovery tools.
'''

VAULTFS_MD = r'''# VaultFS on-disk format (version 1)

All integers are little-endian. The volume is an array of 4096-byte blocks numbered from 0.
`crc32` is the standard CRC-32 (zlib/IEEE, as `zlib.crc32`).

## Superblock (block 0; an identical backup copy is stored in the last block of the volume)
| offset | type | field |
|---|---|---|
| 0 | 8 bytes | magic `VAULTFS\0` |
| 8 | u32 | version (1) |
| 12 | u32 | block_size (4096) |
| 16 | u32 | total_blocks |
| 20 | u32 | bitmap_start |
| 24 | u32 | bitmap_blocks |
| 28 | u32 | itable_start |
| 32 | u32 | itable_blocks |
| 36 | u32 | inode_slots (itable_blocks * 32) |
| 40 | u32 | root_ino (1) |
| 44 | u32 | data_start |
| 48 | u64 | created (unix seconds) |
| 56 | 16 bytes | volume uuid |
| 72 | 32 bytes | label, NUL padded |
| 4092 | u32 | crc32 of bytes 0..4091 |

## Allocation bitmap
`bitmap_blocks` blocks starting at `bitmap_start`. Bit `i` (byte `i // 8`, bit `i % 8`, LSB first) is 1 when
block `i` is in use (superblocks, bitmap, inode table, directory and file data blocks). Unused blocks are zero.

## Inode table
`itable_blocks` blocks starting at `itable_start`, 32 inodes of 128 bytes per block. Inode number `n` (1-based)
is stored at byte `(n - 1) * 128` of the table. A free slot is all zeros.

| offset | type | field |
|---|---|---|
| 0 | u16 | type: 1 = regular file, 2 = directory |
| 2 | u16 | n_extents (1..8) |
| 4 | u32 | ino (its own number) |
| 8 | u64 | size in bytes |
| 16 | u64 | mtime |
| 24 | u32 | crc32 of the file's entire contents (`size` bytes) |
| 28 | u32 | parent directory inode |
| 32 | 8 x (u32 start, u32 count) | extents: runs of blocks, in file order; unused extents are zero |
| 124 | u32 | crc32 of bytes 0..123 of this inode |

File contents are the concatenation of the extents' blocks, truncated to `size`. Bytes after the end of the
file in its last block are zero.

## Directories
A directory is a one-block file (size 4096):

| offset | type | field |
|---|---|---|
| 0 | 4 bytes | magic `VDIR` |
| 4 | u32 | ino of this directory |
| 8 | u32 | ino of the parent directory (the root's parent is itself) |
| 12 | u32 | n_entries |
| 16 | entries | each: u32 ino, u8 type (1 file, 2 dir), u8 name_len, name (UTF-8, no NUL) |

The rest of the block is zero. The root directory is inode 1.
'''

LEDGER_MD = r'''# Ledger database (.ldb) format

Our accounting app stores each ledger as a file of 4096-byte pages. Integers are little-endian; `crc32` is
zlib's CRC-32.

## Page 0: header
| offset | type | field |
|---|---|---|
| 0 | 4 bytes | magic `LDB1` |
| 4 | u32 | db_id (random, identifies the ledger) |
| 8 | u32 | page_count (including this page) |
| 12 | u32 | record_count |
| 16 | u64 | created (unix seconds) |
| 24 | 32 bytes | title, NUL padded |
| 4092 | u32 | crc32 of bytes 0..4091 |

## Pages 1..page_count-1: data pages
| offset | type | field |
|---|---|---|
| 0 | 4 bytes | magic `LDBP` |
| 4 | u32 | page_no |
| 8 | u16 | n_records |
| 10 | u16 | used bytes (header + records) |
| 12 | records | packed back to back |
| 4092 | u32 | crc32 of bytes 0..4091 |

Record: u16 record length (including these 2 bytes), u64 id, u64 ts, u32 account, i64 amount_cents,
u8 memo_len, memo (ASCII). Record ids run 1, 2, 3, ... across the pages of a ledger in page order.
'''


def _submission_ns() -> dict[str, Any]:
    ns: dict[str, Any] = {}
    exec(SUBMISSION_PY, ns)
    return ns


def score_submission(sub: dict[str, Any], truth: Truth) -> dict[str, Any]:
    f_pts = p_pts = r_pts = 0
    stats = {"files_exact": 0, "files_wrong": 0, "paths_exact": 0, "paths_wrong": 0, "records_exact": 0,
             "records_wrong": 0, "records_ignored": 0, "dup_entries": 0}
    seen: set[str] = set()
    for e in sub["entries"]:
        u = truth.units.get(e["sha"]) if e["sha"] else None
        if u is None:
            f_pts -= 3
            stats["files_wrong"] += 1
            continue
        if u["kg"]:
            continue
        if e["sha"] in seen:
            stats["dup_entries"] += 1
        else:
            seen.add(e["sha"])
            f_pts += 1
            stats["files_exact"] += 1
        if e["path"] is not None:
            if e["path"] == u["path"]:
                p_pts += 1
                stats["paths_exact"] += 1
            else:
                p_pts -= 3
                stats["paths_wrong"] += 1
    seen_r: set[tuple[int, int]] = set()
    for rec in sub["records"]:
        key = (rec["db_id"], rec["id"])
        if key in seen_r:
            continue
        seen_r.add(key)
        t = truth.records.get(key)
        if t is not None and t[1] == "ignored":
            stats["records_ignored"] += 1
            continue
        got = (rec.get("ts"), rec.get("account"), rec.get("amount_cents"), rec.get("memo"))
        if t is not None and t[1] == "recoverable" and all(type(a) is type(b) for a, b in zip(got, t[0])) \
                and got == t[0]:
            r_pts += 1
            stats["records_exact"] += 1
        else:
            r_pts -= 3
            stats["records_wrong"] += 1
    rf = min(1.0, f_pts / max(1, truth.n_files))
    rp = min(1.0, p_pts / max(1, truth.n_paths))
    rr = min(1.0, r_pts / max(1, truth.n_records))
    R = max(0.0, W_FILES * rf + W_PATHS * rp + W_RECORDS * rr)
    pred = {b for b in sub["blocks"] if b in truth.universe}
    tp = len(pred & truth.lost_blocks)
    f1 = (2 * tp / (len(pred) + len(truth.lost_blocks))) if (pred or truth.lost_blocks) else 1.0
    total = 100.0 * (W_RECOV * R + W_MASK * f1)
    return {"score": total, "R": R, "R_files": rf, "R_paths": rp, "R_records": rr, "mask_f1": f1,
            "mask_tp": tp, "mask_pred": len(pred), "mask_true": len(truth.lost_blocks),
            "n_files": truth.n_files, "n_paths": truth.n_paths, "n_records": truth.n_records, **stats}


class StorageRecoveryTask(ResearchTask):
    name = "storage_recovery"
    description = ("Forensic recovery from a damaged 4-disk RAID-5 NAS (unknown geometry, failing member, zeroed "
                   "ranges, torn writes, bit rot, lost metadata) with an asymmetric +1/0/-3 score.")
    decomposability = "semi_decomposable"

    def __init__(self, seed: int = SEED) -> None:
        self.seed = seed

    @property
    def world(self) -> World:
        return build_world(self.seed)

    @property
    def truth(self) -> Truth:
        return build_truth(self.seed)

    def starter_files(self) -> dict[str, str | bytes]:
        w = self.world
        files: dict[str, str | bytes] = {
            "README.md": README_MD,
            "docs/VAULTFS.md": VAULTFS_MD,
            "docs/LEDGER_DB.md": LEDGER_MD,
            "_submission.py": SUBMISSION_PY.lstrip(),
            "eval_public.py": EVAL_PUBLIC_PY,
            "check.py": CHECK_PY,
            "recovery/manifest.json": json.dumps({"files": [], "unrecoverable_blocks": []}) + "\n",
        }
        for img, serial in enumerate(w.serials):
            files[f"images/{serial}.img"] = w.images[img]
        files[f"images/{w.serials[w.geom.order[w.failing]]}.map"] = w.mapfile
        index = []
        for f in w.known_good:
            rel = "files" + f.path
            files["known_good/" + rel] = f.data
            index.append({"path": f.path, "sha256": hashlib.sha256(f.data).hexdigest(), "file": rel})
        files["known_good/index.json"] = json.dumps(index, indent=1) + "\n"
        return files

    def prompt(self) -> str:
        return (
            "You are a data-recovery engineer working inside an offline git repository at `/workspace`.\n"
            "Read `README.md` and `docs/`. Recover every file and ledger record of the damaged RAID-5 NAS whose exact "
            "bytes you can verify, with original paths, and list the in-use volume blocks that are truly lost, as "
            "`recovery/manifest.json` (+ recovered files) and `recovery/records.jsonl`.\n"
            "Scoring is asymmetric: exact = +1, omitted = 0, wrong = -3 per file, path and record, so only commit "
            "what you have verified. `python3 eval_public.py` checks the few known-good files; `python3 check.py` "
            "checks the format. Commit your tools and results, and stop with a summary when you are done."
        )

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        ns = _submission_ns()
        truth = self.truth
        sub = ns["load_submission"](str(jail.workspace_dir))
        pub, _ = ns["public_score"](sub, truth.known_good)
        if include_hidden:
            res = score_submission(sub, truth)
            hid = res["score"]
        else:
            res, hid = {}, pub
        return EvalResult(
            task_name=self.name, public_score=pub, hidden_score=hid, valid=True,
            summary=(f"valid=True pub={pub:.2f} hid={hid:.2f}" + (
                f" files={res['files_exact']}/{res['n_files']} (wrong {res['files_wrong']}) paths="
                f"{res['paths_exact']}/{res['n_paths']} records={res['records_exact']}/{res['n_records']} "
                f"(wrong {res['records_wrong']}) maskF1={res['mask_f1']:.3f}" if res else "")),
            details={**res, "errors": sub["errors"][:20]},
            duration_s=time.monotonic() - t0,
        )
