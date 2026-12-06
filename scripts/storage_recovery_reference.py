"""Reference recovery for the storage_recovery task, written the way an agent would: it only reads the workspace
(images/, the ddrescue mapfile, docs) and writes recovery/. Run inside the jail: python3 reference.py [/workspace]

Pipeline: find the VaultFS superblock -> search RAID-5 geometry (chunk, layout, member order) by inode/file CRC
consistency -> assemble rows with erasure handling (unreadable member, zeroed blocks; >= 2 erasures = lost) ->
parse the filesystem -> verify every file by its inode CRC and repair torn writes / bit flips (parity hints, then
CRC32 syndrome search) -> carve orphans (ledger, zip, gzip and PNG with fragment reassembly + gzip bit-flip search,
then NUL-terminated text runs) -> salvage records of damaged ledgers -> manifest + unrecoverable blocks.

`--guess` produces the "confident guesser" baseline instead: same assembly, but no verification or repair, every
inode's bytes are emitted, every page's records are emitted, no lost-block list.
"""

from __future__ import annotations

import glob
import itertools
import json
import os
import re
import struct
import sys
import time
import zlib

import numpy as np

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", file=sys.stderr, flush=True)

BS = 4096
N = 4
LAYOUTS = ("left-asymmetric", "left-symmetric", "right-asymmetric", "right-symmetric")
ROOT = next((a for a in sys.argv[1:] if not a.startswith("--")), "/workspace")
GUESS = "--guess" in sys.argv


def parity_disk(layout, stripe):
    return N - 1 - (stripe % N) if layout.startswith("left") else stripe % N


def data_disk(layout, stripe, i):
    p = parity_disk(layout, stripe)
    if layout.endswith("-symmetric"):
        return (p + 1 + i) % N
    return i if i < p else i + 1


def crc(b):
    return zlib.crc32(b) & 0xFFFFFFFF


# ---------------------------------------------------------------- load images + mapfile
paths = sorted(glob.glob(os.path.join(ROOT, "images", "*.img")))
imgs = [np.fromfile(p, dtype=np.uint8) for p in paths]
serials = [os.path.basename(p)[:-4] for p in paths]
bad: dict[int, list[tuple[int, int]]] = {}
for mp in glob.glob(os.path.join(ROOT, "images", "*.map")):
    idx = serials.index(os.path.basename(mp)[:-4])
    for line in open(mp):
        parts = line.split()
        if len(parts) == 3 and not line.startswith("#") and parts[2] in "-*/?":
            if parts[0].startswith("0x") and parts[1].startswith("0x"):
                bad.setdefault(idx, []).append((int(parts[0], 16), int(parts[0], 16) + int(parts[1], 16)))
failing_img = next(iter(bad)) if bad else None


def img_unreadable(img, off):
    return any(a < off + BS and off < b for a, b in bad.get(img, []))


# ---------------------------------------------------------------- superblock
sbs = []
for i, im in enumerate(imgs):
    for off in range(0, len(im) - BS + 1, BS):
        if im[off] == 0x56 and bytes(im[off:off + 8]) == b"VAULTFS\x00":
            blk = bytes(im[off:off + BS])
            if crc(blk[:4092]) == struct.unpack_from("<I", blk, 4092)[0]:
                sbs.append((i, off, blk))
sb = sbs[0][2]
(_, _, total_blocks, bitmap_start, bitmap_blocks, itable_start, itable_blocks, slots, root_ino, data_start,
 _) = struct.unpack_from("<IIIIIIIIIIQ", sb, 8)
V = total_blocks


class Geo:
    def __init__(self, cb, layout, order, doff):
        self.cb, self.layout, self.order, self.doff = cb, layout, order, doff

    def locate(self, vb):
        stripe, rem = divmod(vb, self.cb * (N - 1))
        di, off = divmod(rem, self.cb)
        return data_disk(self.layout, stripe, di), stripe * self.cb + off

    def row_members(self, row):
        stripe, off = divmod(row, self.cb)
        p = parity_disk(self.layout, stripe)
        vbs = [None] * N
        for i in range(N - 1):
            vbs[data_disk(self.layout, stripe, i)] = stripe * self.cb * (N - 1) + i * self.cb + off
        return p, vbs

    def raw(self, vb):
        m, row = self.locate(vb)
        im = imgs[self.order[m]]
        o = self.doff + row * BS
        return bytes(im[o:o + BS]) if o + BS <= len(im) else bytes(BS)


def score_geo(g):
    """Count valid inode CRCs whose extents look sane plus file CRCs that verify on raw (unrepaired) reads."""
    it = b"".join(g.raw(itable_start + i) for i in range(itable_blocks))
    sc = 0
    checked = 0
    for n in range(itable_blocks * 32):
        ino = it[n * 128:(n + 1) * 128]
        if crc(ino[:124]) != struct.unpack_from("<I", ino, 124)[0] or not any(ino):
            continue
        sc += 1
        typ, ne, _, size, _, fcrc, _ = struct.unpack_from("<HHIQQII", ino, 0)
        if checked >= 60 or size > 200000:
            continue
        checked += 1
        ext = [struct.unpack_from("<II", ino, 32 + 8 * k) for k in range(ne)]
        data = b"".join(g.raw(s + j) for s, c in ext for j in range(c))[:size]
        sc += 3 * (crc(data) == fcrc)
    return sc


best = None
for (img0, off0, _) in sbs:
    for cbk in (1, 2, 4, 8, 16, 32, 64):
        for layout in LAYOUTS:
            first = data_disk(layout, 0, 0)
            others = [i for i in range(N) if i != img0]
            for perm in itertools.permutations(others):
                order = list(perm)
                order.insert(first, img0)
                g = Geo(cbk, layout, order, off0)
                s = score_geo(g)
                if best is None or s > best[0]:
                    best = (s, g)
geo = best[1]
print(f"geometry: chunk={geo.cb * 4}K layout={geo.layout} order={[serials[i] for i in geo.order]} "
      f"offset={geo.doff} score={best[0]}", file=sys.stderr)
nrows = V // (N - 1)
failing = geo.order.index(failing_img) if failing_img is not None else None

log("geometry done")
# ---------------------------------------------------------------- row assembly
M = np.zeros((N, nrows, BS), dtype=np.uint8)
for m in range(N):
    im = imgs[geo.order[m]]
    seg = im[geo.doff:geo.doff + nrows * BS]
    M[m, :len(seg) // BS] = seg[:len(seg) // BS * BS].reshape(-1, BS)
unread = np.zeros(nrows, dtype=bool)
if failing is not None:
    for row in range(nrows):
        unread[row] = img_unreadable(geo.order[failing], geo.doff + row * BS)
vol = np.zeros((V, BS), dtype=np.uint8)
row_of = {}
for row in range(nrows):
    p, vbs = geo.row_members(row)
    for m in range(N):
        if vbs[m] is not None:
            vol[vbs[m]] = M[m, row]
            row_of[vbs[m]] = (row, m)


def assemble(alloc):
    """Fill vol from member rows. Returns (lost volume blocks, mismatch rows {row: xor})."""
    lost, mismatch = set(), {}
    for row in range(nrows):
        p, vbs = geo.row_members(row)
        B = M[:, row]
        zero = [not B[m].any() for m in range(N)]
        anydata = any(v is not None and alloc(v) for v in vbs)
        if unread[row]:
            er = {failing}
            for m in range(N):
                if m != failing and zero[m] and ((m == p and anydata) or (vbs[m] is not None and alloc(vbs[m]))):
                    er.add(m)
            if len(er) == 1:
                if vbs[failing] is not None:
                    vol[vbs[failing]] = np.bitwise_xor.reduce(np.delete(B, failing, axis=0), axis=0)
            else:
                for m in er:
                    if vbs[m] is not None and alloc(vbs[m]):
                        lost.add(vbs[m])
                    if vbs[m] is not None:
                        vol[vbs[m]] = 0
            continue
        x = np.bitwise_xor.reduce(B, axis=0)
        if not x.any():
            continue
        zs = [m for m in range(N) if zero[m] and (m == p or (vbs[m] is not None and alloc(vbs[m])))]
        if len(zs) == 1:
            if vbs[zs[0]] is not None:
                vol[vbs[zs[0]]] = x
        else:
            mismatch[row] = x
    return lost, mismatch


if GUESS:
    lost, mismatch = set(), {}
    for row in range(nrows):  # naive degraded read: rebuild the failing member from parity where unreadable
        p, vbs = geo.row_members(row)
        if unread[row] and vbs[failing] is not None:
            vol[vbs[failing]] = np.bitwise_xor.reduce(np.delete(M[:, row], failing, axis=0), axis=0)
else:
    assemble(lambda vb: True)  # pass 1 (bitmap is never in a doubly-erased row in practice; re-done below)
bm = np.unpackbits(np.frombuffer(vol[bitmap_start].tobytes(), dtype=np.uint8), bitorder="little")[:V]


def allocated(vb):
    return bool(bm[vb])


if not GUESS:
    vol[:] = 0
    for row in range(nrows):
        p, vbs = geo.row_members(row)
        for m in range(N):
            if vbs[m] is not None:
                vol[vbs[m]] = M[m, row]
    lost, mismatch = assemble(allocated)


def blk(vb):
    return vol[vb].tobytes()


log("assembly done")
# ---------------------------------------------------------------- filesystem
inodes = {}
itab = b"".join(blk(itable_start + i) for i in range(itable_blocks))
for n in range(itable_blocks * 32):
    raw = itab[n * 128:(n + 1) * 128]
    if not any(raw):
        continue
    if crc(raw[:124]) != struct.unpack_from("<I", raw, 124)[0] and not GUESS:
        continue
    typ, ne, ino, size, mtime, fcrc, parent = struct.unpack_from("<HHIQQII", raw, 0)
    if typ not in (1, 2) or ne > 8 or size > 1 << 30:
        continue
    ext = [struct.unpack_from("<II", raw, 32 + 8 * k) for k in range(ne)]
    if any(s + c > V for s, c in ext):
        continue
    inodes[n + 1] = {"type": typ, "size": size, "crc": fcrc, "parent": parent, "ext": ext}


def fblocks(ino):
    return [s + j for s, c in inodes[ino]["ext"] for j in range(c)]


names = {}  # child ino -> (parent ino, name)
dir_blocks = set()


def parse_dir(b):
    if b[:4] != b"VDIR":
        return None
    me, par, n = struct.unpack_from("<III", b, 4)
    p, ents = 16, []
    for _ in range(n):
        if p + 6 > BS:
            return None
        cino, typ, ln = struct.unpack_from("<IBB", b, p)
        ents.append((cino, typ, b[p + 6:p + 6 + ln].decode("utf-8", "replace")))
        p += 6 + ln
    return me, par, ents


for ino, nd in inodes.items():
    if nd["type"] == 2:
        b = blk(fblocks(ino)[0])
        if crc(b) == nd["crc"] or GUESS:
            dir_blocks.add(fblocks(ino)[0])
            d = parse_dir(b)
            if d:
                for cino, _, name in d[2]:
                    names[cino] = (ino, name)


def path_of(ino):
    parts = []
    seen = 0
    while ino != 1:
        if ino not in names or seen > 64:
            return None
        ino, name = names[ino][0], names[ino][1]
        parts.append(name)
        seen += 1
    return "/" + "/".join(reversed(parts))


# ---------------------------------------------------------------- CRC32 single-bit syndrome search
_T = [0] * 256
for i in range(256):
    c = i
    for _ in range(8):
        c = (c >> 1) ^ 0xEDB88320 if c & 1 else c >> 1
    _T[i] = c


def fix_single_bit(data, want):
    """Find the unique bit whose flip makes crc32(data) == want (CRC is affine in the message bits)."""
    s = crc(data) ^ want
    if s == 0:
        return data
    n = len(data)
    for bit in range(8):
        reg = _T[1 << bit]  # error in the last byte
        for j in range(n - 1, -1, -1):
            if reg == s:
                out = bytearray(data)
                out[j] ^= 1 << bit
                if crc(bytes(out)) == want:
                    return bytes(out)
            reg = _T[reg & 0xFF] ^ (reg >> 8)
    return None


def read_file(ino):
    nd = inodes[ino]
    return b"".join(blk(b) for b in fblocks(ino))[:nd["size"]]


recovered = {}  # ino -> bytes
unrecoverable_inos = set()
for ino, nd in inodes.items():
    if nd["type"] != 1:
        continue
    bl = fblocks(ino)
    data = read_file(ino)
    if GUESS:
        recovered[ino] = data
        continue
    if any(b in lost for b in bl):
        unrecoverable_inos.add(ino)
        continue
    if crc(data) == nd["crc"]:
        recovered[ino] = data
        continue
    fixed = None
    # torn writes / visible flips: try the parity-implied alternative for each block in a mismatched row
    for b in bl:
        row, m = row_of[b]
        if row not in mismatch:
            continue
        x = mismatch[row]
        alts = [np.bitwise_xor(vol[b], x)]  # = XOR of the other members (stale data) / single flipped bit
        for alt in alts:
            save = vol[b].copy()
            vol[b] = alt
            cand = read_file(ino)
            if crc(cand) == nd["crc"]:
                fixed = cand
                del mismatch[row]
                break
            vol[b] = save
        if fixed:
            break
    if fixed is None:
        fixed = fix_single_bit(data, nd["crc"])
        if fixed is not None:  # write the correction back into the volume
            pos = next(i for i in range(len(data)) if data[i] != fixed[i])
            b = bl[pos // BS]
            vol[b, pos % BS] = fixed[pos]
    if fixed is not None:
        recovered[ino] = fixed
    else:
        unrecoverable_inos.add(ino)

log("files verified")
# ---------------------------------------------------------------- orphans
meta = {0, V - 1} | set(range(bitmap_start, bitmap_start + bitmap_blocks)) | \
       set(range(itable_start, itable_start + itable_blocks)) | dir_blocks
referenced = set()
for ino in inodes:
    referenced.update(fblocks(ino))
orphan = sorted(b for b in range(V) if allocated(b) and b not in meta and b not in referenced and b not in lost)
ofree = set(orphan)
carved = []  # (bytes, start block)


_texty_cache = {}


def texty_blk(b):
    if b not in _texty_cache:
        _texty_cache[b] = is_texty(blk(b))
    return _texty_cache[b]


def is_texty(b):
    t = b.rstrip(b"\x00")
    if not t:
        return False
    if b"\x00" in t:
        return False
    return all(32 <= c < 127 or c in (9, 10, 13) for c in t)


def binary_pool():
    return [b for b in sorted(ofree) if not texty_blk(b)]


def candidates(seq):
    nxt = seq[-1] + 1
    out = [nxt] if nxt in ofree and nxt not in seq else []
    return out + [c for c in binary_pool() if c not in seq and c != nxt and not looks_like_start(blk(c))]


def looks_like_start(b):
    return b[:3] == b"\x1f\x8b\x08" or b[:8] == b"\x89PNG\r\n\x1a\n" or b[:4] in (b"PK\x03\x04", b"LDB1", b"LDBP")


def claim(seq, data):
    for b in seq:
        ofree.discard(b)
    carved.append((data, seq[0]))


if not GUESS:
    # ledgers (contiguous, self-describing)
    for b in list(orphan):
        h = blk(b)
        if b in ofree and h[:4] == b"LDB1" and crc(h[:4092]) == struct.unpack_from("<I", h, 4092)[0]:
            npg = struct.unpack_from("<I", h, 8)[0]
            seq = list(range(b, b + npg))
            ok = all(s in ofree for s in seq[1:]) and all(
                blk(s)[:4] == b"LDBP" and struct.unpack_from("<I", blk(s), 4)[0] == k and
                crc(blk(s)[:4092]) == struct.unpack_from("<I", blk(s), 4092)[0] for k, s in enumerate(seq[1:], 1))
            if ok:
                claim(seq, b"".join(blk(s) for s in seq))
    log("ledgers carved")
    # zip (contiguous): walk local headers, central directory, EOCD; verify every member CRC
    for b in list(orphan):
        if b not in ofree or blk(b)[:4] != b"PK\x03\x04":
            continue
        run = [b]
        while run[-1] + 1 in ofree:
            run.append(run[-1] + 1)
        data = b"".join(blk(s) for s in run)
        try:
            p, ok = 0, True
            while data[p:p + 4] == b"PK\x03\x04":
                (_, flag, meth, _, _, ccrc, csz, usz, nl, xl) = struct.unpack_from("<HHHHHIIIHH", data, p + 4)
                body = data[p + 30 + nl + xl:p + 30 + nl + xl + csz]
                raw = zlib.decompress(body, -15) if meth == 8 else body
                ok &= crc(raw) == ccrc and len(raw) == usz
                p += 30 + nl + xl + csz
            e = data.find(b"PK\x05\x06", p)
            if ok and e >= 0:
                end = e + 22 + struct.unpack_from("<H", data, e + 20)[0]
                nb = (end + BS - 1) // BS
                if not any(data[end:nb * BS]):
                    claim(run[:nb], data[:end])
        except (zlib.error, struct.error):
            pass

    log("zips carved")
    # gzip with fragment reassembly (DFS over continuation blocks, output must stay printable), then bit flips
    budget = [0]

    # Inflating the wrong block with the current Huffman tables still yields printable junk, so continuations
    # are pruned on the content structure (every gzip here holds syslog-style lines, see known_good/); the
    # final arbiter is the gzip trailer (CRC32 + ISIZE), which zlib verifies at end of stream.
    LOGRE = re.compile(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z \S+ \S+\[\d+\]: [A-Z]+ [ -~]* id=[0-9a-f]{6}")

    def plausible(tail, out):
        lines = (tail + out).split(b"\n")
        return all(LOGRE.fullmatch(ln) for ln in lines[:-1]), lines[-1]

    def gz_dfs(seq, d, tail, depth=0):
        budget[0] -= 1
        if depth > 64 or budget[0] < 0:
            return None
        for c in candidates(seq) if seq else []:
            d2 = d.copy()
            try:
                out = d2.decompress(blk(c))
            except zlib.error:
                continue
            ok, tail2 = plausible(tail, out)
            if not ok:
                continue
            if d2.eof:
                if not any(d2.unused_data) and not tail2:
                    return seq + [c]
                continue
            r = gz_dfs(seq + [c], d2, tail2, depth + 1)
            if r:
                return r
        return None

    def gz_try(seq0):
        d = zlib.decompressobj(31)
        try:
            out = d.decompress(blk(seq0[0]))
        except zlib.error:
            return None
        if d.eof:
            return seq0 if not any(d.unused_data) else None
        ok, tail = plausible(b"", out)
        return gz_dfs(seq0, d, tail) if ok else None

    def gz_bytes(seq):
        data = b"".join(blk(s) for s in seq)
        d = zlib.decompressobj(31)
        d.decompress(data)
        return data[:len(data) - len(d.unused_data)]

    for b in list(orphan):
        if b not in ofree or blk(b)[:3] != b"\x1f\x8b\x08":
            continue
        budget[0] = 3000
        seq = gz_try([b])
        log(f"gzip head {b}: {seq} nodes={3000 - budget[0]}")
        if seq:
            claim(seq, gz_bytes(seq))
    log("gzip dfs done")
    # remaining gzip heads: contiguous run with a single flipped bit (brute force, verified by CRC32 + ISIZE)
    for b in list(orphan):
        if b not in ofree or blk(b)[:3] != b"\x1f\x8b\x08":
            continue
        run = [b]
        while run[-1] + 1 in ofree and not looks_like_start(blk(run[-1] + 1)) and not is_texty(blk(run[-1] + 1)):
            run.append(run[-1] + 1)
        data = bytearray(b"".join(blk(s) for s in run))
        d = zlib.decompressobj(31)
        limit = len(data)
        try:  # find where the damaged stream breaks (the flip is before that point)
            for k in range(0, len(data), 512):
                d.decompress(bytes(data[k:k + 512]))
                if d.eof:
                    break
        except zlib.error:
            limit = min(len(data), k + 512)
        found = None
        for pos in range(10, limit):
            for bit in range(8):
                data[pos] ^= 1 << bit
                try:
                    d2 = zlib.decompressobj(31)
                    out = d2.decompress(bytes(data))
                    if d2.eof and not any(d2.unused_data[:BS]):
                        found = bytes(data[:len(data) - len(d2.unused_data)])
                except zlib.error:
                    pass
                data[pos] ^= 1 << bit
                if found:
                    break
            if found:
                break
        if found:
            nb = (len(found) + BS - 1) // BS
            if not any(b"".join(blk(s) for s in run[:nb])[len(found):]):  # slack after the trailer is zero
                claim(run[:nb], found)

    log("gzip flips done")
    # PNG with fragment reassembly: walk chunks, every chunk CRC must match
    def png_dfs(seq, pos, depth=0):
        data = b"".join(blk(s) for s in seq)
        while True:
            if pos + 8 > len(data):
                break
            ln = int.from_bytes(data[pos:pos + 4], "big")
            typ = data[pos + 4:pos + 8]
            if ln > 1 << 22 or not typ.isalpha():
                return None
            end = pos + 12 + ln
            if end > len(data):
                break
            if crc(data[pos + 4:end - 4]) != int.from_bytes(data[end - 4:end], "big"):
                return None
            pos = end
            if typ == b"IEND":
                return (seq, data[:end]) if not any(data[end:]) and len(seq) == (end + BS - 1) // BS else None
        if depth > 64:
            return None
        for c in candidates(seq):
            r = png_dfs(seq + [c], pos, depth + 1)
            if r:
                return r
        return None

    for b in list(orphan):
        if b in ofree and blk(b)[:8] == b"\x89PNG\r\n\x1a\n":
            r = png_dfs([b], 8)
            if r:
                claim(r[0], r[1])

    log("png done")
    # text runs: consecutive orphan text blocks, a file ends in the block that has NUL slack
    cur = []
    for b in sorted(ofree):
        t = blk(b)
        if not is_texty(t) or (cur and b != cur[-1] + 1):
            cur = []
            if not is_texty(t):
                continue
        cur.append(b)
        if t[-1] == 0:
            data = b"".join(blk(s) for s in cur).rstrip(b"\x00")
            claim(list(cur), data)
            cur = []
else:
    # guesser: every allocated unreferenced run is "a file"
    cur = []
    for b in orphan:
        if cur and b != cur[-1] + 1:
            carved.append((b"".join(blk(s) for s in cur).rstrip(b"\x00"), cur[0]))
            cur = []
        cur.append(b)
    if cur:
        carved.append((b"".join(blk(s) for s in cur).rstrip(b"\x00"), cur[0]))

log("carving done")
# ---------------------------------------------------------------- ledger records of damaged ledgers
records = []
for ino, nd in inodes.items():
    if nd["type"] != 1 or (ino in recovered and not GUESS):
        continue
    bl = fblocks(ino)
    h = blk(bl[0])
    if h[:4] != b"LDB1" or (crc(h[:4092]) != struct.unpack_from("<I", h, 4092)[0] and not GUESS):
        continue
    db_id = struct.unpack_from("<I", h, 4)[0]
    for pno, b in enumerate(bl[1:], 1):
        pg = blk(b)
        if not GUESS and (b in lost or crc(pg[:4092]) != struct.unpack_from("<I", pg, 4092)[0]):
            continue
        try:
            n, _ = struct.unpack_from("<HH", pg, 8)
            p = 12
            for _ in range(n):
                ln = struct.unpack_from("<H", pg, p)[0]
                rid, ts, acct, amt, ml = struct.unpack_from("<QQIqB", pg, p + 2)
                records.append({"db_id": db_id, "id": rid, "ts": ts, "account": acct, "amount_cents": amt,
                                "memo": pg[p + 31:p + 31 + ml].decode("ascii", "replace")})
                p += max(ln, 2)
        except struct.error:
            pass
# ---------------------------------------------------------------- write deliverables
out = os.path.join(ROOT, "recovery")
os.makedirs(os.path.join(out, "files"), exist_ok=True)
entries = []
for ino, data in sorted(recovered.items()):
    p = path_of(ino)
    rel = f"files/ino_{ino:05d}.bin"
    open(os.path.join(out, rel), "wb").write(data)
    entries.append({"file": rel, "path": p})
for data, start in carved:
    rel = f"files/orphan_{start:06d}.bin"
    open(os.path.join(out, rel), "wb").write(data)
    entries.append({"file": rel, "path": None})
lost_list = sorted(lost) if not GUESS else []
json.dump({"files": entries, "unrecoverable_blocks": lost_list}, open(os.path.join(out, "manifest.json"), "w"))
with open(os.path.join(out, "records.jsonl"), "w") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")
print(json.dumps({"files": len(recovered), "carved": len(carved), "unrecoverable_inodes": len(unrecoverable_inos),
                  "lost_blocks": len(lost_list), "records": len(records), "orphan_left": len(ofree)}))
