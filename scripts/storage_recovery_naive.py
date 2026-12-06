"""Naive baseline for storage_recovery (what a quick agent does in ~15 minutes): carve each member image on its
own for self-validating formats (gzip, PNG, ZIP, ledger) at 4 KiB-aligned offsets, keep only carves whose internal
checksums verify, no RAID assembly, no paths, no records, no lost-block list. Usage: python3 naive.py [/workspace]
"""

import glob
import json
import os
import struct
import sys
import zlib

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/workspace"
BS = 4096
out_dir = os.path.join(ROOT, "recovery", "files")
os.makedirs(out_dir, exist_ok=True)
entries, seen = [], set()


def keep(data, tag):
    if data in seen:
        return
    seen.add(data)
    rel = f"files/carved_{len(entries):04d}_{tag}"
    open(os.path.join(ROOT, "recovery", rel), "wb").write(data)
    entries.append({"file": rel, "path": None})


for p in sorted(glob.glob(os.path.join(ROOT, "images", "*.img"))):
    im = open(p, "rb").read()
    for off in range(0, len(im) - BS, BS):
        h = im[off:off + 8]
        if h[:3] == b"\x1f\x8b\x08":
            d = zlib.decompressobj(31)
            try:
                d.decompress(im[off:off + 400000])
                if d.eof:
                    keep(im[off:off + 400000][:400000 - len(d.unused_data)] if len(im) - off >= 400000 else
                         im[off:len(im) - len(d.unused_data)], "gz")
            except zlib.error:
                pass
        elif h == b"\x89PNG\r\n\x1a\n":
            pos, ok = off + 8, True
            while True:
                ln = int.from_bytes(im[pos:pos + 4], "big")
                typ = im[pos + 4:pos + 8]
                if ln > 1 << 22 or not typ.isalpha() or zlib.crc32(im[pos + 4:pos + 8 + ln]) != \
                        int.from_bytes(im[pos + 8 + ln:pos + 12 + ln], "big"):
                    ok = False
                    break
                pos += 12 + ln
                if typ == b"IEND":
                    break
            if ok:
                keep(im[off:pos], "png")
        elif h[:4] == b"PK\x03\x04":
            pos, ok = off, True
            try:
                while im[pos:pos + 4] == b"PK\x03\x04":
                    (_, _, meth, _, _, c, csz, usz, nl, xl) = struct.unpack_from("<HHHHHIIIHH", im, pos + 4)
                    body = im[pos + 30 + nl + xl:pos + 30 + nl + xl + csz]
                    raw = zlib.decompress(body, -15) if meth == 8 else body
                    ok &= zlib.crc32(raw) == c
                    pos += 30 + nl + xl + csz
                e = im.find(b"PK\x05\x06", pos, pos + 65536)
                if ok and e >= 0:
                    keep(im[off:e + 22 + struct.unpack_from("<H", im, e + 20)[0]], "zip")
            except (zlib.error, struct.error):
                pass
        elif h[:4] == b"LDB1":
            n = struct.unpack_from("<I", im, off + 8)[0]
            pages = [im[off + k * BS:off + (k + 1) * BS] for k in range(min(n, 64))]
            if len(pages) == n and all(len(pg) == BS and zlib.crc32(pg[:4092]) == struct.unpack_from("<I", pg, 4092)[0]
                                       for pg in pages):
                keep(b"".join(pages), "ldb")

json.dump({"files": entries, "unrecoverable_blocks": []}, open(os.path.join(ROOT, "recovery", "manifest.json"), "w"))
print(json.dumps({"carved": len(entries)}))
