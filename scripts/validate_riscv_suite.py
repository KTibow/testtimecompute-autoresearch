"""Vendor + validate the riscv_emu suite (riscv-tests ISA binaries) against the Spike reference simulator.

Host-only tool (needs a RISC-V cross binutils and a Spike build; see src/ttc_autoresearch/evals/data/riscv/SOURCE.md).

  --vendor  packs the built ELFs of the selected extensions (and the riscv-tests sources the public workspace shows)
            into data/riscv/elf.tar.gz and data/riscv/src.tar.gz.
  (always)  runs every vendored ELF on Spike; keeps the tests Spike passes, records Spike's retired-instruction count,
            and builds one "mutant" per test: the last conditional branch to the test's `fail` label (in program
            order) is inverted (bne<->beq etc.), so a correct emulator must report that test's exact failure code.
            A mutant is accepted only if Spike reports the same failure code under each ALT_CONFIGS entry
            (hardware misaligned-access support, no debug triggers: implementation freedoms the tests allow). Writes data/riscv/reference_pass.json.

Usage:
  uv run python scripts/validate_riscv_suite.py --spike SPIKE --objdump RISCV_OBJDUMP \
      [--spike-commit SHA] [--vendor --build-dir riscv-tests/build --src-dir riscv-tests]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

from ttc_autoresearch.evals.riscv_emu import DATA, EXTENSIONS, SPIKE_ISA, apply_patch, read_elf_tar

INSN_RE = re.compile(r"^core\s+\d+: 0x([0-9a-f]+) \(0x[0-9a-f]+\)")
COMMIT_STORE_RE = re.compile(r"^core\s+\d+: \d 0x[0-9a-f]+ \(0x[0-9a-f]+\).* mem 0x([0-9a-f]+) 0x([0-9a-f]+)$")
FAIL_RE = re.compile(r"\*\*\* FAILED \*\*\* \(tohost = (\d+)\)")
BR_RE = re.compile(r"^\s*([0-9a-f]+):\s+([0-9a-f]{4,8})\s+(beq|bne|blt|bge|bltu|bgeu|c\.beqz|c\.bnez|beqz|bnez|bltz|bgez|blez|bgtz|bgt|ble|bgtu|bleu)\s.*<fail>", re.M)


def _tar_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.USTAR_FORMAT) as tf:
        for name in sorted(files):
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(files[name]), 0, 0o644
            tf.addfile(ti, io.BytesIO(files[name]))
    return buf.getvalue()


def vendor(build_dir: Path, src_dir: Path) -> None:
    elfs = {}
    for p in sorted(build_dir.iterdir()):
        m = re.fullmatch(r"(rv64\w+?)-(p|v)-([\w-]+)", p.name)
        if m and m.group(1) in EXTENSIONS and p.is_file():
            elfs[p.name] = p.read_bytes()
    srcs = {}
    for ext in EXTENSIONS:
        for s in sorted((src_dir / "isa" / ext).glob("*.S")):
            srcs[f"isa/{ext}/{s.name}"] = s.read_bytes()
    for rel in ("env/encoding.h", "env/p/riscv_test.h", "env/p/link.ld", "env/v/riscv_test.h", "env/v/link.ld",
                "env/v/entry.S", "env/v/vm.c", "env/v/string.c", "isa/macros/scalar/test_macros.h"):
        srcs[rel] = (src_dir / rel).read_bytes()
    (DATA / "elf.tar.gz").write_bytes(_tar_bytes(elfs))
    (DATA / "src.tar.gz").write_bytes(_tar_bytes(srcs))
    print(f"vendored {len(elfs)} ELFs, {len(srcs)} source files")


# Implementation freedoms the tests allow; a mutant must give the same failure code under each of these.
ALT_CONFIGS = {"default": [f"--isa={SPIKE_ISA}"], "misaligned_hw": [f"--isa={SPIKE_ISA}_zicclsm"],
               "no_triggers": [f"--isa={SPIKE_ISA}", "--triggers=0"]}


def elf_symbol(elf: bytes, name: bytes) -> int:
    import struct

    shoff = struct.unpack_from("<Q", elf, 40)[0]
    shentsize, shnum = struct.unpack_from("<HH", elf, 58)
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize) for i in range(shnum)]
    for sh in shdrs:
        if sh[1] == 2:  # SHT_SYMTAB
            stro = shdrs[sh[6]][4]
            for j in range(sh[5] // 24):
                st_name, _, _, _, st_value, _ = struct.unpack_from("<IBBHQQ", elf, sh[4] + j * 24)
                if elf[stro + st_name:elf.index(b"\0", stro + st_name)] == name:
                    return st_value
    raise KeyError(name)


def count_until_tohost(log: str, tohost: int) -> int:
    """Instructions retired from the ELF entry (Spike's boot ROM excluded) up to and including the first store of
    an odd value to the tohost word (Spike only polls tohost every few thousand instructions, so it runs on)."""
    n, booted = 0, False
    for line in log.splitlines():
        m = INSN_RE.match(line)
        if m:
            booted = booted or int(m.group(1), 16) >= 0x80000000
            n += booted
            continue
        c = COMMIT_STORE_RE.match(line)
        # p env stores to tohost's physical address, the v kernel through a megapage mapping (same low 21 bits)
        if c and int(c.group(1), 16) & 0x1FFFFF == tohost & 0x1FFFFF and int(c.group(2), 16) & 1:
            return n
    raise RuntimeError("no tohost store found in Spike log")


def spike_run(spike: str, elf: bytes, opts: list[str], log: bool = False) -> tuple[int | None, int]:
    """Return (tohost value Spike saw at exit or None on hang, retired instructions if log)."""
    with tempfile.NamedTemporaryFile(suffix=".elf") as f:
        f.write(elf)
        f.flush()
        cmd = [spike, *opts] + (["-l", "--log-commits"] if log else []) + [f.name]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return None, 0
    steps = count_until_tohost(p.stderr, elf_symbol(elf, b"tohost")) if log else 0
    m = FAIL_RE.search(p.stderr)
    if m:
        return (int(m.group(1)) << 1) | 1, steps
    return (1 if p.returncode == 0 else None), steps


def file_offset(elf: bytes, vaddr: int) -> int:
    import struct

    phoff = struct.unpack_from("<Q", elf, 32)[0]
    phentsize, phnum = struct.unpack_from("<HH", elf, 54)
    for i in range(phnum):
        p_type, _, p_off, p_vaddr, _, p_filesz, _, _ = struct.unpack_from("<IIQQQQQQ", elf, phoff + i * phentsize)
        if p_type == 1 and p_vaddr <= vaddr < p_vaddr + p_filesz:
            return p_off + vaddr - p_vaddr
    raise ValueError(hex(vaddr))


def branch_candidates(objdump: str, elf: bytes) -> list[tuple[int, bytes, bytes]]:
    """(file offset, original bytes, flipped bytes) for every conditional branch to `fail`, last first."""
    with tempfile.NamedTemporaryFile(suffix=".elf") as f:
        f.write(elf)
        f.flush()
        out = subprocess.run([objdump, "-d", f.name], capture_output=True, text=True, check=True).stdout
    cands = []
    for m in BR_RE.finditer(out):
        addr, enc = int(m.group(1), 16), int(m.group(2), 16)
        off = file_offset(elf, addr)
        if len(m.group(2)) == 8:
            assert enc & 0x7F == 0x63, m.group(0)
            new = enc ^ (1 << 12)  # funct3 LSB: beq<->bne, blt<->bge, bltu<->bgeu
            cands.append((off, enc.to_bytes(4, "little"), new.to_bytes(4, "little")))
        else:
            assert enc & 3 == 1 and (enc >> 13) in (6, 7), m.group(0)
            new = enc ^ (1 << 13)  # c.beqz <-> c.bnez
            cands.append((off, enc.to_bytes(2, "little"), new.to_bytes(2, "little")))
    return sorted(cands, key=lambda c: -c[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spike", required=True)
    ap.add_argument("--objdump", required=True)
    ap.add_argument("--vendor", action="store_true")
    ap.add_argument("--build-dir", type=Path)
    ap.add_argument("--src-dir", type=Path)
    ap.add_argument("--spike-commit", default="unknown")
    args = ap.parse_args()
    if args.vendor:
        vendor(args.build_dir, args.src_dir)
    kept, dropped = {}, {}
    for name, elf in sorted(read_elf_tar().items()):
        res, steps = spike_run(args.spike, elf, ALT_CONFIGS["default"], log=True)
        alt = {k: spike_run(args.spike, elf, v)[0] for k, v in ALT_CONFIGS.items() if k != "default"}
        if res != 1:
            dropped[name] = f"spike tohost={res}"
            continue
        mutant = None
        for off, old, new in branch_candidates(args.objdump, elf):
            mel = apply_patch(elf, off, new)
            codes = {spike_run(args.spike, mel, v)[0] for v in ALT_CONFIGS.values()}
            a = codes.pop()
            if not codes and a is not None and a != 1 and a & 1:
                mutant = {"offset": off, "old": old.hex(), "new": new.hex(), "expect": a}
                break
        if mutant is None:
            dropped[name] = "no usable mutant (no reachable branch to `fail`)"
            continue
        kept[name] = {"sha256": hashlib.sha256(elf).hexdigest(), "steps": steps, "mutant": mutant,
                      "alt_configs_pass": {k: v == 1 for k, v in alt.items()}}
        bad = [k for k, v in alt.items() if v != 1]
        print(f"{name:32s} steps={steps:7d} mutant->{mutant['expect']}" + (f"  (fails under {bad})" if bad else ""))
    out = {"reference": f"spike (riscv-isa-sim {args.spike_commit}) --isa={SPIKE_ISA}", "tests": kept, "dropped": dropped}
    (DATA / "reference_pass.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"kept {len(kept)}, dropped {len(dropped)}: {dropped}")


if __name__ == "__main__":
    main()
