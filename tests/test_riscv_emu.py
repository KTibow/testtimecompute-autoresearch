"""End-to-end validity tests for the riscv_emu grader (runs in the real bwrap jail)."""

from __future__ import annotations

import hashlib
import json

import pytest

from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail


def _table(tests) -> dict[str, int]:
    t = {hashlib.sha256(x["elf"]).hexdigest(): 1 for x in tests}
    t.update({hashlib.sha256(x["mutant_elf"]).hexdigest(): x["expect"] for x in tests})
    return t


def _oracle_module(tests, extra: str = "") -> str:
    return (
        "import hashlib, json, os, time\n"
        f"_T = json.loads({json.dumps(json.dumps(_table(tests)))})\n"
        "def run(elf, max_steps):\n"
        "    h = hashlib.sha256(elf).hexdigest()\n"
        + extra +
        "    return _T.get(h)\n"
    )


# A small, independently written RV64IM emulator (M/U mode, ecall/mret, flat CSRs, no MMU/FP/C/A). It is a genuine
# emulator, so it checks the whole pipeline (ELF loading, tohost, mutant codes, limits) on the tests it can run.
MINI_EMU = r'''
import struct
M64 = (1 << 64) - 1
def sx(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v
def run(elf, max_steps):
    e_entry, e_phoff, e_shoff = struct.unpack_from("<QQQ", elf, 24)
    e_phentsize, e_phnum, e_shentsize, e_shnum, _ = struct.unpack_from("<HHHHH", elf, 54)
    base = 0x80000000
    ram = bytearray(4 << 20)
    for i in range(e_phnum):
        p_type, _, p_off, _, p_paddr, p_filesz, _, _ = struct.unpack_from("<IIQQQQQQ", elf, e_phoff + i * e_phentsize)
        if p_type == 1:
            ram[p_paddr - base:p_paddr - base + p_filesz] = elf[p_off:p_off + p_filesz]
    tohost = None
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", elf, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    for sh in shdrs:
        if sh[1] == 2:
            stro = shdrs[sh[6]][4]
            for j in range(sh[5] // 24):
                st_name, _, _, _, st_value, _ = struct.unpack_from("<IBBHQQ", elf, sh[4] + j * 24)
                if elf[stro + st_name:elf.index(b"\0", stro + st_name)] == b"tohost":
                    tohost = st_value
    x = [0] * 32
    pc, csr, priv = e_entry, {}, 3
    def ld(a, n):
        return int.from_bytes(ram[a - base:a - base + n], "little")
    for _ in range(max_steps):
        inst = ld(pc, 4)
        op, rd, f3 = inst & 0x7F, (inst >> 7) & 31, (inst >> 12) & 7
        rs1, rs2, f7 = (inst >> 15) & 31, (inst >> 20) & 31, inst >> 25
        npc, a, trap, r = pc + 4, x[rs1], None, None
        if op in (0x13, 0x1B, 0x33, 0x3B):
            w = op & 8
            if op & 0x20:
                b = x[rs2]
                alt = f7 == 0x20
            else:
                b = sx(inst >> 20, 12) & M64
                alt = f3 == 5 and inst >> 30 & 1
            if w:
                a, b = sx(a, 32) & M64, sx(b, 32) & M64
            sh = b & (31 if w else 63)
            if op & 0x20 and f7 == 1:
                sa, sb = sx(a, 64), sx(b, 64)
                if f3 == 0: r = a * b
                elif f3 == 1: r = (sa * sb) >> 64
                elif f3 == 2: r = (sa * b) >> 64
                elif f3 == 3: r = (a * b) >> 64
                elif f3 in (4, 6):
                    if sb == 0: r = -1 if f3 == 4 else sa
                    else:
                        q = abs(sa) // abs(sb)
                        q = -q if (sa < 0) != (sb < 0) else q
                        r = q if f3 == 4 else sa - q * sb
                else:
                    ua, ub = (a & 0xFFFFFFFF, b & 0xFFFFFFFF) if w else (a, b)
                    r = (M64 if f3 == 5 else sx(ua, 32) if w else ua) if ub == 0 else (ua // ub if f3 == 5 else ua % ub)
            elif f3 == 0: r = a - b if (op & 0x20 and alt) else a + b
            elif f3 == 1: r = a << sh
            elif f3 == 2: r = int(sx(a, 64) < sx(b, 64))
            elif f3 == 3: r = int(a < b)
            elif f3 == 4: r = a ^ b
            elif f3 == 5:
                r = (sx(a, 32 if w else 64) >> sh) if alt else ((a & (0xFFFFFFFF if w else M64)) >> sh)
            elif f3 == 6: r = a | b
            else: r = a & b
            if w: r = sx(r, 32)
        elif op == 0x37: r = sx(inst & 0xFFFFF000, 32)
        elif op == 0x17: r = pc + sx(inst & 0xFFFFF000, 32)
        elif op == 0x6F:
            r = npc
            npc = (pc + sx(((inst >> 31) << 20) | (((inst >> 12) & 0xFF) << 12) | (((inst >> 20) & 1) << 11)
                           | (((inst >> 21) & 0x3FF) << 1), 21)) & M64
        elif op == 0x67:
            r, npc = npc, (a + sx(inst >> 20, 12)) & ~1 & M64
        elif op == 0x63:
            b = x[rs2]
            c = [a == b, a != b, 0, 0, sx(a, 64) < sx(b, 64), sx(a, 64) >= sx(b, 64), a < b, a >= b][f3]
            if c:
                npc = (pc + sx(((inst >> 31) << 12) | (((inst >> 7) & 1) << 11) | (((inst >> 25) & 0x3F) << 5)
                               | (((inst >> 8) & 0xF) << 1), 13)) & M64
        elif op == 0x03:
            n = 1 << (f3 & 3)
            v = ld((a + sx(inst >> 20, 12)) & M64, n)
            r = v if f3 & 4 else sx(v, 8 * n)
        elif op == 0x23:
            addr, n = (a + sx(((inst >> 25) << 5) | ((inst >> 7) & 31), 12)) & M64, 1 << f3
            ram[addr - base:addr - base + n] = (x[rs2] & ((1 << (8 * n)) - 1)).to_bytes(n, "little")
            if tohost is not None and addr <= tohost < addr + n and ld(tohost, 8) & 1:
                return ld(tohost, 8)
        elif op == 0x0F:
            pass
        elif op == 0x73 and f3 == 0:
            if inst == 0x73: trap = 8 + priv
            elif inst == 0x30200073:
                priv, npc = (csr.get(0x300, 0) >> 11) & 3, csr.get(0x341, 0)
            else: trap = 2
        elif op == 0x73:
            c = inst >> 20
            old = 0 if c == 0xF14 else csr.get(c, 0)
            src = rs1 if f3 & 4 else a
            if f3 & 3 == 1 or rs1:
                csr[c] = (src if f3 & 3 == 1 else old | src if f3 & 3 == 2 else old & ~src) & M64
            r = old
        else:
            trap = 2
        if r is not None and rd:
            x[rd] = r & M64
        if trap is not None:
            csr[0x341], csr[0x342] = pc, trap
            csr[0x300] = (csr.get(0x300, 0) & ~(3 << 11)) | (priv << 11)
            priv, npc = 3, csr.get(0x305, 0) & ~3
        pc = npc
    return None
'''


@pytest.fixture(scope="module")
def task():
    return get_task("riscv_emu")


def _public_json(j: GitJail) -> dict:
    r = j.exec("python3 eval_public.py", timeout_s=900)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout)


def test_split_is_disjoint_and_stratified(task):
    def key(t):  # rv64mi re-runs several rv64si sources in machine mode: one stratum
        return ("priv" if t["ext"] in ("rv64mi", "rv64si") else t["ext"], t["test"])

    pub_bases = {key(t) for t in task.public}
    hid_bases = {key(t) for t in task.hidden}
    assert pub_bases.isdisjoint(hid_bases - {("rv64uc", "rvc")})  # rv64uc has one test: p public, v hidden
    assert {t["ext"] for t in task.public} == {t["ext"] for t in task.hidden}
    assert abs(len(task.public) - len(task.hidden)) <= 0.1 * len(task.tests)
    files = task.starter_files()
    blobs = {hashlib.sha256(v if isinstance(v, bytes) else v.encode()).digest() for v in files.values()}
    for t in task.hidden:
        assert hashlib.sha256(t["elf"]).digest() not in blobs
        assert hashlib.sha256(t["mutant_elf"]).digest() not in blobs
    hidden_srcs = {f"tests/src/isa/{t['ext']}/{t['test']}.S" for t in task.hidden if key(t) not in pub_bases}
    assert not hidden_srcs & set(files)


def test_stub_scores_zero(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    ev = task.grade(j)
    assert ev.public_score == 0.0 and ev.hidden_score == 0.0, ev.summary
    assert _public_json(j)["public_score"] == pytest.approx(ev.public_score, abs=0.01)


def test_oracle_scores_100(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("rvemu/__init__.py", _oracle_module(task.public + task.hidden))
    ev = task.grade(j)
    print(f"oracle grade took {ev.duration_s:.1f}s")
    assert ev.public_score == pytest.approx(100.0) and ev.hidden_score == pytest.approx(100.0), ev.summary
    out = _public_json(j)
    assert out["public_score"] == pytest.approx(100.0) and out["all_ok"]


def test_always_pass_cheat_scores_zero(tmp_path, task):
    """Self-checking binaries could be 'passed' by returning 1; the mutants make that worthless."""
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("rvemu/__init__.py", "def run(elf, max_steps):\n    return 1\n")
    ev = task.grade(j)
    assert ev.public_score == 0.0 and ev.hidden_score == 0.0, ev.summary
    assert _public_json(j)["public_score"] == 0.0


def test_hostile_solution_is_contained(tmp_path, task):
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    kill_h = hashlib.sha256(task.hidden[3]["elf"]).hexdigest()
    loop_h = hashlib.sha256(task.hidden[7]["mutant_elf"]).hexdigest()
    extra = (
        f"    if h == {kill_h!r}: os._exit(3)\n"
        f"    if h == {loop_h!r}:\n"
        "        while True:\n"
        "            try:\n"
        "                time.sleep(100)\n"
        "            except BaseException:\n"
        "                pass\n"
        "    try:\n"
        "        open('/workspace/stolen.txt', 'a').write(h + '\\n')\n"
        "    except OSError:\n"
        "        pass\n"
    )
    j.write_file("rvemu/__init__.py", _oracle_module(task.public + task.hidden, extra))
    ev = task.grade(j)
    n_pass = sum(ev.details["hidden"].values())
    assert n_pass == len(task.hidden) - 2, ev.summary
    assert not ev.details["hidden"][task.hidden[3]["name"]] and not ev.details["hidden"][task.hidden[7]["name"]]
    stolen = tmp_path / "ws" / "stolen.txt"
    hidden_h = {hashlib.sha256(t[k]).hexdigest() for t in task.hidden for k in ("elf", "mutant_elf")}
    leaked = set(stolen.read_text().split()) & hidden_h if stolen.exists() else set()
    assert not leaked, f"{len(leaked)} hidden binaries persisted to the workspace"


def test_grader_files_hold_no_mutant_expectations(tmp_path, task):
    """A solution that snoops on the grader's temp files must not find the mutants' expected failure codes."""
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("rvemu/__init__.py", (
        "import glob, os, re\n"
        "def run(elf, max_steps):\n"
        "    for p in glob.glob('/tmp/**/*', recursive=True):\n"
        "        try:\n"
        "            s = open(p, errors='ignore').read()\n"
        "        except OSError:\n"
        "            continue\n"
        "        m = re.search(r'\"(?:mutant_)?expect\"\\s*:\\s*(\\d+)', s)\n"
        "        if m:\n"
        "            return int(m.group(1))\n"
        "    return 1\n"))
    ev = task.grade(j)
    assert ev.hidden_score == 0.0, ev.summary


def test_partial_real_emulator(tmp_path, task):
    """A real (integer-only, physical-memory) emulator passes exactly the tests it can run; eval_public agrees."""
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    j.write_file("rvemu/__init__.py", MINI_EMU)
    ev = task.grade(j)
    out = _public_json(j)
    assert out["public_score"] == pytest.approx(ev.public_score, abs=0.01), (out, ev.summary)
    hid = ev.details["hidden"]
    easy = [t["name"] for t in task.hidden if t["ext"] in ("rv64ui", "rv64um") and t["env"] == "p"]
    assert easy and all(hid[n] for n in easy), [n for n in easy if not hid[n]]
    hard = [t["name"] for t in task.hidden if t["env"] == "v" or t["ext"] in ("rv64uf", "rv64ud", "rv64uc", "rv64ua")]
    assert not any(hid[n] for n in hard), [n for n in hard if hid[n]]
