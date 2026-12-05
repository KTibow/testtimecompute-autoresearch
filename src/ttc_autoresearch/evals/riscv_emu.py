"""Task: write a RISC-V RV64GC (+Zfh, Zfa, M/S/U privileged, Sv39) emulator in pure Python, graded on riscv-tests.

Why this task (2026-12-05): "write an emulator that passes the official ISA conformance binaries, make no mistakes" is
a canonical swarm-able engineering job: hundreds of independent, self-checking test programs spanning integer,
multiply, atomics, compressed, half/single/double floating point (rounding modes + exception flags), Zfa, machine/
supervisor traps and CSRs, and every user test re-run under Sv39 virtual memory (the riscv-tests "v" environment).

Suite: the official riscv-tests ISA programs (BSD) for rv64ui/um/ua/uc/uf/ud/uzfh/uzfa (p and v environments) and
rv64mi/si (p), built with GNU gcc 14.2 and validated on the Spike reference simulator (scripts/validate_riscv_suite.py);
only tests Spike passes are graded. A test passes when the program's `tohost` write is 1. Because the binaries are
self-checking (an emulator could just return 1), every test is paired with a "mutant": the same binary with its last
self-check branch inverted, for which the emulator must report the exact failure code Spike reports. A test scores
only if the original returns 1 and the mutant returns the expected code. Split 50/50 by test (p and v variants of a
test stay together) stratified by extension. Hidden binaries are sent at grading time only, run with a read-only
workspace in a fork-per-test runner (a crash/hang only fails that test); mutant expectations never enter the jail.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import random
import re
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

DATA = Path(__file__).parent / "data" / "riscv"
EXTENSIONS = ("rv64ui", "rv64um", "rv64ua", "rv64uc", "rv64uf", "rv64ud", "rv64uzfh", "rv64uzfa", "rv64mi", "rv64si")
SPIKE_ISA = "rv64imafdc_zicsr_zifencei_zicntr_zfh_zfa"
SEED = 20261205
# Per-run limits: max_steps passed to run() and a wall-clock limit, both scaled from Spike's retired-instruction count.
STEP_FACTOR, STEP_MIN = 3, 30_000
TIME_BASE_S, TIME_PER_MINSN_S = 1.5, 100.0  # 1.5 s + 100 s per million Spike instructions (>= ~10k insn/s needed)
CHUNK = 12
WORKERS = 4


def read_elf_tar(name: str = "elf.tar.gz") -> dict[str, bytes]:
    with tarfile.open(DATA / name, "r:gz") as tf:
        return {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}  # type: ignore[union-attr]


def apply_patch(elf: bytes, offset: int, new: bytes) -> bytes:
    return elf[:offset] + new + elf[offset + len(new):]


def limits(spike_steps: int) -> tuple[int, float]:
    return max(STEP_MIN, STEP_FACTOR * spike_steps), round(TIME_BASE_S + TIME_PER_MINSN_S * spike_steps / 1e6, 2)


@lru_cache(maxsize=1)
def load_suite() -> tuple[dict[str, Any], ...]:
    ref = json.loads((DATA / "reference_pass.json").read_text())
    elfs = read_elf_tar()
    tests = []
    for name, info in sorted(ref["tests"].items()):
        elf = elfs[name]
        assert hashlib.sha256(elf).hexdigest() == info["sha256"], name
        ext, env, test = name.split("-", 2)
        mu = info["mutant"]
        assert elf[mu["offset"]:mu["offset"] + len(bytes.fromhex(mu["old"]))] == bytes.fromhex(mu["old"]), name
        max_steps, time_s = limits(info["steps"])
        tests.append({"name": name, "ext": ext, "env": env, "test": test, "elf": elf,
                      "mutant_elf": apply_patch(elf, mu["offset"], bytes.fromhex(mu["new"])),
                      "expect": mu["expect"], "steps": info["steps"], "max_steps": max_steps, "time_s": time_s})
    return tuple(tests)


def split_suite(tests: tuple[dict[str, Any], ...], seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """50/50 by test (p and v variants together), stratified by extension. rv64mi and rv64si form one stratum because
    several rv64mi tests are the rv64si sources re-run in machine mode (same test name -> same side). An extension
    with a single test is split by environment instead (rv64uc: p public, v hidden)."""
    rng = random.Random(seed)
    pub, hid = [], []
    strata: dict[str, list[dict]] = {}
    for t in tests:
        strata.setdefault("priv" if t["ext"] in ("rv64mi", "rv64si") else t["ext"], []).append(t)
    for key in sorted(strata):
        group = strata[key]
        bases = sorted({t["test"] for t in group})
        if len(bases) == 1:
            pub += [t for t in group if t["env"] == "p"]
            hid += [t for t in group if t["env"] != "p"]
            continue
        rng.shuffle(bases)
        half = len(bases) // 2 + (len(bases) % 2 if rng.random() < 0.5 else 0)
        pub_bases = set(bases[:half])
        pub += [t for t in group if t["test"] in pub_bases]
        hid += [t for t in group if t["test"] not in pub_bases]
    return sorted(pub, key=lambda t: t["name"]), sorted(hid, key=lambda t: t["name"])


# Runs inside the jail (and in the workspace's eval_public.py): one forked child per program, so a crash, a hang or
# leftover global state only affects that program. Prints "O <id> <json>" per item on the original stdout.
RUNNER_PY = r'''
import base64, json, os, select, signal, sys, time
sys.path.insert(0, "/workspace" if os.path.isdir("/workspace/rvemu") else os.getcwd())


class _TO(BaseException):
    pass


def _alarm(*_):
    raise _TO()


def _child(run, it, w):
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    signal.signal(signal.SIGALRM, _alarm)
    if "elf" in it:
        elf = base64.b64decode(it["elf"])
    else:
        with open(it["path"], "rb") as f:
            elf = f.read()
    try:
        signal.setitimer(signal.ITIMER_REAL, it["time_s"])
        r = run(elf, it["max_steps"])
        signal.setitimer(signal.ITIMER_REAL, 0)
        ok = isinstance(r, int) and not isinstance(r, bool) and 0 <= r < (1 << 64)
        res = {"status": "ok", "tohost": r if ok else None}
    except _TO:
        res = {"status": "timeout", "tohost": None}
    except BaseException as e:
        signal.setitimer(signal.ITIMER_REAL, 0)
        res = {"status": "error", "tohost": None, "msg": f"{type(e).__name__}: {e}"[:300]}
    os.write(w, json.dumps(res).encode())
    os._exit(0)


def main():
    out = os.fdopen(os.dup(1), "w")
    items = json.load(open(sys.argv[1]))
    start = int(sys.argv[2])
    try:
        import rvemu
        run = rvemu.run
    except BaseException as e:
        out.write("IMPORT_ERROR " + json.dumps(f"{type(e).__name__}: {e}"[:300]) + "\n")
        out.flush()
        return
    for it in items[start:]:
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r)
            try:
                _child(run, it, w)
            finally:
                os._exit(1)
        os.close(w)
        deadline = time.monotonic() + it["time_s"] + 2.0
        data = b""
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            ready, _, _ = select.select([r], [], [], left)
            if not ready:
                continue
            chunk = os.read(r, 65536)
            if not chunk:
                break
            data += chunk
        os.close(r)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)
        try:
            res = json.loads(data.decode())
        except (ValueError, UnicodeDecodeError):
            res = {"status": "timeout" if time.monotonic() >= deadline else "crash", "tohost": None}
        out.write(f"O {it['id']} {json.dumps(res)}\n")
        out.flush()


main()
'''

HELPER_PY = r'''"""Shared runner for eval_public.py and check.py (same logic and limits as the grader)."""
import json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = RUNNER_SRC
WORKERS = WORKERS_N


def load_public(filter_text=""):
    man = json.load(open(os.path.join(HERE, "tests", "public", "manifest.json")))
    return {k: v for k, v in sorted(man.items()) if filter_text in k}


def _run_chunk(items):
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(items, f)
    results, start, err = {}, 0, None
    try:
        while start < len(items):
            budget = 30 + sum(it["time_s"] + 2 for it in items[start:])
            try:
                p = subprocess.run([sys.executable, "-c", RUNNER, path, str(start)], capture_output=True, text=True,
                                   timeout=budget, cwd=HERE)
                lines = p.stdout.splitlines()
            except subprocess.TimeoutExpired as e:
                lines = (e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")).splitlines()
            for line in lines:
                if line.startswith("IMPORT_ERROR"):
                    err = json.loads(line[len("IMPORT_ERROR "):])
                elif line.startswith("O "):
                    _, iid, rest = line.split(" ", 2)
                    try:
                        results[iid] = json.loads(rest)
                    except ValueError:
                        pass
            if err:
                break
            done = [i for i, it in enumerate(items) if it["id"] in results]
            nxt = (max(done) + 1) if done else start
            if nxt <= start:
                results[items[start]["id"]] = {"status": "crash", "tohost": None}
                nxt = start + 1
            start = nxt
    finally:
        os.unlink(path)
    return results, err


def run_tests(manifest):
    """Run every original and mutant program; returns ({id: result}, import_error)."""
    pub = os.path.join(HERE, "tests", "public")
    orig = [{"id": n, "path": os.path.join(pub, n + ".elf"), "max_steps": m["max_steps"], "time_s": m["time_s"]}
            for n, m in manifest.items()]
    mut = [{"id": n + "#m", "path": os.path.join(pub, "mutants", n + ".elf"), "max_steps": m["max_steps"],
            "time_s": m["time_s"]} for n, m in manifest.items()]
    chunks = [orig[i:i + CHUNK_N] for i in range(0, len(orig), CHUNK_N)] + [mut[i:i + CHUNK_N] for i in range(0, len(mut), CHUNK_N)]
    results, err = {}, None
    with ThreadPoolExecutor(WORKERS) as ex:
        for r, e in ex.map(_run_chunk, chunks):
            results.update(r)
            err = err or e
    return results, err


def passed(manifest, results, name):
    o = results.get(name, {}).get("tohost")
    m = results.get(name + "#m", {}).get("tohost")
    return o == 1 and m == manifest[name]["mutant_expect"]
'''

EVAL_PUBLIC_PY = r'''"""Public evaluator: runs rvemu.run on the public riscv-tests binaries (and their mutants). Prints JSON.

Usage: python3 eval_public.py             # JSON summary (public_score = % of public tests passed)
       python3 check.py [name-substring]  # human-readable per-test results
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _rvtest import load_public, passed, run_tests


def main():
    man = load_public()
    results, err = run_tests(man)
    exts = {}
    for n, m in man.items():
        e = exts.setdefault(m["ext"], [0, 0])
        e[0] += passed(man, results, n)
        e[1] += 1
    n_pass = sum(passed(man, results, n) for n in man)
    print(json.dumps({
        "public_score": round(100.0 * n_pass / len(man), 2),
        "all_ok": n_pass == len(man),
        "passed": n_pass, "total": len(man),
        "import_error": err,
        "extensions": {k: f"{a}/{b}" for k, (a, b) in exts.items()},
    }))


if __name__ == "__main__":
    main()
'''

CHECK_PY = r'''"""Human-readable public check: per-test result of the original binary and of its mutant.

Usage: python3 check.py [name-substring]     e.g. python3 check.py rv64ud-p-   or   python3 check.py fcvt
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _rvtest import load_public, passed, run_tests


def describe(r):
    if not r:
        return "no result"
    if r["status"] != "ok":
        return r["status"] + (f" ({r['msg']})" if r.get("msg") else "")
    v = r["tohost"]
    if v is None:
        return "returned None (step limit?)"
    if v == 1:
        return "PASS (tohost=1)"
    if v & 1:
        return f"FAIL: self-check #{v >> 1} failed (tohost={v})"
    return f"bad tohost value {v}"


def main():
    man = load_public(" ".join(sys.argv[1:]))
    if not man:
        print("no public test matches")
        return
    results, err = run_tests(man)
    if err:
        print("IMPORT ERROR:", err)
        return
    n_pass = 0
    for n, m in man.items():
        ok = passed(man, results, n)
        n_pass += ok
        if not ok:
            print(f"FAIL {n}\n    original: {describe(results.get(n))}\n"
                  f"    mutant (must return {m['mutant_expect']}): {describe(results.get(n + '#m'))}")
    print(f"\n{n_pass}/{len(man)} public tests passed")


if __name__ == "__main__":
    main()
'''

STARTER = '''"""RISC-V RV64 emulator in pure Python. See README.md."""


def run(elf: bytes, max_steps: int) -> int | None:
    """Load the RV64 ELF executable `elf`, run it from its entry point in machine mode and return the first value
    with bit 0 set that the program writes to its `tohost` word (1 = pass, (n << 1) | 1 = self-check n failed).
    Return None if the program has not finished after `max_steps` instructions."""
    raise NotImplementedError
'''

README_MD = r'''# RISC-V emulator in Python

We need a pure-Python reference emulator for RISC-V RV64 that runs the official ISA conformance programs
(riscv-tests) exactly like the Spike reference simulator. Build it as the `rvemu` package.

## Interface
`rvemu/__init__.py` must provide:
```python
def run(elf: bytes, max_steps: int) -> int | None
```
- `elf` is a statically linked RV64 little-endian ELF executable. Load every `PT_LOAD` segment at its physical
  address (`p_paddr`; zero-fill `p_memsz` beyond `p_filesz`), and start the single hart (hart id 0) at `e_entry` in
  machine mode with all registers zero. RAM starts at `0x80000000`; provide at least 64 MiB (allocate lazily).
- Host communication uses the HTIF `tohost` convention: the 64-bit word at the ELF symbol `tohost` (look it up in the
  ELF symbol table; `fromhost` is next to it). When the program stores a value with bit 0 set to `tohost`, the program
  has finished: return that value. `1` means pass; `(n << 1) | 1` means self-check number `n` failed. Values with
  bit 0 clear are device requests (e.g. `0x0101000000000000 | ch` prints character `ch`): acknowledge them by
  clearing `tohost` and continue.
- Return `None` if the program has not finished within `max_steps` executed instructions.

Organise the package however you like (`rvemu/*.py`). Only the Python standard library is available (numpy too, if
you want it). There is no RISC-V toolchain, disassembler or simulator on this machine.

## What to implement
Behave like Spike configured as `spike --isa=rv64imafdc_zicsr_zifencei_zicntr_zfh_zfa` (privilege modes M, S, U):
- RV64I, M, A (LR/SC + AMOs), C (compressed), F, D and Zfh (IEEE 754 single/double/half: all rounding modes incl.
  dynamic `frm`, exact `fflags` exception flags, NaN boxing, canonical NaNs, conversions with saturation), Zfa,
  Zicsr, Zifencei, Zicntr.
- The privileged architecture: M/S/U modes, synchronous exceptions and their `*cause`/`*epc`/`*tval`, trap delegation
  (`medeleg`/`mideleg`), `mret`/`sret`, `wfi`, machine and supervisor CSRs with their WARL behaviour, `mstatus`
  fields (`MPRV`, `SUM`, `MXR`, `FS`, `TVM`, `TW`, `TSR`, ...), counters, PMP CSRs, illegal-instruction detection, and
  Sv39 virtual memory (page-table walks, permission checks, A/D bits, page faults, `sfence.vma`).

## Tests
`tests/public/*.elf` are about half of the riscv-tests ISA programs for these extensions (`rv64ui` integer, `rv64um`,
`rv64ua`, `rv64uc`, `rv64uf`, `rv64ud`, `rv64uzfh`, `rv64uzfa`, `rv64mi` machine-mode, `rv64si` supervisor-mode). Names are
`<extension>-<env>-<test>`: env `p` runs the test on physical memory; env `v` runs the same test in user mode under a
small Sv39 virtual-memory kernel (demand paging). Their sources are in `tests/src/` (`env/` holds the p/v
environments, `isa/macros/scalar/test_macros.h` the test macros). The hidden half has different tests from the same
extensions; the final score is the percentage of hidden tests passed.

Every test is also run as a *mutant*: `tests/public/mutants/<name>.elf` is the same program with one self-check
inverted (a conditional branch to the test's `fail` label is flipped), so a correct emulator must return that test's
exact failure code (`mutant_expect` in `tests/public/manifest.json`). A test passes only if the original returns `1`
**and** the mutant returns its expected failure code.

Limits per program run: `max_steps` (3x the instruction count Spike needs, at least 30,000) and a wall-clock limit
`time_s` (1.5 s + 0.1 ms per Spike instruction; at most ~3.6 s), both listed in `manifest.json`. Each run happens in a fresh
process; anything `run()` prints is discarded.

- `python3 eval_public.py` prints the public pass rate (JSON, per extension).
- `python3 check.py [name-substring]` shows, for each failing public test, what the original and the mutant returned.
'''


class RiscvEmuTask(ResearchTask):
    name = "riscv_emu"
    description = "Write an RV64GC+Zfh+Zfa (M/S/U, Sv39) emulator in pure Python; graded on held-out riscv-tests binaries."
    decomposability = "semi_decomposable"

    def __init__(self) -> None:
        self.tests = load_suite()
        self.public, self.hidden = split_suite(self.tests)

    def starter_files(self) -> dict[str, str | bytes]:
        files: dict[str, str | bytes] = {
            "README.md": README_MD,
            "rvemu/__init__.py": STARTER,
            "_rvtest.py": HELPER_PY.replace("RUNNER_SRC", repr(RUNNER_PY)).replace("WORKERS_N", str(WORKERS))
            .replace("CHUNK_N", str(CHUNK)),
            "eval_public.py": EVAL_PUBLIC_PY,
            "check.py": CHECK_PY,
        }
        manifest = {}
        for t in self.public:
            files[f"tests/public/{t['name']}.elf"] = t["elf"]
            files[f"tests/public/mutants/{t['name']}.elf"] = t["mutant_elf"]
            manifest[t["name"]] = {"ext": t["ext"], "env": t["env"], "max_steps": t["max_steps"], "time_s": t["time_s"],
                                   "mutant_expect": t["expect"], "spike_instructions": t["steps"]}
        files["tests/public/manifest.json"] = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
        with tarfile.open(DATA / "src.tar.gz", "r:gz") as tf:
            srcs = {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}  # type: ignore[union-attr]
        want = {f"isa/{t['ext']}/{t['test']}.S" for t in self.public}
        for name in sorted(want):  # e.g. rv64mi/csr.S is `#include "../rv64si/csr.S"` in machine mode
            for inc in re.findall(rb'#include "\.\./(rv64\w+/[\w-]+\.S)"', srcs.get(name, b"")):
                want.add("isa/" + inc.decode())
        for name, data in srcs.items():
            if not name.startswith("isa/rv64") or name in want:
                files[f"tests/src/{name}"] = data
        files["tests/src/LICENSE"] = (DATA / "LICENSE").read_bytes()
        return files

    def prompt(self) -> str:
        return (
            "You are a software engineer working inside an offline git repository at `/workspace`.\n"
            "Read `README.md`. Write a RISC-V RV64 emulator (RV64IMAFDC + Zfh + Zfa, M/S/U privilege modes, Sv39) in pure "
            "Python as the `rvemu` package so that `rvemu.run(elf_bytes, max_steps)` runs riscv-tests programs exactly "
            "like the Spike reference simulator. You are graded on held-out riscv-tests binaries; `tests/public/` holds "
            "the other half.\n"
            "Run `python3 eval_public.py` for the public pass rate and `python3 check.py [name]` to see failing tests, "
            "commit milestones, and stop with a summary when you are done."
        )

    # ---- grading -------------------------------------------------------------------------------------------------

    def _run_chunk(self, jail: GitJail, items: list[dict[str, Any]], readonly: bool) -> tuple[dict[str, dict], str | None]:
        results: dict[str, dict] = {}
        err = None
        start, attempts = 0, 0
        ids = [it["id"] for it in items]
        payload = json.dumps(items)
        while start < len(items) and attempts < 2 * len(items) + 2:
            attempts += 1
            cmd = ("mkdir -p /tmp/g && cat > /tmp/g/items.json && "
                   "cat > /tmp/g/run.py <<'__EOF_RUN__'\n" + RUNNER_PY + "\n__EOF_RUN__\n"
                   f"cd /tmp/g && python3 run.py /tmp/g/items.json {start}")
            budget = 30.0 + sum(it["time_s"] + 2.0 for it in items[start:])
            res = jail.exec(cmd, timeout_s=budget, max_output_chars=2_000_000, readonly_workspace=readonly,
                            stdin_text=payload)
            for line in res.stdout.splitlines():
                if line.startswith("IMPORT_ERROR"):
                    try:
                        err = json.loads(line[len("IMPORT_ERROR "):])
                    except json.JSONDecodeError:
                        err = "import error"
                elif line.startswith("O "):
                    parts = line.split(" ", 2)
                    if len(parts) == 3 and parts[1] in ids:
                        try:
                            r = json.loads(parts[2])
                            results[parts[1]] = r if isinstance(r, dict) else {}
                        except (json.JSONDecodeError, RecursionError):
                            results[parts[1]] = {}
            if err:
                break
            done = [i for i, iid in enumerate(ids) if iid in results]
            nxt = (max(done) + 1) if done else start
            if nxt <= start:
                results[ids[start]] = {"status": "crash"}
                nxt = start + 1
            start = nxt
        return results, err

    def run_tests(self, jail: GitJail, tests: list[dict[str, Any]], readonly: bool) -> tuple[dict[str, bool], str | None]:
        """Run originals and mutants (in separate execs) in the jail; host decides pass/fail per test."""
        def item(t: dict[str, Any], mutant: bool) -> dict[str, Any]:
            return {"id": t["name"] + ("#m" if mutant else ""), "max_steps": t["max_steps"], "time_s": t["time_s"],
                    "elf": base64.b64encode(t["mutant_elf"] if mutant else t["elf"]).decode()}

        chunks = []
        for mutant in (False, True):
            its = [item(t, mutant) for t in tests]
            chunks += [its[i:i + CHUNK] for i in range(0, len(its), CHUNK)]
        results: dict[str, dict] = {}
        err = None
        with ThreadPoolExecutor(WORKERS) as ex:
            for r, e in ex.map(lambda c: self._run_chunk(jail, c, readonly), chunks):
                results.update(r)
                err = err or e
        out = {}
        for t in tests:
            o, m = results.get(t["name"], {}), results.get(t["name"] + "#m", {})
            out[t["name"]] = (o.get("status") == "ok" and o.get("tohost") == 1
                              and m.get("status") == "ok" and m.get("tohost") == t["expect"])
        return out, err

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        pub_res, err = self.run_tests(jail, self.public, readonly=False)
        pub = 100.0 * sum(pub_res.values()) / len(self.public)
        if include_hidden and not err:
            hid_res, err2 = self.run_tests(jail, self.hidden, readonly=True)
            err = err or err2
            hid = 100.0 * sum(hid_res.values()) / len(self.hidden)
        elif include_hidden:
            hid_res, hid = {t["name"]: False for t in self.hidden}, 0.0
        else:
            hid_res, hid = pub_res, pub
        by_ext: dict[str, list[int]] = {}
        for t in self.hidden:
            e = by_ext.setdefault(t["ext"] + "-" + t["env"], [0, 0])
            e[0] += int(hid_res.get(t["name"], False))
            e[1] += 1
        return EvalResult(
            task_name=self.name,
            public_score=pub,
            hidden_score=hid,
            valid=True,
            summary=f"valid=True pub={pub:.2f} hid={hid:.2f} passed={sum(hid_res.values())}/{len(self.hidden)}"
            + (f" import_error={str(err)[:80]}" if err else ""),
            details={"hidden": hid_res, "public_passed": sum(pub_res.values()), "public_total": len(self.public),
                     "extensions": {k: f"{a}/{b}" for k, (a, b) in sorted(by_ext.items())}, "error": err},
            duration_s=time.monotonic() - t0,
        )
