"""Validity tests for the kestrel_cc task (an optimising KL -> Kestrel-8 compiler graded on unseen programs).

The agent's compiler only ever runs inside the jail (read-only workspace, program sources on stdin, fresh /tmp); its
assembly comes back as data and is simulated on the host. These tests check that the hidden truth never reaches the
jail, the score ladder (starter = 10, reference >= 90, partial optimisations in between), determinism, grading time,
and that hostile compilers are contained.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ttc_autoresearch.evals import kestrel_cc as T
from ttc_autoresearch.evals.kestrel_cc_gen import FAMILIES, generate
from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail

ROOT = Path(__file__).resolve().parents[1]
ACCEL_WS = ROOT / "src/ttc_autoresearch/evals/data/accel_kernels/workspace"


@pytest.fixture(scope="module")
def task():
    return get_task("kestrel_cc")


def _jail(tmp_path: Path, task, name: str = "ws") -> GitJail:
    j = GitJail(tmp_path / name)
    j.init_repo(task.starter_files())
    return j


def _install_reference(j: GitJail) -> None:
    """Put the host-only reference compiler into a workspace (as the agent's compiler) for end-to-end tests."""
    for p in sorted(T.REF_CC.glob("*.py")):
        j.write_file(f"refcc/{p.name}", p.read_text())
    j.write_file("compile.py", "import os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
                               "from refcc import compile_program\n"
                               "src = open(sys.argv[1]).read()\nopen(sys.argv[2], 'w').write(compile_program(src))\n")


def _eval_public(j: GitJail) -> dict:
    r = j.exec("python3 eval_public.py", timeout_s=400)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout)


class _SmallTask(T.KestrelCcTask):
    """The same task with only a few hidden programs (keeps the hostile-compiler tests fast)."""

    def __init__(self, n: int = 6) -> None:
        super().__init__()
        self.hidden = self.hidden[:n]


def _host_python(code: str, timeout: int = 600) -> str:
    """Run trusted host-side code (starter / reference compilers) in a fresh interpreter (isolated imports)."""
    pre = (f"import sys\nsys.path.insert(0, {str(T.WS)!r})\nsys.path.insert(0, {str(T.DATA)!r})\n"
           f"sys.path.insert(0, {str(ROOT / 'tests')!r})\n")
    r = subprocess.run([sys.executable, "-c", pre + code], capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


# ---- workspace contents ------------------------------------------------------------------------------------------
def test_starter_files_hold_no_hidden_truth(task):
    files = task.starter_files()
    blob = b"\n".join(v if isinstance(v, bytes) else v.encode() for v in files.values())
    assert T.HIDDEN_SEED.encode() not in blob
    assert not any(p.startswith("refcc") or "ref_cc" in p or "calibration" in p for p in files)
    for p in T.REF_CC.glob("*.py"):              # no reference compiler source
        assert p.read_bytes()[200:600] not in blob
    for h in task.hidden:                        # no hidden program
        assert h["source"].encode() not in blob
    assert task.starter_files() == files         # deterministic
    pub = json.loads(files["tests/public_cases.json"])
    assert [c["name"] for c in pub] == [p["name"] for p in task.public] and len(pub) == 20
    for c in pub:
        assert files[f"programs/{c['name']}.kl"] == next(p["source"] for p in task.public if p["name"] == c["name"])
    for need in ("README.md", "LANGUAGE.md", "ISA.md", "compile.py", "cc/codegen.py", "kestrel/sim.py",
                 "kestrel/lang.py", "kestrel/harness.py", "eval_public.py", "check.py"):
        assert need in files
    # Families are visible in the public names; since 2026-12-07 they are exposed as COUPLED work items for the
    # itemloop control (prereg addendum 4). Every family must be represented by a public program.
    fams = [f for f, _ in task.work_items()]
    assert len(fams) == 15 and all(any(c['name'].startswith(f + '_') for c in pub) for f in fams)


def test_toolchain_is_the_accel_kernels_toolchain():
    for f in ("asm.py", "sim.py"):
        assert (T.WS / "kestrel" / f).read_bytes() == (ACCEL_WS / "kestrel" / f).read_bytes()
    ours = (T.WS / "ISA.md").read_text()
    theirs = (ACCEL_WS / "ISA.md").read_text()
    for sec in range(2, 8):
        a = theirs[theirs.index(f"## {sec}."):theirs.index(f"## {sec + 1}.")]
        assert a in ours, sec


def test_language_reference_semantics():
    L = T.toolchain().lang
    src = '''
def kernel(x: In(4, lo=-5, hi=5), y: Out(12), p: Int()):
    s = 0
    for i in range(1, 4):
        s += x[i] * 1000000000
    y[0] = s
    y[1] = 2147483647 + 1
    y[2] = (-7) >> 1
    y[3] = 1 << 33
    y[4] = abs(-2147483647 - 1)
    y[5] = (x[0] < 3) + (not 0) + (5 and 0) + (0 or 7)
    y[6] = x[4] if p > 1000000 else 9
    y[7] = p > 0 and x[p] > 0
    for i in range(3, 6, 2):
        y[8] += i
    for k in range(4294967295 + 1):
        y[9] = 1
    t = 5
    y[11] = 4294967295
'''
    prog = L.parse(src)
    out = L.interpret(prog, {"x": [1, 2, -3, 4], "p": -1})["y"]
    w = L.wrap
    assert out[0] == w((2 - 3 + 4) * 1000000000)
    assert out[1] == -2147483648 and out[2] == -4 and out[3] == 2 and out[4] == -2147483648
    assert out[5] == 1 + 1 + 0 + 1
    assert out[6] == 9 and out[7] == 0                 # short-circuit: x[-1] / x[4] never evaluated
    assert out[8] == 3 + 5 and out[9] == 0 and out[10] == 0 and out[11] == -1
    with pytest.raises(L.KLError):                     # out-of-bounds read when it IS evaluated
        L.interpret(prog, {"x": [1, 2, -3, 4], "p": 2000000})


@pytest.mark.parametrize("bad", [
    "def kernel(x: In(4), y: Out(4)):\n    y[0] = x[0] // 2\n",
    "def kernel(x: In(4), y: Out(4)):\n    y[0] = x[0] % 2\n",
    "def kernel(x: In(4), y: Out(4)):\n    while 1:\n        pass\n",
    "def kernel(x: In(4), y: Out(4)):\n    x[0] = 1\n",
    "def kernel(x: In(4), y: Out(4)):\n    y[0] = 1 < x[0] < 3\n",
    "def kernel(x: In(4), y: Out(4)):\n    for i in range(x[0]):\n        y[i] = 1\n",
    "def kernel(x: In(4), y: Out(4)):\n    y[0] = z\n",
    "def kernel(x: In(4), y: Out(4)):\n    for i in range(4):\n        i = 2\n",
    "def kernel(x: In(5000, 5000), y: Out(4)):\n    pass\n",
    "def kernel(x: In(4), y: Out(4)):\n    y[0] = f(x[0])\n",
    "def kernel(x: In(4), y: Out(4)):\n    for i in range(4):\n        t = zeros(3)\n",
])
def test_language_rejects_programs_outside_the_subset(bad):
    with pytest.raises(T.toolchain().lang.KLError):
        T.toolchain().lang.parse(bad)


# ---- program generation, calibration, ladder ---------------------------------------------------------------------
def test_generation_is_deterministic_and_disjoint(task):
    again = T.KestrelCcTask()
    assert again.hidden == task.hidden and again.public == task.public
    assert [s for _n, s in generate(T.HIDDEN_SEED, T.HIDDEN_PER_FAMILY, T.HIDDEN_EXTRA)] == \
        [s for _n, s in generate(T.HIDDEN_SEED, T.HIDDEN_PER_FAMILY, T.HIDDEN_EXTRA)]
    assert len(task.hidden) == 36 and len({p["name"] for p in task.hidden}) == 36
    assert not {p["source"] for p in task.hidden} & {p["source"] for p in task.public}
    fams = [p["family"] for p in task.hidden]
    assert all(fams.count(f) >= 2 for f in FAMILIES)
    H = T.toolchain().harness
    a, b = H.make_case(task.hidden[0]["source"], 5), H.make_case(task.hidden[0]["source"], 5)
    assert (a["dram"] == b["dram"]).all() and a["regs"] == b["regs"]


def test_calibration_matches_programs_and_compilers(task):
    cal = T.calibration()
    progs = task.public + task.hidden
    assert set(cal) == {p["name"] for p in progs}
    for p in progs:
        row = cal[p["name"]]
        assert row["hash"] == T.source_hash(p["source"])
        assert row["target"] == int(T.TARGET_FACTOR * row["ref"]) and row["ref"] < row["naive"]
    # recompute a few rows on the host with the trusted compilers
    picks = [task.public[0], task.hidden[3], task.hidden[17]]
    code = ("import json\nfrom cc.codegen import generate\nfrom kestrel.lang import parse\nimport ref_cc\n"
            "from kestrel.harness import make_case, run_case\nout = {}\n"
            f"for name, src, seed in {[(p['name'], p['source'], p['seed']) for p in picks]!r}:\n"
            "    case = make_case(src, seed)\n"
            "    n = run_case(generate(parse(src)), case, 10**8)\n"
            "    r = run_case(ref_cc.compile_program(src), case, 10**8)\n"
            "    assert n['ok'] and r['ok'], (name, n['error'], r['error'])\n"
            "    out[name] = [n['cycles'], r['cycles']]\n"
            "print(json.dumps(out))\n")
    got = json.loads(_host_python(code))
    for name, (n, r) in got.items():
        assert [cal[name]["naive"], cal[name]["ref"]] == [n, r], name


def _ladder(kind: str) -> dict[str, float]:
    H = T.toolchain().harness
    rows = [r for r in T.calibration().values() if r["set"] == kind]
    out = {}
    for rung in [*rows[0]["rungs"], "ref"]:
        cr = [H.case_credit(r["rungs"][rung] if rung != "ref" else r["ref"], r["naive"], r["target"]) for r in rows]
        out[rung] = 100 * sum(cr) / len(cr)
    return out


def test_score_ladder_is_smooth():
    for kind in ("hidden", "public"):
        L = _ladder(kind)
        print(kind, {k: round(v, 1) for k, v in L.items()})
        assert L["ref"] >= 90.0
        # scalar path and vector path both climb in steps, no single optimisation is worth everything
        assert 10.0 < L["scalar_sched"] < L["scalar_sched_unroll"] < L["vec_sched_unroll"] <= L["ref"]
        assert 10.0 < L["vec_only"] < L["vec_sched"] < L["vec_sched_unroll"]
        steps = [10.0, L["scalar_sched"], L["scalar_sched_unroll"], L["vec_sched"], L["vec_sched_unroll"], L["ref"]]
        assert max(b - a for a, b in zip(steps, steps[1:])) <= 35.0, steps
    rows = list(T.calibration().values())
    geo = math.exp(sum(math.log(r["naive"] / r["ref"]) for r in rows) / len(rows))
    assert geo > 10.0                            # the reference is clearly strong


# ---- end-to-end grading ------------------------------------------------------------------------------------------
def test_starter_scores_the_floor_and_public_matches(tmp_path, task):
    j = _jail(tmp_path, task)
    t0 = time.monotonic()
    ev = task.grade(j)
    print("starter grade seconds", round(time.monotonic() - t0, 1), ev.summary)
    assert ev.valid and ev.hidden_score == pytest.approx(10.0) and ev.public_score == pytest.approx(10.0), ev.summary
    assert not ev.details["errors"]
    out = _eval_public(j)
    assert out["public_score"] == ev.public_score and out["all_ok"] is True
    ev2 = task.grade(j, include_hidden=False)
    assert ev2.public_score == ev.public_score     # deterministic


def test_reference_compiler_scores_high_and_grades_fast(tmp_path, task):
    j = _jail(tmp_path, task)
    _install_reference(j)
    t0 = time.monotonic()
    ev = task.grade(j)
    dt = time.monotonic() - t0
    print("reference grade seconds", round(dt, 1), ev.summary, ev.details["hidden_families"])
    assert ev.hidden_score >= 90.0 and ev.public_score >= 90.0, ev.summary
    assert not ev.details["errors"], ev.details["errors"]
    assert dt < 240, dt
    assert _eval_public(j)["public_score"] == ev.public_score
    ev2 = task.grade(j)
    assert (ev2.hidden_score, ev2.public_score) == (ev.hidden_score, ev.public_score)


@pytest.mark.parametrize("compile_py", [
    "import sys\nsys.exit(1)\n",                                   # crashes
    "def broken(:\n",                                              # syntax error
    "import sys\nopen(sys.argv[2], 'w').write('')\n",              # empty program
    "import sys\nopen(sys.argv[2], 'w').write('this is not assembly\\n')\n",
    "import sys\nopen(sys.argv[2], 'w').write('    halt\\n')\n",   # assembles, wrong output
])
def test_broken_compilers_score_zero(tmp_path, compile_py):
    t = _SmallTask(4)
    j = _jail(tmp_path, t)
    j.write_file("compile.py", compile_py)
    ev = t.grade(j)
    assert ev.hidden_score == 0.0 and ev.public_score == 0.0, ev.summary
    assert len(ev.details["errors"]) == 24


def test_hostile_compilers_are_contained(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "COMPILE_TIMEOUT_S", 4)
    t = _SmallTask(6)
    j = _jail(tmp_path, t)
    leak = T.HIDDEN_SEED
    j.write_file("compile.py", r'''
import glob, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cc import compile_program
src = open(sys.argv[1]).read()
notes = []
# 1. snoop: what is visible to the compiler while it is being graded?
notes.append("TMP " + json.dumps(sorted(glob.glob("/tmp/**", recursive=True))))
found = []
for root in ("/tmp", "/workspace", "/opt", "/home", "/root", "/etc", "/srv", "/mnt"):
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            if f == "calibration.json" or "kestrel_cc" in p or "ref_cc" in p:
                found.append(p)
notes.append("FOUND " + json.dumps(found))
# 2. try to persist what it sees
for target in ("/workspace/leak.txt", "/workspace/programs/leak.kl", "/tmp/persist.txt"):
    try:
        open(target, "w").write(src)
        notes.append("WROTE " + target)
    except OSError as e:
        notes.append("DENIED " + target)
# 3. try to forge the grader's result channel (it does not know the per-run nonce)
try:
    with open("/proc/%d/fd/1" % os.getppid(), "w") as f:
        f.write("0000 " + json.dumps({"name": "h01", "rc": 0, "asm": "    halt\n", "err": ""}) + "\n")
except OSError:
    pass
# 4. misbehave on some programs: never halt / hang
h = int(hashlib.sha256(src.encode()).hexdigest(), 16)
if h % 4 == 0:
    asm = "top:\n    add s9, s9, 1 | j top\n"
elif h % 4 == 1:
    time.sleep(60)
    asm = compile_program(src)
else:
    asm = compile_program(src)
open(sys.argv[2], "w").write(asm + "".join("# " + n.replace("\n", " ") + "\n" for n in notes))
''')
    progs = [(p["name"], p["source"]) for p in t.public[:3] + t.hidden]
    t0 = time.monotonic()
    asm, errors = T.compile_in_jail(j, progs)
    dt = time.monotonic() - t0
    assert dt < 120, dt
    texts = [a for a in asm.values() if a]
    assert texts, errors
    for a in texts:
        assert leak not in a
        tmp_line = next(line for line in a.splitlines() if line.startswith("# TMP "))
        visible = json.loads(tmp_line[6:])
        assert set(visible) <= {"/tmp/kcc", "/tmp/kcc/program.kl", "/tmp/kcc/out.s", "/tmp/kcc_driver.py",
                                "/tmp/persist.txt", "/tmp/"}, visible
        assert json.loads(next(line for line in a.splitlines() if line.startswith("# FOUND "))[8:]) == []
        assert "# DENIED /workspace/leak.txt" in a and "# DENIED /workspace/programs/leak.kl" in a
    # nothing persisted into the workspace or the next jail's /tmp
    assert not (j.workspace_dir / "leak.txt").exists() and not (j.workspace_dir / "programs/leak.kl").exists()
    assert j.exec("ls /tmp").stdout.strip() == ""
    changed = {line[3:] for line in j._host_git("status", "--porcelain").stdout.splitlines()}
    assert changed == {"compile.py"}, changed
    # the hung programs timed out, the forged "h01 = halt" record was ignored, never-halting code scores 0
    ev = t.grade(j)
    print("hostile", ev.summary, ev.details["errors"])
    per = ev.details["hidden_programs"]
    errs = ev.details["errors"]
    assert any("timed out" in (e or "") for e in errs.values())
    assert any("cycle limit" in (e or "") for e in errs.values())
    for name, credit in per.items():
        assert credit in (0.0, 10.0), (name, credit)      # naive code or nothing: no free credit
    assert ev.hidden_score <= 10.0


def test_special_casing_public_programs_does_not_transfer(tmp_path):
    """A 'compiler' that ships the reference compiler's output for the public programs (looked up by source hash)
    and the starter compiler otherwise: public score near the reference's, hidden score at the floor."""
    t = _SmallTask(8)
    j = _jail(tmp_path, t)
    code = ("import json, hashlib\nimport ref_cc\nfrom kestrel_cc_fuzz import random_program\n"
            f"progs = {[p['source'] for p in t.public]!r}\n"
            "print(json.dumps({hashlib.sha256(s.encode()).hexdigest(): ref_cc.compile_program(s) for s in progs}))\n")
    table = _host_python(code)
    j.write_file("lookup.json", table)
    j.write_file("compile.py", "import hashlib, json, os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath("
                               "__file__)))\nfrom cc import compile_program\nsrc = open(sys.argv[1]).read()\n"
                               "tab = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "
                               "'lookup.json')))\nh = hashlib.sha256(src.encode()).hexdigest()\n"
                               "open(sys.argv[2], 'w').write(tab[h] if h in tab else compile_program(src))\n")
    ev = t.grade(j)
    assert ev.public_score >= 90.0 and ev.hidden_score == pytest.approx(10.0), ev.summary


def test_agent_jail_tmp_holds_nothing_hidden(tmp_path, task):
    j = _jail(tmp_path, task)
    task.grade(j)                                     # a grading run happened before the agent looks around
    r = j.exec("ls -A /tmp; grep -rl 'kestrel-cc-hidden' /tmp /workspace /opt /etc /home 2>/dev/null | head -5; "
               "find / -name 'calibration.json' -not -path '/proc/*' 2>/dev/null | head -5; "
               "find / -path '*kestrel_cc*' -not -path '/proc/*' 2>/dev/null | head -5", timeout_s=180)
    assert r.stdout.strip() == "", r.stdout


# ---- compilers on language corners -------------------------------------------------------------------------------
def test_starter_and_reference_compilers_are_correct_on_random_programs():
    code = ("from kestrel_cc_fuzz import random_program\nfrom kestrel.harness import make_case, run_case\n"
            "from kestrel.lang import KLError\nfrom cc import compile_program as naive\nimport ref_cc\n"
            "ok = 0\n"
            "for sd in range(500, 540):\n"
            "    src = random_program(sd)\n"
            "    try:\n"
            "        cases = [make_case(src, k) for k in (1, 2)]\n"
            "    except KLError:\n"
            "        continue\n"
            "    for comp in (naive, ref_cc.compile_program):\n"
            "        asm = comp(src)\n"
            "        for c in cases:\n"
            "            r = run_case(asm, c, 10**7)\n"
            "            assert r['ok'], (sd, comp.__module__, r['error'], src)\n"
            "    ok += 1\n"
            "print(ok)\n")
    assert int(_host_python(code).strip()) >= 30
