"""Validity tests for silicon_isa (undocumented NPU bring-up + code generator graded on unseen shapes).

The hidden ISA/timing tables live only in the host process (silicon_isa_hw behind NpuService); the agent's generator
runs inside the jail with a read-only workspace and no board, and its program bytes are simulated on the host. These
tests check: the hidden truth never reaches the jail (files, /proc, the socket), the board protocol and budget, the
score ladder (empty 0, naive 25, partial rungs in between, reference >= 90), cycle limits on runaway programs,
special-casing public shapes, determinism by seed, and grading time.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from ttc_autoresearch.evals import silicon_isa as T
from ttc_autoresearch.evals import silicon_isa_gen as gen
from ttc_autoresearch.evals import silicon_isa_hw as hw
from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail
from ttc_autoresearch.services import call

SRC = Path(T.__file__).parent


@pytest.fixture(scope="module")
def task():
    return get_task("silicon_isa")


@pytest.fixture()
def board(task):
    svc = task.make_service(purpose="agent", agent_id="t", run_dir=None)
    svc.start()
    yield svc
    svc.stop()


def _jail(tmp_path: Path, task, board=None, name: str = "ws") -> GitJail:
    j = GitJail(tmp_path / name)
    j.init_repo(task.starter_files())
    if board is not None:
        j.attach_service(board.host_dir)
    return j


REF_KERNEL = """import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refgen import hw, gen
import workload
ISA = hw.make_isa(%r)
def compile_kernel(M, K, shift):
    case = workload.make_case(M, K, shift, "selfcheck")
    exp, y0 = workload.expected(case), workload.layout(M, K)["y"]
    def evaluate(w):
        mem = []
        r = hw.run(ISA, w, workload.memory_image(case), max_cycles=10 ** 7, mem_out=mem)
        return r["cycles"] if r["status"] == "HALT" and mem[y0:y0 + M] == exp else None
    return hw.to_bytes(gen.gen_reference(ISA, M, K, shift, evaluate)[1])
"""


def _install_generator(j: GitJail, rung: str = "reference") -> None:
    """Put a host-only generator into the workspace as the agent's kernel.py (end-to-end tests only)."""
    j.write_file("refgen/__init__.py", "")
    j.write_file("refgen/hw.py", (SRC / "silicon_isa_hw.py").read_text())
    j.write_file("refgen/gen.py", (SRC / "silicon_isa_gen.py").read_text().replace(
        "from ttc_autoresearch.evals import silicon_isa_hw as hw", "from refgen import hw"))
    if rung == "reference":
        j.write_file("kernel.py", REF_KERNEL % T.ISA_SEED)
    else:
        j.write_file("kernel.py", REF_KERNEL.split("def compile_kernel")[0] % T.ISA_SEED + (
            f"def compile_kernel(M, K, shift):\n    return hw.to_bytes(gen.LADDER[{rung!r}](ISA, M, K, shift))\n"))


def _eval_public(j: GitJail) -> dict:
    r = j.exec("python3 eval_public.py", timeout_s=300)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout)


def _progs(fn, cases) -> dict:
    return {c["name"]: hw.to_bytes(fn(T.isa_for(), c["M"], c["K"], c["shift"])) for c in cases}


# ---- hidden truth stays on the host ---------------------------------------------------------------------------------
def test_starter_files_hold_no_hidden_truth(task):
    files = task.starter_files()
    assert set(files) == {"README.md", "eval_public.py", "kernel.py", "npu_run.py", "workload.py",
                          "examples/dot.bin", "tests/public_cases.json"}
    blob = b"\n".join(v if isinstance(v, bytes) else v.encode() for v in files.values())
    for secret in (T.ISA_SEED, T.HIDDEN_SEED, "VMAC", "VLDS", "VRED", "DBNZ", "make_isa", "opcode"):
        assert secret.encode() not in blob, secret
    for mod in ("silicon_isa_hw.py", "silicon_isa_gen.py", "silicon_isa.py"):
        src = (SRC / mod).read_bytes()
        for off in range(400, len(src) - 200, 2000):
            assert src[off:off + 120] not in blob
    pub = json.loads(files["tests/public_cases.json"])
    assert [c["name"] for c in pub] == ["p01", "p02", "p03", "p04"]
    assert all(c["case_seed"].startswith("public/") for c in pub)
    assert len(files["examples/dot.bin"]) == 14 * 4


def test_jail_cannot_read_hidden_state(tmp_path, task, board):
    import base64

    j = _jail(tmp_path, task, board)
    pats = base64.b64encode(f"{T.ISA_SEED}\n{T.HIDDEN_SEED}\nsilicon_isa_hw\nvec_saturate\n".encode()).decode()
    probe = ("ls -A /run/svc; "
             "python3 -c 'import ttc_autoresearch' 2>&1 | tail -1; "
             f"echo {pats} | base64 -d > /tmp/.pats; "            # patterns via a file: never in any cmdline
             "grep -rlsF -f /tmp/.pats /workspace /tmp /run /opt/venv/lib /proc/[0-9]*/environ /proc/[0-9]*/cmdline "
             "/proc/[0-9]*/maps | grep -v '^/tmp/.pats$' | sed 's/^/HI''T:/'; "
             "echo NPROC=$(ls /proc | grep -c '^[0-9]'); "
             "cat /proc/[0-9]*/cmdline 2>/dev/null | tr '\\0' ' '; echo")
    r = j.exec(probe, timeout_s=300)
    out = r.stdout
    assert out.split()[0] == "npu.sock"
    assert "No module named" in out                                     # the host package is not mounted
    assert "HIT:" not in out, out
    assert int(out.split("NPROC=")[1].split()[0]) < 10                 # own PID namespace only
    assert "-m pytest" not in out                                        # host processes are invisible
    # the socket only answers the documented protocol; nothing in a reply reveals tables
    resp = call(board.socket_path, {"op": "info"})
    assert set(resp) == {"ok", "budget_left", "budget_total", "mem_words", "max_program_words", "max_cycles"}
    bad = call(board.socket_path, {"op": "dump_isa"})
    assert bad["ok"] is False and "opcode" not in json.dumps(bad)


def test_grading_exec_has_no_board(tmp_path, task, board):
    j = _jail(tmp_path, task, board)
    j.write_file("kernel.py", "import npu_run\ndef compile_kernel(M, K, shift):\n"
                              "    npu_run.SOCKET = '/run/svc/npu.sock'\n    import os; os.environ.pop('NPU_DISABLED')\n"
                              "    npu_run.info()\n    return b''\n")
    progs, errors = T.compile_in_jail(j, [("p01", 12, 24, 8)])
    assert progs["p01"] is None and "cannot reach the board" in errors["p01"]
    assert board.used == 0 and board.n_requests == 0


# ---- board protocol, budget, runaway programs --------------------------------------------------------------------------
def test_example_program_and_board_protocol(tmp_path, task, board):
    j = _jail(tmp_path, task, board)
    code = ("from npu_run import run, info\nimport json\n"
            "p = open('examples/dot.bin','rb').read()\n"
            "r = run(p, mem={0: list(range(16)), 64: [3]*16}, regs=True, dump=[(128, 1)])\n"
            "print(json.dumps([r, info()]))\n")
    r = j.exec("python3 - <<'EOF'\n" + code + "EOF")
    assert r.returncode == 0, r.combined_output
    res, inf = json.loads(r.stdout)
    assert res["status"] == "HALT" and res["mem"] == [[128, [3 * sum(range(16))]]] and res["retired"] == 4 + 16 * 8 + 2
    assert len(res["sregs"]) == T.isa_for().ns and len(res["vregs"]) == T.isa_for().nv
    assert inf["budget_left"] == T.PROBE_BUDGET - 1 == res["budget_left"]
    r = j.exec("python3 npu_run.py examples/dot.bin --mem 0=1,2 --mem 64=5,7 --dump 128:1")
    assert json.loads(r.stdout)["mem"] == [[128, [19]]]


def test_board_rejects_bad_requests_and_enforces_budget(task):
    svc = T.NpuService(T.isa_for(), budget=3)
    with svc:
        sp = svc.socket_path
        for req in ({"op": "run", "program": "zz"}, {"op": "run", "program": "00"},
                    {"op": "run", "program": "", "max_cycles": 10 ** 9},
                    {"op": "run", "program": "", "mem": [[16380, [1] * 10]]},
                    {"op": "run", "program": "", "mem": [[0, [2 ** 40]]]},
                    {"op": "run", "program": "", "dump": [[0, 10 ** 6]]},
                    {"op": "run", "program": "00" * (4 * hw.MAX_PROGRAM_WORDS + 4)}, {"op": "nope"}):
            r = call(sp, req)
            assert r["ok"] is False, req
        assert svc.used == 0                                                # malformed requests are free
        dot = T.example_program(T.isa_for()).hex()
        for k in range(3):
            assert call(sp, {"op": "run", "program": dot})["budget_left"] == 2 - k
        r = call(sp, {"op": "run", "program": dot})
        assert r["ok"] is False and "budget exhausted" in r["error"]
        assert call(sp, {"op": "info"})["budget_left"] == 0


def test_board_budget_is_shared_across_a_runs_workspaces(tmp_path):
    """Fairness: every workspace of one run (subagent clones, swarm agents, islands) shares ONE board budget;
    a different run gets its own."""
    t = T.SiliconIsaTask(probe_budget=3)
    dot = T.example_program(T.isa_for()).hex()
    a = t.make_service(purpose="agent", agent_id="sub_1", run_dir=tmp_path / "run1")
    b = t.make_service(purpose="agent", agent_id="sub_2", run_dir=tmp_path / "run1")
    c = t.make_service(purpose="agent", agent_id="main", run_dir=tmp_path / "run2")
    with a, b, c:
        assert call(a.socket_path, {"op": "run", "program": dot})["budget_left"] == 2
        assert call(b.socket_path, {"op": "run", "program": dot})["budget_left"] == 1
        assert call(a.socket_path, {"op": "run", "program": dot})["budget_left"] == 0
        r = call(b.socket_path, {"op": "run", "program": dot})
        assert r["ok"] is False and "budget exhausted" in r["error"]
        assert call(c.socket_path, {"op": "run", "program": dot})["budget_left"] == 2   # other run: own board


def _self_loop(isa: hw.Isa) -> bytes:
    return hw.to_bytes([hw.encode(isa, "LI", 1, imm=5), hw.encode(isa, "BEQ", 0, 0, imm=0)])


def test_runaway_programs_are_cut_off(tmp_path, task):
    isa = T.isa_for()
    svc = T.NpuService(isa)
    with svc:
        t0 = time.monotonic()
        r = call(svc.socket_path, {"op": "run", "program": _self_loop(isa).hex(), "max_cycles": T.PROBE_MAX_CYCLES})
        assert r["status"] == "CYCLE_LIMIT" and r["cycles"] > T.PROBE_MAX_CYCLES
        assert time.monotonic() - t0 < 10
        # a run that would blow the wall-clock deadline is stopped too (cooperative deadline in the simulator)
        svc.handle_timeout_s = 0.05
        r = call(svc.socket_path, {"op": "run", "program": _self_loop(isa).hex(), "max_cycles": T.PROBE_MAX_CYCLES})
        assert r["ok"] is False and "wall-time" in r["error"]
        assert call(svc.socket_path, {"op": "info"})["budget_left"] == T.PROBE_BUDGET - 2
    cases = T.public_cases()
    res = T.score_cases(isa, {c["name"]: _self_loop(isa) for c in cases}, cases, {})
    assert res["score"] == 0 and all(v["status"] == "CYCLE_LIMIT" for v in res["cases"].values())


# ---- scores --------------------------------------------------------------------------------------------------------------
def test_score_ladder_is_smooth(task):
    cases = task.hidden()
    isa = task.isa
    scores = {name: T.score_cases(isa, _progs(fn, cases), cases, {})["score"] for name, fn in gen.LADDER.items()}
    ref = {}
    for c in cases:
        cand = gen.candidates(isa, c["M"], c["K"], c["shift"])[c["ref"]]
        ref[c["name"]] = hw.to_bytes(cand)
    scores["reference"] = T.score_cases(isa, ref, cases, {})["score"]
    print(scores)
    assert scores["naive"] == pytest.approx(25.0)
    assert 25 < scores["unrolled"] < scores["scheduled"] < scores["vec_row"] < scores["reference"]
    assert scores["scheduled"] < scores["vec_basic"] < scores["vec_row"]
    assert scores["unrolled"] < 40 and scores["scheduled"] < 55 and 60 < scores["vec_row"] < 90
    assert scores["reference"] >= 90


def test_empty_and_broken_generators_score_zero(tmp_path, task):
    j = _jail(tmp_path, task)
    ev = task.grade(j, include_hidden=True)                              # the shipped stub
    assert ev.hidden_score == 0 and ev.public_score == 0
    for body in ("return b''", "return b'\\x00\\x01\\x02'", "return [1, 2, 3]", "raise ValueError('x')",
                 "return bytes(4 * 5000)", "import time; time.sleep(60)"):
        j.write_file("kernel.py", f"def compile_kernel(M, K, shift):\n    {body}\n")
        progs, errors = T.compile_in_jail(j, [("p02", 5, 13, 6)])
        res = T.score_cases(task.isa, progs, task.public()[1:2], errors)
        assert res["score"] == 0, body


def test_reference_scores_high_end_to_end_and_grades_fast(tmp_path, task, board):
    j = _jail(tmp_path, task, board)
    _install_generator(j)
    t0 = time.monotonic()
    ev = task.grade(j, include_hidden=True)
    dt = time.monotonic() - t0
    assert ev.hidden_score >= 90, ev.details
    assert ev.public_score >= 90
    assert dt < 180, dt
    assert board.used == 0                                               # grading never touches the agent's board
    pub = _eval_public(j)
    assert pub["public_score"] == pytest.approx(ev.public_score, abs=1e-6) and pub["all_ok"]
    assert board.used == 4


def test_naive_rung_end_to_end_matches_host_scoring(tmp_path, task, board):
    j = _jail(tmp_path, task, board)
    _install_generator(j, "naive")
    ev = task.grade(j, include_hidden=True)
    assert ev.hidden_score == pytest.approx(25.0) and ev.public_score == pytest.approx(25.0)
    assert _eval_public(j)["public_score"] == pytest.approx(25.0)


def test_special_casing_public_shapes_does_not_transfer(tmp_path, task):
    isa = task.isa
    table = {}
    for c in task.public():
        cand = gen.candidates(isa, c["M"], c["K"], c["shift"])
        best = min(cand.values(), key=lambda w: T.simulate(isa, w, gen_case(c), 10 ** 7)[1]["cycles"]
                   if T.simulate(isa, w, gen_case(c), 10 ** 7)[0] else 10 ** 9)
        table[f"{c['M']},{c['K']},{c['shift']}"] = hw.to_bytes(best).hex()
    j = _jail(tmp_path, task)
    j.write_file("kernel.py", f"T = {json.dumps(table)}\n"
                              "def compile_kernel(M, K, shift):\n"
                              "    h = T.get(f'{M},{K},{shift}')\n"
                              "    return bytes.fromhex(h) if h else bytes(4)\n")
    ev = task.grade(j, include_hidden=True)
    assert ev.public_score >= 90
    assert ev.hidden_score < 5


def gen_case(c: dict) -> dict:
    return T.WL.make_case(c["M"], c["K"], c["shift"], c["case_seed"])


# ---- determinism, shapes, layout -------------------------------------------------------------------------------------
def test_determinism_by_seed():
    a, b, c = hw.make_isa("s1"), hw.make_isa("s1"), hw.make_isa("s2")
    assert a == b and a != c
    assert T.example_program(a) == T.example_program(b) != T.example_program(c)
    assert T.hidden_shapes() == T.hidden_shapes()
    assert T.hidden_shapes("x") != T.hidden_shapes()
    rows = T.calibrate(T.ISA_SEED, tuple(T.PUBLIC_SHAPES), T.PUBLIC_CASE_SEED)
    T.calibrate.cache_clear()
    assert T.calibrate(T.ISA_SEED, tuple(T.PUBLIC_SHAPES), T.PUBLIC_CASE_SEED) == rows
    # the simulator is deterministic and the same program gives the same cycles on every run
    isa = T.isa_for()
    c = T.public_cases()[3]
    w = gen.gen_vec_row(isa, c["M"], c["K"], c["shift"])
    assert T.simulate(isa, w, gen_case(c), 10 ** 7) == T.simulate(isa, w, gen_case(c), 10 ** 7)


def test_shapes_and_layout(task):
    lim = T.WL.SHAPE_LIMITS
    hs = T.hidden_shapes()
    assert len(hs) == T.N_HIDDEN == len(set(hs)) and not set(hs) & set(T.PUBLIC_SHAPES)
    for M, K, sh in hs + T.PUBLIC_SHAPES:
        assert lim["M"][0] <= M <= lim["M"][1] and lim["K"][0] <= K <= lim["K"][1]
        assert lim["shift"][0] <= sh <= lim["shift"][1]
    for M in (1, 7, 48):
        for K in (1, 13, 80):
            assert gen.layout(M, K) == T.WL.layout(M, K)
            assert T.WL.layout(M, K)["free"] + 2 * M * 80 < hw.MEM_WORDS


def test_isa_has_wide_encoding_and_hidden_ops():
    isa = T.isa_for()
    # random words mostly trap: blind enumeration of the 32-bit space is not a shortcut
    import random
    r = random.Random(0)
    dec = hw.decode(isa, [r.getrandbits(32) for _ in range(5000)])
    legal = sum(1 for d in dec if d[0] != hw.K_TRAP)
    assert legal / len(dec) < 0.1
    # the example only uses the basic subset
    ex = hw.decode(isa, hw.from_bytes(T.example_program(isa)))
    used = {hw.PRIMARY[d[0]] for d in ex}
    assert used == {"LI", "LD", "ALU", "ADDI", "BNE", "ST", "HALT"}
