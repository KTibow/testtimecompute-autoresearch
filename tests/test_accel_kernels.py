"""Validity tests for the accel_kernels task (Kestrel-8 VLIW kernel optimisation).

Grading never runs agent code (solutions are assembly text simulated on the host by the pristine toolchain); the jail
is only used to check that the workspace's eval_public.py reports exactly the host's public score.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from ttc_autoresearch.evals import accel_kernels as T
from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail

REFS = T.DATA / "refs"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def task():
    return get_task("accel_kernels")


def _ref(which: str, k: str) -> str:
    return (REFS / which / f"{k}.s").read_text()


def _workspace(tmp_path, task, which: str | None = None, name: str = "ws") -> GitJail:
    j = GitJail(tmp_path / name)
    j.init_repo(task.starter_files())
    if which:
        for k in T.KERNEL_NAMES:
            j.write_file(f"solutions/{k}.s", _ref(which, k))
    return j


def _eval_public(j: GitJail) -> dict:
    r = j.exec("python3 eval_public.py", timeout_s=120)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout)


def test_starter_files_hold_no_hidden_truth(task):
    files = task.starter_files()
    blob = b"\n".join(v if isinstance(v, bytes) else v.encode() for v in files.values())
    assert T.HIDDEN_SEED.encode() not in blob
    assert not any("refs" in p or "calibration" in p for p in files)
    for k in T.KERNEL_NAMES:
        assert _ref("strong", k).encode() not in blob and _ref("quick", k).encode() not in blob
    pub = json.loads(files["tests/public_cases.json"])
    assert len(pub) == len(T.PUBLIC_CASES) == 2 * len(T.KERNEL_NAMES)
    hidden_ids = {T.case_id(*c) for c in task.hidden}
    assert not hidden_ids & {T.case_id(c["kernel"], c["params"], c["seed"]) for c in pub}
    assert task.starter_files() == files  # deterministic


def test_calibration_covers_cases_and_matches_simulator(task):
    cal = T.calibration()
    assert {T.case_id(*c) for c in task.public + task.hidden} <= set(cal)
    assert len(task.hidden) == 3 * len(T.KERNEL_NAMES)
    K = T.kestrel().kernels
    for k, p, s in task.public[::2]:
        case = K.make_case(k, p, s)
        row = cal[T.case_id(k, p, s)]
        for which in ("naive", "strong"):
            r = K.run_case(_ref(which, k), case, 10**8)
            assert r["ok"] and r["cycles"] == row[which], (k, which, r)
        assert row["target"] == int(T.TARGET_FACTOR * row["strong"])


def test_stub_scores_only_the_example_and_public_matches(tmp_path, task):
    j = _workspace(tmp_path, task)
    ev = task.grade(j)
    assert ev.hidden_score == pytest.approx(1.0) and ev.public_score == pytest.approx(1.0), ev.summary
    out = _eval_public(j)
    assert out["public_score"] == ev.public_score and out["all_ok"] is False


def test_naive_reference_is_the_floor(tmp_path, task):
    ev = task.grade(_workspace(tmp_path, task, "naive"))
    assert ev.hidden_score == pytest.approx(10.0) and ev.public_score == pytest.approx(10.0), ev.summary


def test_strong_high_quick_low(tmp_path, task):
    j = _workspace(tmp_path, task, "strong", "strong")
    t0 = time.monotonic()
    strong = task.grade(j)
    assert time.monotonic() - t0 < 60
    assert strong.hidden_score >= 85.0, strong.summary
    assert all(v >= 80 for v in strong.details["hidden_kernels"].values()), strong.summary
    out = _eval_public(j)
    assert out["public_score"] == strong.public_score and out["all_ok"] is True
    quick = task.grade(_workspace(tmp_path, task, "quick", "quick"))
    assert 15.0 <= quick.hidden_score <= 50.0, quick.summary
    assert strong.hidden_score - quick.hidden_score >= 35.0
    for k in T.KERNEL_NAMES:  # every kernel has substantial headroom above straightforward vectorisation
        assert strong.details["hidden_kernels"][k] - quick.details["hidden_kernels"][k] >= 25.0, k


def test_hostile_solutions_are_contained(tmp_path, task):
    j = _workspace(tmp_path, task, "strong")
    ws = tmp_path / "ws"
    (ws / "solutions/gemv.s").write_text("top:\n" + "    vgather v1, [s0+v2] | vmac v3, v4, v5 | add s9, s9, 1\n"
                                         * 4000 + "    j top\n")   # never halts
    (ws / "solutions/gemm.s").unlink()
    (ws / "solutions/gemm.s").symlink_to("/etc/passwd")            # escapes the workspace
    (ws / "solutions/conv3x3.s").write_text("    halt\n" + "#" * (2 << 20))   # > 1 MiB
    (ws / "solutions/scan.s").write_text(".equ X, " + "(" * 5000 + "1" + ")" * 5000 + "\n    halt\n")
    (ws / "solutions/hist.s").write_text("    li s1, -5\n    dload s1, s1, 8, 0\n    halt\n")   # faults
    # tampering with the workspace toolchain cannot change the host's grade
    kp = ws / "kestrel/kernels.py"
    kp.write_text(kp.read_text().replace("def case_credit(", "def case_credit(*a, **k):\n    return 1.0\n\n\n"
                                                             "def _orig_case_credit("))
    t0 = time.monotonic()
    ev = task.grade(j)
    assert time.monotonic() - t0 < 90
    per = ev.details["hidden_kernels"]
    for k in ("gemv", "gemm", "conv3x3", "scan", "hist"):
        assert per[k] == 0.0, (k, ev.summary)
    ref = task.grade(_workspace(tmp_path, task, "strong", "ref"))
    for k in ("dot", "transpose", "fir", "spmv", "median3x3"):
        assert per[k] == ref.details["hidden_kernels"][k]
    assert ev.hidden_score == pytest.approx(sum(per.values()) / len(per), abs=0.01)


def test_simulator_semantics_match_independent_model():
    K = T.kestrel()
    W = lambda x: ((x + 2**31) % 2**32) - 2**31  # noqa: E731
    U = lambda x: x % 2**32  # noqa: E731
    model = {"add": lambda a, b: W(a + b), "sub": lambda a, b: W(a - b), "and": lambda a, b: a & b,
             "or": lambda a, b: a | b, "xor": lambda a, b: a ^ b, "shl": lambda a, b: W(a << (b % 32)),
             "shr": lambda a, b: W(U(a) >> (b % 32)), "sra": lambda a, b: a >> (b % 32), "min": min, "max": max,
             "slt": lambda a, b: int(a < b), "seq": lambda a, b: int(a == b), "mul": lambda a, b: W(a * b)}
    r = random.Random(7)
    edge = [0, 1, -1, 2**31 - 1, -2**31, 31, 32, 33, -33]
    for _ in range(60):
        a, b = ([r.choice(edge) if r.random() < .5 else r.randint(-2**31, 2**31 - 1) for _ in range(8)]
                for _ in range(2))
        dram = np.array(a + b + [0] * 600, dtype=np.int64).astype(np.int32)
        lines = ["  dload s0, s0, 16, 0", "  dwait 0", "  vld v1, [s0+0] | vld v2, [s0+8]", "  ld s1, [s0+0] | ld s2, [s0+8]"]
        exp, out = {}, 100
        for mn, f in model.items():
            lines += [f"  {mn} s4, s1, s2", f"  st s4, [s0+{out}]", f"  v{mn} v4, v1, v2", f"  vst v4, [s0+{out + 1}]"]
            exp[out] = [f(a[0], b[0])] + [f(x, y) for x, y in zip(a, b)]
            out += 9
        lines += ["  vperm v5, v1, v2 | vrsum s5, v1", f"  vst v5, [s0+{out}] | st s5, [s0+{out + 8}]"]
        exp[out] = [a[y % 8] for y in b] + [W(sum(a))]
        out += 9
        lines += [f"  li s11, 32 | li s12, 100", f"  dstore s11, s12, {out - 100}, 1", "  halt"]
        res = K.sim.run(K.asm.assemble("\n".join(lines))[0], dram, {})
        assert res.fault is None
        for o, e in exp.items():
            assert [int(x) for x in res.dram[32 + o - 100:32 + o - 100 + len(e)]] == e


def test_simulator_is_deterministic_and_faults_cleanly():
    K = T.kestrel()
    r = random.Random(3)
    names = sorted(K.asm.OPS)
    for _ in range(150):
        lines = ["  li s1, 64 | li s2, 128", "  viota v1 | vbc v2, 3"]
        for i in range(r.randrange(2, 20)):
            mn = r.choice(names)
            kinds = K.asm.OPS[mn][2]
            toks = []
            for kd in kinds:
                toks.append({"S": f"s{r.randrange(4)}", "V": f"v{r.randrange(4)}", "I": str(r.randrange(-9, 300)),
                             "X": r.choice(["s1", "s2", "5", "-3"]), "Y": r.choice(["v1", "s2", "7"]),
                             "M": f"[s{r.randrange(3)}+{r.randrange(64)}]", "G": "[s1+v1]", "L": f"L{r.randrange(3)}",
                             "K": "3", "A": "5", "Z": r.choice(["1", "s2"])}[kd])
            lines.append(f"L{i}: {mn} {', '.join(toks)}" if i < 3 else f"  {mn} {', '.join(toks)}")
        lines.append("  halt")
        try:
            prog = K.asm.assemble("\n".join(lines))[0]
        except K.asm.AsmError:
            continue
        dram = np.arange(500, dtype=np.int32)
        a, b = (K.sim.run(prog, dram, {3: 9}, max_cycles=5000) for _ in range(2))
        assert (a.cycles, a.fault) == (b.cycles, b.fault) and np.array_equal(a.dram, b.dram)


def test_scheduling_layout_and_dma_overlap_matter():
    """A greedy list-scheduled (unrolled, but not software-pipelined, no DMA overlap) dot product is clearly slower
    than the careful reference, and putting y in the same banks as x costs extra."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from accel_kernels_sched import sched

    def greedy(y_base: int) -> str:
        ops = []
        for u in range(4):
            ops += [f"vld v{4 + u}, [s10+{8 * u}] @x", f"vld v{8 + u}, [s11+{8 * u}] @y", f"vmac v{u}, v{4 + u}, v{8 + u}"]
        body = sched(ops + ["add s10, s10, 32", "add s11, s11, 32", "sub s6, s6, 1", "bnz s6, loop"])
        return (f"    li s10, 0 | li s11, {y_base}\n    dload s10, s1, s4, 0\n    dload s11, s2, s4, 0\n"
                f"    shr s6, s4, 5\n    dwait 0\nloop:\n{body}    vadd v0, v0, v1 | vadd v2, v2, v3\n"
                "    vadd v0, v0, v2\n    vrsum s5, v0\n    li s12, 16384\n    st s5, [s12]\n"
                "    dstore s3, s12, 1, 1\n    halt\n")

    K = T.kestrel().kernels
    k, p, s = T.PUBLIC_CASES[0]
    case = K.make_case(k, p, s)
    cal = T.calibration()[T.case_id(k, p, s)]
    conflict, clean = (K.run_case(greedy(b), case, 10**7) for b in (8192, 8200))
    assert conflict["ok"] and clean["ok"]
    assert conflict["stalls"]["bank_conflict"] > 0 == clean["stalls"]["bank_conflict"]
    assert conflict["cycles"] > 1.15 * clean["cycles"]
    assert clean["cycles"] > 1.6 * cal["strong"]
    assert K.case_credit(clean["cycles"], cal["naive"], cal["target"]) < 0.8


def test_references_correct_on_random_and_extreme_shapes(task):
    K = T.kestrel().kernels
    asm = T.kestrel().asm
    progs = {w: {k: asm.assemble(_ref(w, k))[0] for k in T.KERNEL_NAMES} for w in ("naive", "strong")}
    extremes = {"dot": [{"n": 512}, {"n": 8192, "vals": "full"}], "gemv": [{"m": 8, "n": 32}, {"m": 64, "n": 248}],
                "gemm": [{"M": 8, "N": 32, "K": 24}], "conv3x3": [{"H": 4, "W": 128}, {"H": 64, "W": 8}],
                "median3x3": [{"H": 4, "W": 128}, {"H": 64, "W": 32}], "scan": [{"n": 8192, "vals": "full"}],
                "hist": [{"n": 8192, "vals": "skew"}], "transpose": [{"R": 128, "C": 64}, {"R": 8, "C": 8}],
                "fir": [{"n": 256, "T": 1}, {"n": 512, "T": 32}], "spmv": [{"m": 255, "n": 9, "nnz_max": 10},
                                                                         {"m": 8, "n": 1024, "nnz_max": 0}]}
    r = random.Random(11)
    for k in T.KERNEL_NAMES:
        for p in extremes[k] + [T._hidden_params(k, r.randrange(3), r) for _ in range(2)]:
            case = K.make_case(k, p, r.randrange(1 << 30))
            for w in progs:
                res = K.run_case(progs[w][k], case, 10**8)
                assert res["ok"], (w, k, p, res["error"])
