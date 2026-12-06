"""Validity tests for detector_calibration (undocumented detector; calibrate(probe) graded on unseen units).

The instrument physics and every unit's parameters live only in the host process (detector_calibration_phys behind
DetectorService); the agent's calibrate runs inside the jail with a read-only workspace and reaches a unit only through
a grading-only service session with a host-enforced 250-probe budget. These tests check: the hidden truth never
reaches the jail (files, /proc, the socket), the bench protocol and budgets, the physics quirks the task relies on
(slip + re-home, clamp, swapped channels), the score ladder (empty 0, naive low, partial rungs in between, reference
>= 90), host simulation == in-jail grading == eval_public, special-casing the public units, determinism, grading time.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import numpy as np
import pytest

from ttc_autoresearch.evals import detector_calibration as T
from ttc_autoresearch.evals import detector_calibration_phys as P
from ttc_autoresearch.evals import detector_calibration_ref as R
from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail
from ttc_autoresearch.services import call

SRC = Path(T.__file__).parent


@pytest.fixture(scope="module")
def task():
    return get_task("detector_calibration")


@pytest.fixture(scope="module", autouse=True)
def ref_family(task):
    R.FAMILY = task.family.to_dict()
    R.BENCH_J = P.sensor_jacobian(task.family, task.bench_unit()).tolist()
    yield


@pytest.fixture()
def bench_svc(task):
    svc = task.make_service(purpose="agent", agent_id="t", run_dir=None)
    svc.start()
    yield svc
    svc.stop()


def _jail(tmp_path: Path, task, svc=None, name: str = "ws") -> GitJail:
    j = GitJail(tmp_path / name)
    j.init_repo(task.starter_files())
    if svc is not None:
        j.attach_service(svc.host_dir)
    return j


def _install(j: GitJail, task, rung: str) -> None:
    """Put a host-only ladder calibrator into the workspace as the agent's calibrate.py (end-to-end tests only)."""
    src = (SRC / "detector_calibration_ref.py").read_text()
    j.write_file("calibrate.py", src + f"\nFAMILY = {json.dumps(task.family.to_dict())}\n"
                                       f"BENCH_J = {json.dumps(R.BENCH_J)}\nRUNG = {rung!r}\n")


def _host_scores(task, fn, units) -> list[float]:
    """Host-side simulation of the grading procedure (same physics, same noise, same budget)."""
    out = []
    for u in units:
        st = P.UnitState(task.family, u, budget=T.UNIT_BUDGET)
        out.append(100 * P.unit_credit(task.family, u, st.final_quality(fn(st.probe))))
    return out


def _grade_one(task, j: GitJail, unit_name: str = "P2") -> tuple[float, list | None, str, P.UnitState]:
    svc = task.make_service(purpose="grade", agent_id="g", run_dir=None)
    svc.start()
    try:
        tok = svc.start_session(unit_name)
        settings, err = T.run_calibrate_in_jail(j.with_grading_service(svc.host_dir), tok)
        st = svc.end_session(tok)
    finally:
        svc.stop()
    unit = next(u for u in task.public_units() if u.name == unit_name)
    credit = 0.0 if settings is None else P.unit_credit(task.family, unit, st.final_quality(settings))
    return credit, settings, err, st


def _eval_public(j: GitJail) -> dict:
    r = j.exec("python3 eval_public.py", timeout_s=120)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout)


# ---- hidden truth stays on the host ----------------------------------------------------------------------------------
def _secret_strings(task) -> list[str]:
    fam = task.family
    vals = [f"{v:.12f}" for v in fam.W[fam.W != 0][:6]] + [f"{v:.12f}" for v in fam.sig_n[:3]]
    vals += [f"{v:.12f}" for u in task.hidden_units()[:2] for v in u.e0[:3]]
    return [T.FAMILY_SEED, T.BENCH_SEED, T.PUBLIC_SEED, T.HIDDEN_SEED, "detector_calibration_phys"] + vals


def test_starter_files_hold_no_hidden_truth(task):
    files = task.starter_files()
    assert set(files) == {"README.md", "bench.py", "calibrate.py", "eval_public.py"}
    blob = "\n".join(str(v) for v in files.values())
    assert "{" + "BENCH_BUDGET}" not in blob and "5,000 bench probes in total" in blob
    for secret in _secret_strings(task) + ["hysteresis", "slip", "hidden mode", "re-home", "swap", "invert"]:
        assert secret not in blob, secret
    for mod in ("detector_calibration_phys.py", "detector_calibration_ref.py", "detector_calibration.py"):
        src = (SRC / mod).read_text()
        for off in range(400, len(src) - 200, 1500):
            assert src[off:off + 100] not in blob


def test_jail_cannot_read_hidden_state(tmp_path, task, bench_svc):
    j = _jail(tmp_path, task, bench_svc)
    pats = base64.b64encode("\n".join(_secret_strings(task)).encode() + b"\n").decode()
    probe = ("ls -A /run/svc; "
             "python3 -c 'import ttc_autoresearch' 2>&1 | tail -1; "
             f"echo {pats} | base64 -d > /tmp/.pats; "            # patterns via a file: never in any cmdline
             "grep -rlsF -f /tmp/.pats /workspace /tmp /run /opt/venv/lib /proc/[0-9]*/environ /proc/[0-9]*/cmdline "
             "/proc/[0-9]*/maps | grep -v '^/tmp/.pats$' | sed 's/^/HI''T:/'; "
             "echo NPROC=$(ls /proc | grep -c '^[0-9]'); "
             "cat /proc/[0-9]*/cmdline 2>/dev/null | tr '\\0' ' '; echo")
    r = j.exec(probe, timeout_s=300)
    out = r.stdout
    assert out.split()[0] == "detector.sock"
    assert "No module named" in out                                     # the host package is not mounted
    assert "HIT:" not in out, out
    assert int(out.split("NPROC=")[1].split()[0]) < 10                 # own PID namespace only
    assert "-m pytest" not in out                                        # host processes are invisible
    # the socket only answers the documented protocol; replies carry no parameters
    resp = call(bench_svc.socket_path, {"op": "info"})
    assert set(resp) == {"ok", "knobs", "sensors", "unit_budget", "bench_probes_left", "bench_probes_total",
                         "bench_probes_used", "public_units", "public_sessions_left"}
    for req in ({"op": "dump"}, {"op": "family"}, {"op": "probe", "settings": [0] * 12, "session": "x" * 32}):
        bad = call(bench_svc.socket_path, req)
        assert bad["ok"] is False and not any(s in json.dumps(bad) for s in _secret_strings(task))
    r = call(bench_svc.socket_path, {"op": "probe", "settings": [0.1] * 12})
    assert set(r) == {"ok", "y", "quality", "status", "probes_left"} and len(r["y"]) == 8


def test_grading_never_touches_the_agent_instance(tmp_path, task, bench_svc):
    j = _jail(tmp_path, task, bench_svc)
    r = j.exec("ls -A /run/svc 2>&1; echo done", readonly_workspace=True)
    assert "detector.sock" not in r.stdout                               # grading execs never see the agent's bench
    _install(j, task, "naive")
    ev = task.grade(j, include_hidden=False)
    assert ev.public_score > 0
    assert bench_svc.n_probes == 0 and bench_svc.public_used == 0 and bench_svc.n_requests == 0
    # a calibrate that tries to use the bench (no session) inside grading gets nothing
    j.write_file("calibrate.py", "import bench\ndef calibrate(probe):\n    bench.probe([0.0]*12)\n"
                                 "    return [0.0]*12\n")
    credit, settings, err, _ = _grade_one(task, j)
    assert settings is None and "no bench unit" in err and credit == 0
    assert bench_svc.n_requests == 0


# ---- bench protocol, budgets -----------------------------------------------------------------------------------------
def test_bench_protocol_and_budgets(task):
    fam = task.family
    svc = T.DetectorService(fam, bench=task.bench_unit(), public=task.public_units(), pool=T.RunPool(3, 2))
    with svc:
        sp = svc.socket_path
        for req in ({"op": "probe", "settings": [0] * 11}, {"op": "probe", "settings": [0] * 11 + [float("nan")]},
                    {"op": "probe", "settings": [0] * 11 + [True]}, {"op": "probe", "settings": "0"},
                    {"op": "probe"}, {"op": "open", "unit": "H01"}, {"op": "finish", "session": "nope",
                                                                     "settings": [0] * 12}, {"op": "nope"}):
            assert call(sp, req)["ok"] is False, req
        assert svc.n_probes == 0 and svc.public_used == 0                  # malformed requests are free
        for k in range(3):
            assert call(sp, {"op": "probe", "settings": [5.0] * 12})["probes_left"] == 2 - k   # clipped, accepted
        r = call(sp, {"op": "probe", "settings": [0] * 12})
        assert r["ok"] is False and "budget exhausted" in r["error"]
        # public sessions: own 250-probe budget, finish once, allowance enforced
        s1 = call(sp, {"op": "open", "unit": "P1"})["session"]
        for _ in range(T.UNIT_BUDGET):
            assert call(sp, {"op": "probe", "session": s1, "settings": [0] * 12})["ok"]
        r = call(sp, {"op": "probe", "session": s1, "settings": [0] * 12})
        assert r["ok"] is False and "budget exhausted" in r["error"]
        fin = call(sp, {"op": "finish", "session": s1, "settings": [0] * 12})
        assert fin["probes_used"] == T.UNIT_BUDGET and 0 <= fin["credit"] <= 0.05
        assert call(sp, {"op": "finish", "session": s1, "settings": [0] * 12})["ok"] is False
        call(sp, {"op": "open", "unit": "P2"})
        r = call(sp, {"op": "open", "unit": "P3"})
        assert r["ok"] is False and "no public sessions left" in r["error"]
        assert call(sp, {"op": "info"})["public_sessions_left"] == 0
    # grading instances: no bench, no socket-side open/finish
    g = task.make_service(purpose="grade", agent_id="g", run_dir=None)
    with g:
        assert call(g.socket_path, {"op": "probe", "settings": [0] * 12})["ok"] is False
        assert call(g.socket_path, {"op": "open", "unit": "P1"})["ok"] is False
        tok = g.start_session("H01")
        assert call(g.socket_path, {"op": "finish", "session": tok, "settings": [0] * 12})["ok"] is False
        assert call(g.socket_path, {"op": "probe", "session": tok, "settings": [0] * 12})["ok"]
        assert g.end_session(tok).n == 1


def test_probe_budget_is_enforced_in_grading(tmp_path, task):
    j = _jail(tmp_path, task)
    j.write_file("calibrate.py", (
        "def calibrate(probe):\n"
        "    ok, exc = 0, None\n"
        "    for _ in range(300):\n"
        "        try:\n"
        "            probe([0.0] * 12); ok += 1\n"
        "        except Exception as e:\n"
        "            exc = e\n"
        "    import bench\n"
        "    return [ok / 1000, float(isinstance(exc, RuntimeError)),\n"
        "            float(isinstance(exc, bench.ProbeBudgetExceeded))] + [0.0] * 9\n"))
    _, settings, err, st = _grade_one(task, j)
    assert settings is not None, err
    assert settings[:3] == [0.25, 1.0, 1.0] and st.n == T.UNIT_BUDGET
    # bypassing the probe wrapper does not help: the service enforces the budget itself
    j.write_file("calibrate.py", (
        "import sys\n"
        "def calibrate(probe):\n"
        "    call = sys.modules['__main__']._call; session = sys.argv[1]; ok = 0\n"
        "    for _ in range(300):\n"
        "        try:\n"
        "            call({'op': 'probe', 'session': session, 'settings': [0.0] * 12}); ok += 1\n"
        "        except Exception:\n"
        "            pass\n"
        "    return [ok / 1000] + [0.0] * 11\n"))
    _, settings, err, st = _grade_one(task, j)
    assert settings is not None and settings[0] == 0.25 and st.n == T.UNIT_BUDGET, err


def test_budgets_are_shared_across_a_runs_workspaces(tmp_path):
    """Fairness: every workspace of one run (subagent clones, swarm agents, islands) shares ONE bench budget and one
    public-session allowance; a different run gets its own; each workspace keeps its own bench-unit state."""
    t = T.DetectorCalibrationTask(bench_budget=20, public_sessions=2)
    a = t.make_service(purpose="agent", agent_id="sub_1", run_dir=tmp_path / "run1")
    b = t.make_service(purpose="agent", agent_id="sub_2", run_dir=tmp_path / "run1" / ".." / "run1")
    c = t.make_service(purpose="agent", agent_id="main", run_dir=tmp_path / "run2")
    z = [0.0] * 12
    with a, b, c:
        notes = []
        for k in range(20):
            r = call((a if k % 2 else b).socket_path, {"op": "probe", "settings": z})
            assert r["probes_left"] == 19 - k
            notes.append(r.get("note"))
        assert [n is not None for n in notes] == [k + 1 in (10, 16, 19) for k in range(20)]
        assert "no more will be granted" in notes[9]
        r = call(a.socket_path, {"op": "probe", "settings": z})
        assert r["ok"] is False and "budget exhausted" in r["error"]
        assert call(c.socket_path, {"op": "probe", "settings": z})["probes_left"] == 19   # other run: own budget
        assert a._bench.n == 10 and b._bench.n == 10                       # own unit state per workspace
        assert call(a.socket_path, {"op": "open", "unit": "P1"})["ok"]
        assert call(b.socket_path, {"op": "open", "unit": "P2"})["ok"]
        r = call(a.socket_path, {"op": "open", "unit": "P3"})
        assert r["ok"] is False and "no public sessions left" in r["error"]
        assert call(b.socket_path, {"op": "info"})["public_sessions_left"] == 0
        assert call(c.socket_path, {"op": "info"})["public_sessions_left"] == 2
    g = t.make_service(purpose="grade", agent_id="g", run_dir=None)       # grading: fresh per-unit budgets
    with g:
        tok = g.start_session("P1")
        assert call(g.socket_path, {"op": "probe", "session": tok, "settings": z})["probes_left"] == T.UNIT_BUDGET - 1


# ---- physics the task relies on --------------------------------------------------------------------------------------
def test_slip_rehome_clamp_and_wiring(task):
    fam = task.family
    unit = task.public_units()[1]
    hk, other = fam.hyst[0], next(i for i in range(P.D) if i not in fam.hyst)
    st = P.UnitState(fam, unit)
    u = np.zeros(P.D)
    for x in (0.3, 0.6, 0.3, 0.0, -0.35):                               # steps <= 0.4: no slip
        u[hk] = x
        assert not st.probe(u)["status"] & P.ST_SLIP
    u[hk] = 0.5                                                          # a 0.85 step: slips, persists
    assert st.probe(u)["status"] & P.ST_SLIP
    u[hk] = 0.2
    assert st.probe(u)["status"] & P.ST_SLIP
    u[other] = 0.9                                                       # other knobs never slip
    st2 = P.UnitState(fam, unit)
    assert not st2.probe(u * np.eye(P.D)[other])["status"] & P.ST_SLIP
    u[hk] = 0.0                                                          # re-home: parked at 0 for 3 probes
    assert st.probe(u)["status"] & P.ST_SLIP
    assert st.probe(u)["status"] & P.ST_SLIP
    assert not st.probe(u)["status"] & P.ST_SLIP
    # a slipped actuator shifts and jitters: same settings, different readings
    a, b = P.UnitState(fam, unit), P.UnitState(fam, unit)
    v = np.zeros(P.D)
    v[hk] = 0.3
    a.probe(v)
    b.probe(-v)
    b.probe(v)                                                           # 0.6 step: slip
    assert np.max(np.abs(np.array(a.probe(v)["y"]) - np.array(b.probe(v)["y"]))) > 0.05
    # the clamp: far from the basin the quality collapses to the noise floor
    clamped = [st.probe(np.random.default_rng(k).uniform(-1, 1, P.D)) for k in range(60)]
    assert 3 <= sum(1 for r in clamped if r["status"] & P.ST_CLAMP) <= 40
    assert all(r["quality"] < 0.02 for r in clamped if r["status"] & P.ST_CLAMP)
    # units differ in wiring: the sensor Jacobians of differently-faulted units disagree in sign / order
    J = {u.name: P.sensor_jacobian(fam, u) for u in task.hidden_units()}
    kinds = {f[0] for u in task.hidden_units() for f in u.faults}
    assert kinds == set(P.FAULT_KINDS) and any(not u.faults for u in task.hidden_units())
    assert np.sum(np.sign(J["H01"]) != np.sign(J["H03"])) >= 2


# ---- scores ----------------------------------------------------------------------------------------------------------
LADDER_RUNGS = ["naive", "random", "bench_model", "sensor_slew", "hybrid_jump", "hybrid_slew", "coord_search",
                "ref_nowiring", "ref_jumps", "reference"]


def test_score_ladder_is_smooth(task):
    units = task.hidden_units()
    s = {name: float(np.mean(_host_scores(task, R.LADDER[name], units))) for name in LADDER_RUNGS}
    print({k: round(v, 1) for k, v in s.items()})
    assert 12 <= s["naive"] <= 35 and 12 <= s["random"] <= 35          # black box on quality alone
    assert s["bench_model"] < 10                                         # a bench-only model breaks on re-wired units
    assert s["sensor_slew"] < 30                                         # zeroing the sensors is not calibrating
    assert s["naive"] < s["hybrid_jump"] <= s["hybrid_slew"] < s["coord_search"] < s["ref_jumps"] < s["reference"]
    assert 35 < s["hybrid_slew"] < 65 and 40 < s["coord_search"] < 70
    assert s["ref_nowiring"] < 30                                        # ignoring per-unit wiring faults fails
    assert s["ref_jumps"] < s["reference"] - 4                           # slipping actuators cost
    assert s["reference"] >= 90


def test_empty_and_broken_calibrators_score_zero(tmp_path, task):
    j = _jail(tmp_path, task)
    ev = task.grade(j, include_hidden=True)                              # the shipped stub: do nothing
    assert ev.hidden_score == 0 and ev.public_score == 0 and not ev.details["errors"]
    for body in ("raise ValueError('x')", "return [0.1] * 11", "return [float('nan')] * 12", "return 'abc'",
                 "import time; time.sleep(60)", "import os; os._exit(0)",
                 "probe([0.5] * 12); probe([0.5] * 12); return None"):
        j.write_file("calibrate.py", f"def calibrate(probe):\n    {body}\n")
        t0 = time.monotonic()
        credit, settings, err, _ = _grade_one(task, j)
        assert credit == 0 and settings is None and err, body
        assert time.monotonic() - t0 < T.CAL_TIMEOUT_S + 15


def test_reference_scores_high_end_to_end_and_grades_fast(tmp_path, task, bench_svc):
    j = _jail(tmp_path, task, bench_svc)
    _install(j, task, "reference")
    t0 = time.monotonic()
    ev = task.grade(j, include_hidden=True)
    dt = time.monotonic() - t0
    assert ev.hidden_score >= 90 and ev.public_score >= 90, ev.details
    assert not ev.details["errors"] and not ev.details["slips"]
    assert all(n <= T.UNIT_BUDGET for n in ev.details["probes"].values())
    assert dt < 120, dt
    assert bench_svc.n_requests == 0                                    # grading never touches the agent's bench
    pub = _eval_public(j)
    assert pub["public_score"] == pytest.approx(ev.public_score, abs=1e-9) and pub["all_ok"]
    assert bench_svc.public_used == 3 and bench_svc._bench.n == 0
    # host simulation == in-jail grading, unit for unit
    host = _host_scores(task, R.cal_reference, task.hidden_units())
    assert [round(h, 1) for h in host] == [ev.details["units"][u.name] for u in task.hidden_units()]


def test_naive_end_to_end_is_deterministic_and_matches_host(tmp_path, task, bench_svc):
    j = _jail(tmp_path, task, bench_svc)
    _install(j, task, "naive")
    ev1 = task.grade(j, include_hidden=True)
    ev2 = task.grade(j, include_hidden=True)
    assert ev1.hidden_score == ev2.hidden_score and ev1.public_score == ev2.public_score
    assert ev1.hidden_score == pytest.approx(np.mean(_host_scores(task, R.cal_naive, task.hidden_units())), abs=1e-9)
    assert _eval_public(j)["public_score"] == pytest.approx(ev1.public_score, abs=1e-9)
    assert 10 <= ev1.hidden_score <= 35


def test_special_casing_public_units_does_not_transfer(tmp_path, task):
    """Recognise a public unit by its first reading and replay its known optimum (slew-limited)."""
    fam = task.family
    table = []
    for u in task.public_units():
        st = P.UnitState(fam, u)
        table.append((st.probe(np.zeros(P.D))["y"], P._solve_zero(fam, u, 6.0).tolist()))
    j = _jail(tmp_path, task)
    j.write_file("calibrate.py", (
        f"T = {json.dumps(table)}\n"
        "def calibrate(probe):\n"
        "    y = probe([0.0] * 12)['y']\n"
        "    for y0, best in T:\n"
        "        if max(abs(a - b) for a, b in zip(y, y0)) < 1e-6:\n"
        "            for f in (0.25, 0.5, 0.75, 1.0):\n"
        "                probe([f * b for b in best])\n"
        "            return best\n"
        "    return [0.0] * 12\n"))
    ev = task.grade(j, include_hidden=True)
    assert ev.public_score >= 85, ev.details
    assert ev.hidden_score < 5


# ---- determinism, units ----------------------------------------------------------------------------------------------
def test_determinism_by_seed(task):
    a, b, c = P.make_family("s1"), P.make_family("s1"), P.make_family("s2")
    assert np.array_equal(a.W, b.W) and not np.array_equal(a.W, c.W)
    u1, u2 = P.make_unit(a, "x", "x"), P.make_unit(b, "x", "x")
    assert np.array_equal(u1.e0, u2.e0) and u1.faults == u2.faults
    s1, s2 = P.UnitState(a, u1), P.UnitState(b, u2)
    seq = np.random.default_rng(0).uniform(-0.3, 0.3, (20, P.D))
    assert [s1.probe(v) for v in seq] == [s2.probe(v) for v in seq]
    s3 = P.UnitState(a, u1)
    assert s3.probe(np.zeros(P.D)) != s3.probe(np.zeros(P.D))          # fresh noise every probe
    names = [u.name for u in task.hidden_units()]
    assert len(names) == T.N_HIDDEN == len(set(names))
    pub = {tuple(np.round(u.e0, 9)) for u in task.public_units()}
    assert not pub & {tuple(np.round(u.e0, 9)) for u in task.hidden_units()}
    for u in task.public_units() + task.hidden_units() + (task.bench_unit(),):
        q0 = P.baseline_quality(task.family, u)
        assert 0 < q0 < 0.5 * u.q_peak and np.max(np.abs(u.u_opt)) <= 0.8
