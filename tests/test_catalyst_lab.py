"""Validity tests for catalyst_lab (budgeted experimental discovery of an undocumented multi-regime reactor).

The process model, its planted constants and every lot's true poison load live only in the host process
(catalyst_lab_sim behind CatalystService); recommend() runs inside the jail with a read-only workspace and no lab, and
its recipes are evaluated on the host. These tests check: the hidden truth never reaches the jail (files, /proc, the
socket), the lab protocol and the shared per-run budgets, the planted signals the task relies on, the score ladder
(SOP 0, obvious lead ~35-40, each non-obvious lead adds, all leads >= 95, reference ~100), that every lead is
discoverable within the budget by a sensible design while blind search is not, host simulation == in-jail grading ==
eval_public, broken recipes, special-casing the public lots, determinism, and grading time.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import numpy as np
import pytest

from ttc_autoresearch.evals import catalyst_lab as T
from ttc_autoresearch.evals import catalyst_lab_ref as R
from ttc_autoresearch.evals import catalyst_lab_sim as S
from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail
from ttc_autoresearch.services import call

SRC = Path(T.__file__).parent


@pytest.fixture(scope="module")
def task():
    return get_task("catalyst_lab")


@pytest.fixture(scope="module")
def train(task):
    """Training lots drawn like the graded ones (never graded): used to fit the global constants of the rungs."""
    w = task.world
    return [S.make_lot(w, f"T{i}", f"train/{i}", acid=(0.5, 9.0), p_viscous=T.P_VISCOUS, cap=T.CAP_RANGE)
            for i in range(40)]


@pytest.fixture()
def lab_svc(task):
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


def _install(j: GitJail, task, params: dict) -> None:
    """Put a host-only reference policy into the workspace as the agent's recipe.py (end-to-end tests only)."""
    j.write_file("catalyst_lab_sim.py", (SRC / "catalyst_lab_sim.py").read_text())
    j.write_file("catalyst_lab_ref.py", (SRC / "catalyst_lab_ref.py").read_text())
    j.write_file("recipe.py", (
        "import json, os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
        "import catalyst_lab_sim as S, catalyst_lab_ref as R\n"
        f"W = S.World(**json.loads({json.dumps(json.dumps(task.world.to_dict()))}))\n"
        f"P = json.loads({json.dumps(json.dumps(params, default=float))})\n"
        "def recommend(lot):\n    return R.policy(W, P, lot)\n"))


def _host(task, params: dict, kind: str) -> list[float]:
    w = task.world
    return [100 * T.lot_credit(task.seed, lo, R.policy(w, params, lo.public()))[0] for lo in task.lots()[kind]]


def _eval_public(j: GitJail) -> dict:
    r = j.exec("python3 eval_public.py", timeout_s=120)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout)


# ---- hidden truth stays on the host -----------------------------------------------------------------------------------
def _secret_strings(task) -> list[str]:
    w = task.world
    vals = [f"{getattr(w, k):.6f}" for k in ("A1", "E1", "kappa", "lag_per_ppm", "r0", "r1", "c_min", "f0", "f1",
                                              "ph_center", "ph_width", "ph_alpha", "M0")]
    lots = task.lots()
    vals += [f"{lo.S_true:.6f}" for lo in lots["pool"][:3] + lots["hidden"][:3]]
    vals += [json.dumps(lots["hidden"][k].public()["assay_curve"])[1:60] for k in range(3)]
    return [T.WORLD_SEED, T.HIDDEN_SEED, "catalyst_lab_sim", "catalyst_lab_ref"] + vals


def test_starter_files_hold_no_hidden_truth(task):
    files = task.starter_files()
    assert set(files) == {"README.md", "lab.py", "recipe.py", "eval_public.py", "data/lots.json",
                          "data/public_lots.json", "data/history.csv", "data/history_traces.npz"}
    text = "\n".join(v for v in files.values() if isinstance(v, str))
    blob = text + files["data/history_traces.npz"].hex()
    assert "{" + "EXPERIMENT_BUDGET}" not in text and "120 reactor runs in total" in text
    assert "{SOP" not in text
    for secret in _secret_strings(task):
        assert secret not in blob, secret
    readme = (files["README.md"] + task.prompt()).lower()
    for word in ("sinter", "poison", "window", "foam", "titrat", "light-off", "mass transfer", "exotherm", "lag",
                 "viscous", "regime", "cliff", "interference"):
        assert word not in readme, word
    for mod in ("catalyst_lab_sim.py", "catalyst_lab_ref.py", "catalyst_lab.py"):
        src = (SRC / mod).read_text()
        for off in range(400, len(src) - 200, 1500):
            assert src[off:off + 100] not in blob
    names = {d["name"] for d in json.loads(files["data/lots.json"])}
    assert names == {f"H{i:02d}" for i in range(1, 13)} | {f"X{i:02d}" for i in range(1, 11)}
    assert [d["name"] for d in json.loads(files["data/public_lots.json"])] == list(T.PUBLIC_NAMES)
    assert all("S_true" not in d for d in json.loads(files["data/lots.json"]))


def test_jail_cannot_read_hidden_state(tmp_path, task, lab_svc):
    j = _jail(tmp_path, task, lab_svc)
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
    assert out.split()[0] == "lab.sock"
    assert "No module named" in out                                     # the host package is not mounted
    assert "HIT:" not in out, out
    assert int(out.split("NPROC=")[1].split()[0]) < 10                 # own PID namespace only
    assert "-m pytest" not in out                                        # host processes are invisible
    # the socket only answers the documented protocol; replies carry no parameters
    resp = call(lab_svc.socket_path, {"op": "info"})
    assert set(resp) == {"ok", "experiments_left", "experiments_total", "experiments_used", "lots",
                         "public_evals_left", "controls"}
    for req in ({"op": "world"}, {"op": "dump"}, {"op": "run", "lot": "N01", "controls": {}},
                {"op": "run", "lot": "P1", "controls": {}}, {"op": "evaluate", "recipes": {"N01": {}}}):
        bad = call(lab_svc.socket_path, req)
        assert bad["ok"] is False and not any(s in json.dumps(bad) for s in _secret_strings(task))
    r = call(lab_svc.socket_path, {"op": "run", "lot": "X01", "controls": {"temp_C": 160}})
    assert set(r) == {"ok", "yield_pct", "byproduct_ppm", "mass_balance_err_pct", "temp_trace", "offgas_trace",
                      "axial_B_pct", "lot", "controls", "experiments_left"}
    assert not any(s in json.dumps(r) for s in _secret_strings(task))


def test_grading_exec_has_no_lab(tmp_path, task, lab_svc):
    j = _jail(tmp_path, task, lab_svc)
    r = j.exec("ls -A /run/svc 2>&1; echo done", readonly_workspace=True)
    assert "lab.sock" not in r.stdout                                    # grading execs never see the lab
    j.write_file("recipe.py", "import lab\ndef recommend(lot):\n    lab.run('X01')\n    return {}\n")
    recipes, errors = T.recommend_in_jail(j, [lo.public() for lo in task.lots()["public"][:2]])
    assert recipes == {"P1": None, "P2": None} and all("cannot reach the lab" in e for e in errors.values())
    assert lab_svc.n_requests == 0


# ---- lab protocol, budgets ----------------------------------------------------------------------------------------------
def test_lab_protocol_and_budgets(task):
    svc = T.CatalystService(task.seed, task.lots(), T.RunPool(5, 2))
    with svc:
        sp = svc.socket_path
        for req in ({"op": "run", "lot": "X01", "controls": {"temp_C": float("nan")}},
                    {"op": "run", "lot": "X01", "controls": {"temp_C": True}},
                    {"op": "run", "lot": "X01", "controls": "hot"}, {"op": "run", "lot": "Z9", "controls": {}},
                    {"op": "run", "lot": "P1", "controls": {}}, {"op": "evaluate", "recipes": {"P1": {}}},
                    {"op": "evaluate", "recipes": {n: {"pH": "x"} for n in T.PUBLIC_NAMES}}, {"op": "nope"}):
            assert call(sp, req)["ok"] is False, req
        assert svc.pool.exp_used == 0 and svc.pool.evals_used == 0       # malformed requests are free
        notes = []
        for k in range(5):
            r = call(sp, {"op": "run", "lot": "H01", "controls": {"temp_C": 999, "made_up": 3}})
            assert r["experiments_left"] == 4 - k and r["controls"]["temp_C"] == 230.0   # clipped; unknown ignored
            notes.append(r.get("note"))
        assert [n is not None for n in notes] == [False, False, True, True, True]   # 50 %, 80 %, 95 % warnings
        r = call(sp, {"op": "run", "lot": "H01", "controls": {}})
        assert r["ok"] is False and "budget exhausted" in r["error"]
        # public evaluation: needs every public lot, identical recipes are cached for free, allowance enforced
        sop = {n: S.sop_recipe(task.world, lo.sulfur_ppm) for n, lo in zip(T.PUBLIC_NAMES, task.lots()["public"])}
        r1 = call(sp, {"op": "evaluate", "recipes": sop})
        assert r1["public_score"] == 0 and r1["public_evals_left"] == 1 and set(r1["lots"]) == set(T.PUBLIC_NAMES)
        assert call(sp, {"op": "evaluate", "recipes": sop})["public_evals_left"] == 1
        other = dict(sop, P1={"temp_C": 150.0})
        assert call(sp, {"op": "evaluate", "recipes": other})["public_evals_left"] == 0
        nulls = dict(sop, P2=None)
        r = call(sp, {"op": "evaluate", "recipes": nulls})
        assert r["ok"] is False and "no public evaluations left" in r["error"]
        assert call(sp, {"op": "evaluate", "recipes": sop})["public_score"] == 0      # cached: still free
    assert task.make_service(purpose="grade", agent_id="g", run_dir=None) is None


def test_budget_is_shared_across_a_runs_workspaces(tmp_path):
    """Fairness: every workspace of one run (subagent clones, swarm agents, islands) shares ONE experiment budget and
    one public-evaluation allowance; a different run gets its own. The noise is keyed by the run's experiment index."""
    t = T.CatalystLabTask(experiment_budget=6, public_evals=1)
    a = t.make_service(purpose="agent", agent_id="sub_1", run_dir=tmp_path / "run1")
    b = t.make_service(purpose="agent", agent_id="sub_2", run_dir=tmp_path / "run1" / ".." / "run1")
    c = t.make_service(purpose="agent", agent_id="main", run_dir=tmp_path / "run2")
    req = {"op": "run", "lot": "X02", "controls": {"temp_C": 160.0}}
    with a, b, c:
        outs = [call((a if k % 2 else b).socket_path, req) for k in range(6)]
        assert [o["experiments_left"] for o in outs] == [5, 4, 3, 2, 1, 0]
        r = call(a.socket_path, req)
        assert r["ok"] is False and "budget exhausted" in r["error"]
        oc = call(c.socket_path, req)
        assert oc["experiments_left"] == 5                                  # other run: own budget
        assert oc["yield_pct"] == outs[0]["yield_pct"]                      # same run index -> same noise
        assert len({o["yield_pct"] for o in outs}) == 6                     # fresh noise for every run
        sop = {n: {} for n in T.PUBLIC_NAMES}
        assert call(a.socket_path, {"op": "evaluate", "recipes": sop})["public_evals_left"] == 0
        r = call(b.socket_path, {"op": "evaluate", "recipes": dict(sop, P1={"pH": 6.0})})
        assert r["ok"] is False and "no public evaluations left" in r["error"]
        assert call(b.socket_path, {"op": "evaluate", "recipes": sop})["ok"]   # the shared cache
        assert call(c.socket_path, {"op": "info"})["public_evals_left"] == 1


# ---- the planted structure ------------------------------------------------------------------------------------------------
def test_planted_signals(task):
    w = task.world
    lots = {lo.name: lo for lo in task.lots()["history"] + task.lots()["pool"]}
    thin_hi = max((lo for lo in lots.values() if lo.viscosity_cP < 8), key=lambda lo: lo.acid_index)
    visc = max(lots.values(), key=lambda lo: lo.viscosity_cP)
    g = lambda k: S.rng_for("t", k)  # noqa: E731
    hl = R.HostLab(w, list(lots.values()))

    def base(name: str, **over: float) -> dict[str, float]:          # a lit catalyst whatever the lot
        return hl.base(name, **dict({"cat_g_L": w.kappa * lots[name].S_true + 2.5}, **over))
    # L1: above the acid-dependent cliff the catalyst sinters: early exotherm spike and a large yield loss
    rc = w.r_crit(thin_hi.acid_index)
    x = base(thin_hi.name)
    lo_r = S.experiment(w, thin_hi, dict(x, ramp_C_min=rc - 1.5), g(1))
    hi_r = S.experiment(w, thin_hi, dict(x, ramp_C_min=rc + 1.5), g(2))
    assert max(hi_r["temp_trace"]["temp_C"]) - x["temp_C"] > 10 > max(lo_r["temp_trace"]["temp_C"]) - x["temp_C"]
    assert hi_r["yield_pct"] < 0.8 * lo_r["yield_pct"]
    # L2: the assay lag measures the poison; the sulfur assay does not (much)
    every = list(lots.values()) + list(task.lots()["hidden"])
    s_true = np.array([lo.S_true for lo in every])
    lag = np.array([R.lag_from_curve(lo.assay_curve) for lo in every])
    assay = np.array([lo.sulfur_ppm for lo in every])
    assert np.max(np.abs(lag / w.lag_per_ppm - s_true)) < 2.5
    assert np.sqrt(np.mean((lag / w.lag_per_ppm - s_true) ** 2)) < 0.9
    assert np.sqrt(np.mean((assay - s_true) ** 2)) > 5.0
    # light-off: below kappa * S + c_min the catalyst never lights off (flat off-gas, no yield)
    hs = max((lo for lo in lots.values() if lo.viscosity_cP < 8), key=lambda lo: lo.S_true)
    dead = S.experiment(w, hs, base(hs.name, cat_g_L=w.kappa * hs.S_true + w.c_min - 0.6), g(3))
    alive = S.experiment(w, hs, base(hs.name, cat_g_L=w.kappa * hs.S_true + w.c_min + 1.0), g(4))
    assert dead["yield_pct"] < 3 < 20 < alive["yield_pct"] and max(dead["offgas_trace"]["signal"]) < 0.1
    # L3: the pH window beats every pH in the historical range by a wide margin; inside that range pH is flat
    lot = min((lo for lo in lots.values() if lo.viscosity_cP < 8), key=lambda lo: lo.acid_index)
    u = lambda ph: S.kinetics(w, lot, S.clip_controls(base(lot.name, pH=ph)))["yield"]  # noqa: E731
    hist = [u(p) for p in np.linspace(6.3, 8.0, 8)]
    assert max(hist) - min(hist) < 1.5
    assert u(w.ph_best(lot.acid_index)) > max(hist) + 4
    assert w.ph_best(9.0) - w.ph_best(0.5) > 1.2                     # one constant pH cannot serve every lot
    # L4: viscous feeds are mass-transfer limited at the SOP agitation; agitation past the onset foams
    kv = lambda rpm, lo=visc: S.kinetics(w, lo, S.clip_controls(base(lo.name, rpm=rpm)))  # noqa: E731
    onset = w.foam_rpm(visc.viscosity_cP)
    assert kv(onset - 150)["yield"] > kv(450)["yield"] + 10
    assert kv(onset + 150)["foam"] > 0.2 and kv(onset + 150)["yield"] < kv(onset - 150)["yield"] - 10
    thin = min(lots.values(), key=lambda lo: lo.viscosity_cP)
    assert kv(w.foam_rpm(thin.viscosity_cP) + 150, thin)["foam"] > 0.2
    # dead ends: inert controls do nothing, quench delay next to nothing
    k0 = S.kinetics(w, lot, S.clip_controls(base(lot.name)))
    k1 = S.kinetics(w, lot, S.clip_controls(base(lot.name, impeller=2, liner=1, purge_slpm=4.5, additive_ppm=150)))
    assert k0 == k1
    kq = S.kinetics(w, lot, S.clip_controls(base(lot.name, quench_s=120)))
    assert abs(kq["yield"] - k0["yield"]) < 1.0


def test_history_is_messy_but_honest(task):
    files = task.starter_files()
    rows = [ln.split(",") for ln in files["data/history.csv"].splitlines()]
    head, rows = rows[0], rows[1:]
    col = {c: i for i, c in enumerate(head)}
    assert len(rows) == T.N_HISTORY_RUNS + 4
    assert len({tuple(r) for r in rows}) == T.N_HISTORY_RUNS                # 4 duplicated entries
    mb = np.array([float(r[col["mass_balance_err_pct"]]) for r in rows])
    assert 8 <= np.sum(mb > 6) <= 45                                        # leaking seals (and some foaming)
    assert sum(1 for r in rows if r[col["rpm"]] == "") >= 3
    gauges = {r[col["pressure_gauge"]] for r in rows}
    assert gauges == {"PG-1", "PG-2"}
    ph = np.array([float(r[col["pH"]]) for r in rows])
    assert ph.min() > 6.0 and ph.max() < 8.2                                # nobody explored pH
    lots = {r[col["lot"]] for r in rows}
    assert lots <= {f"H{i:02d}" for i in range(1, 13)}
    npz = np.load(__import__("io").BytesIO(files["data/history_traces.npz"]))
    assert npz["temp_C"].shape == (len(rows), S.TRACE_N) and npz["axial_B_pct"].shape == (len(rows), 10)
    assert [str(v) for v in npz["run_id"]] == [r[0] for r in rows]


# ---- scores -------------------------------------------------------------------------------------------------------------
LADDER = ["obvious", "obvious+L1", "obvious+L2", "obvious+L3", "obvious+L4", "L1+L2", "L1+L2+L3", "all_rules",
          "best_constant"]


def test_score_ladder(task, train):
    w = task.world
    s = {}
    for name in ["sop"] + LADDER:
        p = R.rung_params(w, name, train)
        s[name] = (float(np.mean(_host(task, p, "hidden"))), float(np.mean(_host(task, p, "public"))))
    print({k: (round(v[0], 1), round(v[1], 1)) for k, v in s.items()})
    hid = {k: v[0] for k, v in s.items()}
    assert hid["sop"] == 0
    assert 28 <= hid["obvious"] <= 45 and 28 <= s["obvious"][1] <= 50   # the obvious lead alone, fitted noise-free
    for lead in ("L1", "L2", "L3", "L4"):
        assert hid[f"obvious+{lead}"] >= hid["obvious"] + 5, lead           # every planted lead pays on its own
    assert hid["obvious"] < hid["L1+L2"] < hid["L1+L2+L3"] < hid["all_rules"]
    assert hid["all_rules"] >= 95 and s["all_rules"][1] >= 93
    assert hid["best_constant"] <= 70                                     # no single recipe serves every lot


def test_leads_are_discoverable_within_the_budget(task, train):
    """A sensible design per lead (host-side, same noise model as the lab) recovers its parameters with a fraction of
    the budget, and the policy built from the estimates scores like the one built from the truth. Blind random
    search with the whole budget does not."""
    w = task.world
    avail = list(task.lots()["history"] + task.lots()["pool"])
    lab = R.HostLab(w, avail)
    est, used = R.discover_all(lab)
    print(used, {k: round(v, 3) for k, v in est.items()})
    assert used == {"L1": 12, "L2": 12, "L3": 34, "L4": 12} and lab.n <= 0.6 * T.EXPERIMENT_BUDGET
    tr = R.true_leads(w)
    assert abs(est["r0"] - tr["r0"]) < 1.5 and abs(est["r1"] - tr["r1"]) < 0.3
    assert abs(est["kslope"] / tr["kslope"] - 1) < 0.15
    assert abs(est["ph_center"] - tr["ph_center"]) < 0.3 and abs(est["ph_alpha"] - tr["ph_alpha"]) < 0.05
    assert abs(est["f0"] - tr["f0"]) < 100 and abs(est["f1"] - tr["f1"]) < 3
    full = ("L1", "L2", "L3", "L4")
    s_true = np.mean(_host(task, R.fit_rules(w, full, train), "hidden"))
    s_est = np.mean(_host(task, R.fit_rules(w, full, train, leads=est), "hidden"))
    assert s_est >= s_true - 3 and s_est >= 93, (s_est, s_true)
    blind = R.blind_search(R.HostLab(w, avail, "blind"), T.EXPERIMENT_BUDGET, cap=225.0)
    s_blind = np.mean([100 * T.lot_credit(task.seed, lo, blind)[0] for lo in task.lots()["hidden"]])
    assert s_blind < 30, s_blind


def test_reference_scores_high_end_to_end_and_grades_fast(tmp_path, task, lab_svc):
    j = _jail(tmp_path, task, lab_svc)
    _install(j, task, {"mode": "model"})
    t0 = time.monotonic()
    ev = task.grade(j, include_hidden=True)
    dt = time.monotonic() - t0
    assert ev.hidden_score >= 98 and ev.public_score >= 98, ev.details
    assert not ev.details["errors"]
    assert dt < 180, dt
    pub = _eval_public(j)
    assert pub["public_score"] == pytest.approx(ev.public_score, abs=0.01) and pub["all_ok"]
    assert lab_svc.pool.exp_used == 0 and lab_svc.pool.evals_used == 1
    host = _host(task, {"mode": "model"}, "hidden")
    assert [round(h, 1) for h in host] == [ev.details["lots"][lo.name] for lo in task.lots()["hidden"]]


def test_obvious_rung_end_to_end_matches_host_and_stub_scores_zero(tmp_path, task, train, lab_svc):
    j = _jail(tmp_path, task, lab_svc)
    ev0 = task.grade(j, include_hidden=True)                             # the shipped stub is the SOP
    assert ev0.hidden_score == 0 and ev0.public_score == 0 and not ev0.details["errors"]
    assert _eval_public(j)["public_score"] == 0
    p = R.rung_params(task.world, "obvious", train)
    _install(j, task, p)
    ev = task.grade(j, include_hidden=True)
    assert ev.hidden_score == pytest.approx(np.mean(_host(task, p, "hidden")), abs=1e-6)
    assert ev.public_score == pytest.approx(np.mean(_host(task, p, "public")), abs=1e-6)
    assert _eval_public(j)["public_score"] == pytest.approx(ev.public_score, abs=0.01)
    assert task.grade(j, include_hidden=True).hidden_score == ev.hidden_score    # deterministic
    assert 28 <= ev.hidden_score <= 45


def test_broken_recipes_score_zero(tmp_path, task):
    j = _jail(tmp_path, task)
    lots = [lo.public() for lo in task.lots()["public"][:2]]
    for body in ("raise ValueError('x')", "return [1, 2]", "return {'temp_C': float('nan')}",
                 "return {'temp_C': 'hot'}", "import time; time.sleep(60)", "import os; os._exit(0)",
                 "return None", "print('RECIPE {}'); raise SystemExit(1)"):
        j.write_file("recipe.py", f"def recommend(lot):\n    {body}\n")
        t0 = time.monotonic()
        recipes, errors = T.recommend_in_jail(j, lots)
        assert all(v is None for v in recipes.values()) and len(errors) == 2, body
        assert time.monotonic() - t0 < 2 * T.RECOMMEND_TIMEOUT_S + 20
    for lo in task.lots()["public"]:
        assert T.lot_credit(task.seed, lo, None)[0] == 0
        assert T.lot_credit(task.seed, lo, {})[0] == 0                      # missing controls = this lot's SOP
        assert S.recipe_for(task.world, lo, {}) == S.clip_controls(S.sop_recipe(task.world, lo.sulfur_ppm))
    # an absurd but valid recipe is clipped and simply scores what it earns (0 here)
    j.write_file("recipe.py", "def recommend(lot):\n    return {'temp_C': 1e9, 'cat_g_L': -5, 'rpm': 0}\n")
    recipes, errors = T.recommend_in_jail(j, lots)
    assert not errors and all(T.lot_credit(task.seed, lo, recipes[lo.name])[0] == 0
                              for lo in task.lots()["public"][:2])


def test_special_casing_public_lots_does_not_transfer(tmp_path, task):
    """Look the public lots up by name and replay their per-lot optimum; run the SOP otherwise."""
    w = task.world
    table = {lo.name: {k: float(v) for k, v in R.oracle(w, lo)[1].items()} for lo in task.lots()["public"]}
    j = _jail(tmp_path, task)
    j.write_file("recipe.py", (
        f"T = {json.dumps(table)}\nSOP = {json.dumps(S.sop_recipe(w, 0.0))}\n"
        "def recommend(lot):\n"
        "    if lot['name'] in T:\n        return T[lot['name']]\n"
        "    return dict(SOP, cat_g_L=round(1.5 + 0.12 * lot['sulfur_ppm'], 2))\n"))
    ev = task.grade(j, include_hidden=True)
    assert ev.public_score >= 99 and ev.hidden_score == 0, ev.summary


# ---- determinism ----------------------------------------------------------------------------------------------------------
def test_determinism_by_seed(task):
    a, b, c = S.make_world("s1"), S.make_world("s1"), S.make_world("s2")
    assert a == b and a != c
    la = S.make_lot(a, "x", "k", acid=(0, 9), p_viscous=0.5, cap=(150, 300))
    assert la == S.make_lot(b, "x", "k", acid=(0, 9), p_viscous=0.5, cap=(150, 300))
    assert la != S.make_lot(c, "x", "k", acid=(0, 9), p_viscous=0.5, cap=(150, 300))
    x = {"temp_C": 160.0, "cat_g_L": 4.0}
    assert S.experiment(a, la, x, S.rng_for(1)) == S.experiment(b, la, x, S.rng_for(1))
    assert S.experiment(a, la, x, S.rng_for(1)) != S.experiment(a, la, x, S.rng_for(2))
    t2 = T.CatalystLabTask()
    f1, f2 = task.starter_files(), t2.starter_files()
    assert f1 == f2
    names = [lo.name for lo in task.lots()["hidden"]]
    assert len(names) == T.N_HIDDEN == len(set(names))
    pub = {lo.assay_curve for lo in task.lots()["public"]}
    assert not pub & {lo.assay_curve for lo in task.lots()["hidden"]}
    # every planted constant moves with the seed
    da, dc = a.to_dict(), c.to_dict()
    assert all(da[k] != dc[k] for k in da if k not in ("seed", "sop_T", "sop_P", "sop_F"))
