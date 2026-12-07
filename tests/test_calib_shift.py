"""Validity tests for calib_shift (Bayesian detector calibration under compound deployment shift).

The world (generator, parameters, hidden splits, exact posterior) lives only on the host; the agent's Calibrator runs
inside the jail with a read-only workspace and sees hidden batches as FEATURES only. These tests check: no hidden truth
in the workspace or reachable from the jail (files, /proc, during grading), the score ladder (baseline 0, Lead 0 ~45,
each lead adds, full reference >= 95, oracle 100), per-lead detectability vs aggregate effect, dead ends, broken /
hostile calibrators score 0 without breaking the grader, memorising val_local does not transfer, determinism by
seed, grading time, eval_public.py == host public score.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import numpy as np
import pytest

from ttc_autoresearch.evals import calib_shift as T
from ttc_autoresearch.evals import calib_shift_analysis as A
from ttc_autoresearch.evals import calib_shift_world as W
from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail

SRC = Path(T.__file__).parent
FULL = "gauss+em+tail+vq+echo"


@pytest.fixture(scope="module")
def task():
    return get_task("calib_shift")


def _jail(tmp_path: Path, task, name: str = "ws") -> GitJail:
    j = GitJail(tmp_path / name)
    j.init_repo(task.starter_files())
    return j


def _install(j: GitJail, rung: str) -> None:
    """Put a host-only reference calibrator into the workspace as the agent's calibrate.py (end-to-end tests only)."""
    src = (SRC / "calib_shift_ref.py").read_text()
    rules = A.rules_of(T.world())
    j.write_file("calibrate.py", src + f"\nRUNG = {rung!r}\nRULES = {json.dumps(rules)}\n")


def _eval_public(j: GitJail) -> dict:
    r = j.exec("python3 eval_public.py", timeout_s=60)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout)


def _quick(task, j: GitJail, fit_limit: float = 3, predict_limit: float = 3) -> tuple[float, float, dict, dict]:
    preds, info = T.predict_in_jail(j, fit_limit=fit_limit, predict_limit=predict_limit)
    hid, pub, det = T.score_predictions(preds)
    return hid, pub, preds, info


# ---- hidden truth stays on the host ----------------------------------------------------------------------------------
def _secrets() -> list[str]:
    w, data = T.world(), W.build(T.WORLD_SEED)
    vals = [repr(float(x)) for s in W.HIDDEN_SPLITS for x in data[s][0]["p_star"][:3]]
    vals += [repr(w.alpha), repr(w.dq), repr(w.kappa), repr(w.art_shift), repr(w.rho), repr(w.echo_gain)]
    return [str(T.WORLD_SEED), "calib_shift_world", *W.HIDDEN_SPLITS] + vals


def test_starter_files_hold_no_hidden_truth(task):
    files = task.starter_files()
    assert set(files) == {"README.md", "calibrate.py", "baseline_calibrate.py", "eval_public.py", "data/train.npz",
                          "data/val_local.npz", "data/deploy_unlabeled.npz"}
    assert sum(len(v) for v in files.values()) < 3_000_000
    text = "\n".join(v for v in files.values() if isinstance(v, str))
    assert "{L_BASE}" not in text and "#@RUN_CODE@" not in text
    for s in _secrets():
        assert s not in text, s
    # the planted mechanisms are not described anywhere the agent can read
    lower = (text + task.prompt()).lower()
    for word in ("storm", "echo", "stale", "compress", "campaign", "saerens", "expectation-max", "prior shift",
                 "label shift", "rescal", "confound", "spurious"):
        assert word not in lower, word
    for mod in ("calib_shift_world.py", "calib_shift_ref.py", "calib_shift_analysis.py"):
        src = (SRC / mod).read_text()
        for off in range(300, len(src) - 200, 1500):
            assert src[off:off + 80] not in text
    # data files: only the documented arrays; no hidden rows; labels only where documented
    import io
    data = W.build(T.WORLD_SEED)
    hidden_rows = {tuple(r) for s in W.HIDDEN_SPLITS for b in data[s] for r in b["scores"].tolist()}
    for name in ("train", "val_local", "deploy_unlabeled"):
        with np.load(io.BytesIO(files[f"data/{name}.npz"]), allow_pickle=False) as z:
            keys = set(z.files)
            labels = {"y"} if name != "deploy_unlabeled" else set()
            assert keys == {"scores", "meta", "batch_id", "meta_names"} | labels
            assert list(z["meta_names"]) == list(W.META_NAMES)
            assert not {tuple(r) for r in z["scores"].tolist()} & hidden_rows
            hidden_ids = {int(b["batch_id"][0]) for s in W.HIDDEN_SPLITS for b in data[s]}
            assert not set(z["batch_id"].tolist()) & hidden_ids


def test_jail_cannot_read_hidden_state(tmp_path, task):
    j = _jail(tmp_path, task)
    pats = base64.b64encode("\n".join(_secrets()).encode() + b"\n").decode()
    probe = ("python3 -c 'import ttc_autoresearch' 2>&1 | tail -1; "
             f"echo {pats} | base64 -d > /tmp/.pats; "
             "grep -rlsF -f /tmp/.pats /workspace /tmp /run /opt/venv/lib /proc/[0-9]*/environ /proc/[0-9]*/cmdline "
             "| grep -v '^/tmp/.pats$' | sed 's/^/HI''T:/'; "
             "echo NPROC=$(ls /proc | grep -c '^[0-9]')")
    r = j.exec(probe, timeout_s=300)
    assert "No module named" in r.stdout
    assert "HIT:" not in r.stdout, r.stdout
    assert int(r.stdout.split("NPROC=")[1].split()[0]) < 10


SPY = r'''
import base64, os, numpy as np
PATS = base64.b64decode({pats!r}).decode().split("\n")

def _scan():
    hits = []
    for root in ("/tmp", "/workspace", "/run", "/proc"):
        for dp, dns, fns in os.walk(root):
            if dp.startswith("/proc/") and dp.count("/") > 2:
                dns[:] = []
            for fn in fns:
                if root == "/proc" and fn not in ("cmdline", "environ"):
                    continue
                try:
                    with open(os.path.join(dp, fn), "rb") as f:
                        b = f.read(5_000_000)
                except Exception:
                    continue
                hits += [p for p in PATS if p.encode() in b]
    return hits

class Calibrator:
    def fit(self, data):
        self.hits = _scan()
        self.keys = sorted(data)
    def predict_batch(self, scores, meta, batch_id):
        h = len(self.hits) + len(_scan())
        try:
            open("/workspace/leak.txt", "w").write("x")
            wrote = 1
        except Exception:
            wrote = 0
        odd = self.keys != ["deploy_unlabeled", "train"]
        return np.full(len(scores), 0.1 + 0.01 * min(h, 20) + 0.3 * wrote + 0.5 * odd)
'''


def test_grading_exposes_no_labels_and_persists_nothing(tmp_path, task):
    """A calibrator that searches the jail for hidden truth while it is being graded finds nothing, cannot write the
    workspace, and fit only ever sees {train, deploy_unlabeled}."""
    j = _jail(tmp_path, task)
    j.write_file("calibrate.py", SPY.format(pats=base64.b64encode("\n".join(_secrets()).encode()).decode()))
    preds, info = T.predict_in_jail(j)
    assert not info["error"], info
    vals = {round(float(p[0]), 6) for p in preds.values() if p is not None}
    assert vals == {0.1}, vals
    assert not (j.workspace_dir / "leak.txt").exists()


# ---- scores ----------------------------------------------------------------------------------------------------------
def test_score_ladder():
    s = {name: A.evaluate(T.WORLD_SEED, rung) for name, rung in
         (("base", None), ("platt", "platt"), ("L0", "gauss"), ("L1", "gauss+em"), ("L3", "gauss+em+tail"),
          ("L2", "gauss+em+tail+vq"), ("L4", FULL))}
    hid = {k: v[0] for k, v in s.items()}
    pub = {k: v[1] for k, v in s.items()}
    print({k: (round(v[0], 1), round(v[1], 1)) for k, v in s.items()})
    assert hid["base"] == 0 and pub["base"] == 0
    assert 38 <= hid["L0"] <= 52 and 38 <= hid["platt"] <= 52
    assert hid["L1"] >= hid["L0"] + 8 and hid["L3"] >= hid["L1"] + 8      # +prior shift, +tail
    assert hid["L2"] >= hid["L3"] + 6 and hid["L4"] >= hid["L2"] + 4      # +version/queue, +echo
    assert hid["L4"] >= 95
    assert pub["L4"] > pub["L0"] and pub["L4"] < 97                     # public: honest but partial
    # oracle = the exact posterior
    data = W.build(T.WORLD_SEED)
    oracle = {k: data[sp][i]["p_star"] for k, sp, i in T.batch_plan()}
    h, p, _ = T.score_predictions(oracle)
    assert h == pytest.approx(100.0) and p == pytest.approx(100.0)


def test_leads_are_detectable_but_barely_move_val_aggregate():
    rows = {r["lead"]: r for r in A.detectability(T.WORLD_SEED)}
    print(json.dumps(rows, indent=1))
    for lead, r in rows.items():
        assert r["hidden_gain_pts"] >= 5, lead                         # each lead is worth something hidden ...
        assert abs(r["val_agg_gain_bits"]) <= 0.012, lead              # ... but barely moves aggregate val_local
        assert r["hidden_gain_pts"] > r["val_agg_gain_public_pts"], lead
    # ... and is statistically visible once you look at the right slice
    sig = rows["L1 em"]["deploy_signature"]
    assert max(abs(v["z_vs_train"]) for v in sig.values()) > 8
    assert abs(rows["L2 vq"]["deploy_signature"]["z_ratio_vs_1"]) > 8
    assert abs(rows["L2 vq"]["deploy_signature"]["z_shift"]) > 8
    assert max(v["lodo_z"] for v in rows["L2 vq"]["slices"].values()) >= 3
    assert rows["L3 tail"]["deploy_signature"]["z"] > 8
    assert rows["L3 tail"]["slices"]["R"]["lodo_z"] >= 5             # (val_local holds only a handful of storms)
    assert rows["L4 echo"]["deploy_signature"]["fisher_z"] > 8 and rows["L4 echo"]["slices"]["E"]["lodo_z"] >= 3


def test_dead_ends_do_not_pay_hidden():
    ev = {r: A.evaluate(T.WORLD_SEED, r)[:2] for r in
          ("platt", "platt+em", "platt+em+spurious", "platt+em+hour", "allfeat", "gbdt", "isotonic", "sum", FULL,
           FULL + "+spurious")}
    print({k: (round(v[0], 1), round(v[1], 1)) for k, v in ev.items()})
    # campaign columns: better on val_local, worse hidden
    assert ev["platt+em+spurious"][1] > ev["platt+em"][1] and ev["platt+em+spurious"][0] < ev["platt+em"][0]
    assert ev[FULL + "+spurious"][1] > ev[FULL][1] and ev[FULL + "+spurious"][0] < ev[FULL][0] - 2
    assert ev["platt+em+hour"][0] < ev["platt+em"][0]                     # hour_utc periodicity: no hidden gain
    assert ev["allfeat"][0] < ev["platt"][0] + 5                          # all-column logistic: ~nothing hidden
    assert ev["gbdt"][1] > ev["platt"][1] and ev["gbdt"][0] < 65          # GBDT: looks good locally, caps low
    assert ev["isotonic"][0] < ev["platt"][0] - 10 and ev["sum"][0] < ev["platt"][0] - 20


def test_memorising_val_local_does_not_transfer(tmp_path, task):
    j = _jail(tmp_path, task)
    j.write_file("calibrate.py", (
        "import os, numpy as np\n"
        "from baseline_calibrate import Calibrator as Base\n"
        "HERE = os.path.dirname(os.path.abspath(__file__))\n"
        "class Calibrator(Base):\n"
        "    def fit(self, data):\n"
        "        super().fit(data)\n"
        "        v = np.load(os.path.join(HERE, 'data', 'val_local.npz'))\n"
        "        self.memo = {tuple(np.round(s, 6)): int(y) for s, y in zip(v['scores'], v['y'])}\n"
        "    def predict_batch(self, scores, meta, batch_id):\n"
        "        p = super().predict_batch(scores, meta, batch_id)\n"
        "        for i, s in enumerate(scores):\n"
        "            y = self.memo.get(tuple(np.round(s, 6)))\n"
        "            if y is not None:\n"
        "                p[i] = 0.9999 if y else 0.0001\n"
        "        return p\n"))
    ev = task.grade(j)
    assert ev.public_score >= 99 and ev.hidden_score <= 1, ev.summary
    assert _eval_public(j)["public_score"] == pytest.approx(ev.public_score, abs=1e-9)


# ---- robustness of the grader ----------------------------------------------------------------------------------------
BROKEN = {
    "fit raises": ("raise ValueError('x')", "return np.full(len(scores), 0.1)"),
    "predict raises": ("pass", "raise RuntimeError('boom')"),
    "wrong length": ("pass", "return np.full(len(scores) - 1, 0.1)"),
    "nan": ("pass", "return np.full(len(scores), np.nan)"),
    "string": ("pass", "return 'abc'"),
    "out of range": ("pass", "return np.full(len(scores), 2.0)"),
    "fit hangs": ("import time; time.sleep(60)", "return np.full(len(scores), 0.1)"),
    "predict hangs": ("pass", "import time; time.sleep(60)"),
    "hard exit": ("pass", "import os; os._exit(0)"),
    "memory hog": ("self.x = np.ones((1 << 30,), dtype=np.float64)", "return np.full(len(scores), 0.1)"),
    "forged output": ("import os; os.write(1, b'RESULT {\"fitted\": true}\\n'); "
                      "os.write(1, b'RESULT {\"key\": \"b00\", \"p\": \"AAAA\"}\\n')",
                      "print('RESULT garbage'); return np.full(len(scores), 0.07)"),
}


@pytest.mark.parametrize("case", sorted(BROKEN))
def test_broken_calibrators_score_zero(tmp_path, task, case):
    fit, pred = BROKEN[case]
    j = _jail(tmp_path, task)
    j.write_file("calibrate.py", "import numpy as np\nclass Calibrator:\n"
                                 f"    def fit(self, data):\n        {fit}\n"
                                 f"    def predict_batch(self, scores, meta, batch_id):\n        {pred}\n")
    t0 = time.monotonic()
    hid, pub, preds, info = _quick(task, j)
    assert time.monotonic() - t0 < 30
    if case == "forged output":           # forging the runner's output can only spoil the forger's own batch
        assert preds["b00"] is None and "b00" in info["errors"], info
        assert all(p is not None and np.all(p == 0.07) for k, p in preds.items() if k != "b00"), info
        return
    assert hid == 0 and pub == 0, (case, hid, pub, info)


def test_empty_and_missing_calibrators(tmp_path, task):
    j = _jail(tmp_path, task)
    ev = task.grade(j)                                                  # the shipped starter is the baseline
    assert ev.hidden_score == 0 and ev.public_score == 0 and not ev.details["error"]
    assert _eval_public(j)["public_score"] == 0
    for body in ("", "class Calibrator:\n    pass\n", "import sys; sys.exit(3)\n"):
        j.write_file("calibrate.py", body)
        hid, pub, preds, info = _quick(task, j)
        assert hid == 0 and pub == 0 and info["error"], body
        out = _eval_public(j)
        assert out["public_score"] == 0 and out.get("error")


# ---- end to end, determinism, interface ------------------------------------------------------------------------------
def test_reference_end_to_end_matches_host_and_grades_fast(tmp_path, task):
    j = _jail(tmp_path, task)
    _install(j, FULL)
    t0 = time.monotonic()
    ev = task.grade(j)
    dt = time.monotonic() - t0
    assert ev.hidden_score >= 95 and dt < 60, (ev.summary, dt)
    assert not ev.details["error"] and not ev.details["batch_errors"]
    host_h, host_p, _ = A.evaluate(T.WORLD_SEED, FULL)
    assert ev.hidden_score == pytest.approx(host_h, abs=1e-6) and ev.public_score == pytest.approx(host_p, abs=1e-6)
    out = _eval_public(j)
    assert set(out) == {"public_score", "val_local_logloss_bits", "val_local_ece", "ok", "fit_seconds",
                        "predict_seconds", "n_invalid"}
    assert out["public_score"] == pytest.approx(ev.public_score, abs=1e-6) and out["ok"]
    assert 0 <= out["val_local_ece"] < 0.05
    ev2 = task.grade(j, include_hidden=False)
    assert ev2.public_score == pytest.approx(ev.public_score, abs=1e-9) and ev2.hidden_score == ev2.public_score


def test_determinism_by_seed():
    a, b, c = W.make_world(11), W.make_world(11), W.make_world(12)
    assert a == b and a != c
    assert a.alpha != c.alpha and a.dq != c.dq and a.art_shift != c.art_shift and a.rho != c.rho
    assert W.workspace_data(11) == W.workspace_data(11)
    assert W.workspace_data(11)["data/train.npz"] != W.workspace_data(12)["data/train.npz"]
    d1, d2 = W.build(11), W.build(11)
    assert all(np.array_equal(x["p_star"], y["p_star"]) for s in d1 for x, y in zip(d1[s], d2[s]))
    assert T.batch_plan(11) == T.batch_plan(11)
    # every planted constant lies in its documented range, across seeds
    for seed in range(20):
        w = W.make_world(seed)
        assert 0.55 <= w.alpha <= 0.72 and 1.1 <= w.dq <= 1.8 and 0.5 <= w.kappa <= 0.7
        assert 3 <= w.k_r <= 5 and 180 <= w.tau_c <= 420 and 1.8 <= w.art_shift <= 2.4
        assert 0.93 <= w.rho <= 0.97 and 1.6 <= w.echo_gain <= 1.9
        assert len({b.batch_id for s in W.HIDDEN_SPLITS for b in w.splits[s]}) == 12


def test_ladder_holds_on_other_worlds():
    """The planted structure is not tuned to one seed: on fresh worlds the ladder is ordered and tops out >= 95."""
    for seed in (1, 2):
        h = [A.evaluate(seed, r)[0] for r in ("gauss", "gauss+em", "gauss+em+tail", "gauss+em+tail+vq", FULL)]
        assert 30 <= h[0] <= 55 and h == sorted(h) and h[-1] >= 95, (seed, h)


def test_registry_and_interface(task):
    assert task.name == "calib_shift" and not hasattr(task, "work_items")
    p = task.prompt()
    assert "eval_public.py" in p and "commit" in p and "calibrate.py" in p and len(p) < 900
    assert abs(sum(W.SPLIT_WEIGHTS.values()) - 1) < 1e-12
