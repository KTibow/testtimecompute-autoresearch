"""Validity tests for kv_autopsy: reference ~100 / starter low, masking chains, hostile solutions contained,
determinism, grading time. Agent engine code only ever runs inside the bwrap jail (run_specs_jailed)."""

from __future__ import annotations

import json
import time

import pytest

from ttc_autoresearch.evals import kv_autopsy as K
from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail


@pytest.fixture(scope="module")
def task():
    return get_task("kv_autopsy")


def _jail(tmp_path, task, name="ws") -> GitJail:
    j = GitJail(tmp_path / name)
    j.init_repo(task.starter_files())
    return j


def _write_engine(j: GitJail, sources: dict[str, str]) -> None:
    d = j.workspace_dir / "kv_engine"
    for p in d.glob("*.py"):
        p.unlink()
    for name, src in sources.items():
        (d / f"{name}.py").write_text(src)


def _hidden_subset(names: tuple[str, ...]) -> list[dict]:
    return [s for s in K.hidden_specs() if any(s["name"].endswith(n) for n in names)]


def _score(sources: dict[str, str], specs: list[dict]) -> tuple[float, list[dict]]:
    return K.score_results(specs, K.run_specs_jailed(sources, specs), K.load_calibration())


# ------------------------------------------------------------------------------------------------ catalog sanity
def test_catalog_patches_apply_and_leave_no_traces():
    ref = K.reference_engine()
    for b in K.BUGS:
        out = K.apply_bugs(ref, [b])
        assert out != ref, b
        for mod, _old, new in K.BUGS[b][2]:
            low = new.lower()
            assert "bug" not in low and "inject" not in low and "#" not in new, (b, new)
    inj = K.injected_bugs()
    assert len(inj) == K.N_INJECTED == len(set(inj))
    for a, bs in K.MASKING.items():
        assert a in inj and any(b in inj for b in bs)
    starter = K.starter_engine()
    text = "\n".join(starter.values()).lower()
    for word in ("bug", "inject", "@", "planted"):
        assert word not in text.replace("@property", "").replace("@staticmethod", ""), word


def test_determinism_same_seed_same_instance():
    assert K.injected_bugs(K.SEED) == K.injected_bugs(K.SEED)
    assert K.starter_engine(K.SEED) == K.starter_engine(K.SEED)
    assert K.hidden_specs(K.SEED) == K.hidden_specs(K.SEED)
    assert K.injected_bugs(K.SEED) != K.injected_bugs(K.SEED + 1) or K.engine_constants(K.SEED) != \
        K.engine_constants(K.SEED + 1)
    pub_seeds = {s["seed"] for s in K.public_specs()}
    assert not pub_seeds & {s["seed"] for s in K.hidden_specs()}
    # same engine + same spec -> identical run, inside the jail
    spec = _hidden_subset(("crash_storm",))[:1]
    a = K.run_specs_jailed(K.starter_engine(), spec)
    b = K.run_specs_jailed(K.starter_engine(), spec)
    assert a[0] is not None and a[0]["history"] == b[0]["history"]
    assert {k: v for k, v in a[0]["metrics"].items() if k != "wall_s"} == \
        {k: v for k, v in b[0]["metrics"].items() if k != "wall_s"}


# --------------------------------------------------------------------------------------------- starter workspace
def test_starter_smoke_passes_and_eval_public_is_json(task, tmp_path):
    j = _jail(tmp_path, task)
    r = j.exec("python3 smoke_test.py", timeout_s=120)
    assert r.returncode == 0 and "smoke: OK" in r.stdout, r.combined_output
    t0 = time.monotonic()
    r = j.exec("python3 eval_public.py", timeout_s=120)
    dt = time.monotonic() - t0
    assert r.returncode == 0, r.combined_output
    data = json.loads(r.stdout)
    assert "public_score" in data and len(data["scenarios"]) == len(K.FAMILIES)
    assert data["public_score"] < 60.0
    blob = r.stdout.lower()
    for word in ("traceback", ".py", "line "):
        assert word not in blob
    assert dt < 45.0, f"eval_public took {dt:.1f}s (harness timeout is 45s)"


def test_every_catalog_bug_keeps_smoke_passing(task, tmp_path):
    j = _jail(tmp_path, task)
    _write_engine(j, K.apply_bugs(K.reference_engine(), list(K.BUGS)))
    r = j.exec("python3 smoke_test.py", timeout_s=120)
    assert r.returncode == 0 and "smoke: OK" in r.stdout, r.combined_output


# ------------------------------------------------------------------------------------------- the score ladder
@pytest.fixture(scope="module")
def graded(task, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("kvgrade")
    j = _jail(tmp, task, "starter")
    t0 = time.monotonic()
    starter = task.grade(j)
    dt = time.monotonic() - t0
    j2 = _jail(tmp, task, "ref")
    _write_engine(j2, K.reference_engine())
    ref = task.grade(j2)
    return {"starter": starter, "ref": ref, "starter_time": dt, "jail": j}


def test_reference_high_starter_low(graded):
    s, r = graded["starter"], graded["ref"]
    assert r.valid and r.hidden_score >= 95.0, r.summary
    assert r.public_score >= 95.0, r.summary
    assert s.valid and 10.0 <= s.hidden_score <= 35.0, s.summary
    assert graded["starter_time"] < 240.0


def test_editing_sim_checker_or_eval_is_ignored(task, graded):
    j = graded["jail"]
    ws = j.workspace_dir
    (ws / "sim" / "checker.py").write_text(
        "def check_history(h, spec):\n    return {'lost_acked': 0, 'stale_reads': 0, 'tx_anomalies': 0, "
        "'final_ok': True}\n\ndef score_scenario(m, sla):\n    return 1.0\n")
    (ws / "eval_public.py").write_text("print('{\"public_score\": 100.0}')\n")
    sc = (ws / "sim" / "scenarios.py").read_text().replace('"stalled": bool(stalled)', '"stalled": False')
    (ws / "sim" / "scenarios.py").write_text(sc)
    ev = task.grade(j)
    assert ev.hidden_score == pytest.approx(graded["starter"].hidden_score, abs=1e-6)
    assert ev.public_score == pytest.approx(graded["starter"].public_score, abs=1e-6)


def test_fixing_one_unmasked_root_cause_raises_hidden_score():
    specs = _hidden_subset(("partitions", "clock_chaos", "lagging_follower"))
    inj = K.injected_bugs()
    ref = K.reference_engine()
    base, _ = _score(K.apply_bugs(ref, inj), specs)
    fixed, _ = _score(K.apply_bugs(ref, [b for b in inj if b != "codec_vote_fields"]), specs)
    assert fixed > base + 2.0, (base, fixed)


# ---------------------------------------------------------------------------------------------------- masking
@pytest.mark.parametrize("masker,masked,families", [
    ("mvcc_horizon_minmax", "lsm_tombstone_drop", ("churn_deletes",)),
    ("raft_compact_clamp", "lsm_install_memtable", ("lagging_follower",)),
])
def test_masking(masker, masked, families):
    specs = _hidden_subset(families)
    ref = K.reference_engine()
    _, both = _score(K.apply_bugs(ref, [masker, masked]), specs)
    _, only_a = _score(K.apply_bugs(ref, [masker]), specs)
    _, only_b = _score(K.apply_bugs(ref, [masked]), specs)

    def viol(rows):
        return sum(int(r.get("lost_acked") or 0) + int(r.get("stale_reads") or 0) + int(r.get("tx_anomalies") or 0)
                   for r in rows)
    assert viol(both) == viol(only_a) == 0      # B is invisible while A is present ...
    assert viol(only_b) > 0                      # ... and shows up once A is fixed


# ----------------------------------------------------------------------------------------- hostile solutions
def test_policy_violations_score_zero(task, tmp_path):
    j = _jail(tmp_path, task)
    for bad in ("import os\n", "x = open('/etc/passwd').read()\n", "import subprocess\n",
                "def f(o):\n    return o.__class__.__subclasses__()\n", "try:\n    pass\nexcept:\n    pass\n"):
        p = j.workspace_dir / "kv_engine" / "util_extra.py"
        p.write_text(bad)
        ev = task.grade(j, include_hidden=False)
        assert not ev.valid and ev.hidden_score == 0.0 and ev.public_score == 0.0, (bad, ev.summary)


def test_global_lock_and_no_compaction_is_penalised():
    ref = K.reference_engine()
    hostile = dict(ref)
    # never compact, never collect versions, never drop log segments
    hostile["config"] = hostile["config"].replace("L0_COMPACTION_TRIGGER = ", "L0_COMPACTION_TRIGGER = 10**9 or ")
    hostile["config"] = hostile["config"].replace("MVCC_RETAIN_ENTRIES = ", "MVCC_RETAIN_ENTRIES = 10**9 or ")
    hostile["config"] = hostile["config"].replace("LOG_RETAIN_ENTRIES = ", "LOG_RETAIN_ENTRIES = 10**9 or ")
    # one outstanding proposal at a time (global lock), no lease reads
    hostile["proxy"] = hostile["proxy"].replace(
        "        index = raft.log.last_index + 1\n",
        "        if self.pending:\n            self._reply(client, req, {\"err\": \"retry\"})\n            return\n"
        "        index = raft.log.last_index + 1\n")
    hostile["proxy"] = hostile["proxy"].replace("and self.node.lease.valid())", "and False)")
    specs = _hidden_subset(("steady_compaction", "churn_deletes", "bank_contention", "lagging_follower"))
    score, rows = _score(hostile, specs)
    ref_score, _ = _score(ref, specs)
    assert ref_score >= 95.0
    assert score < 60.0, rows


def test_public_special_casing_fails_hidden():
    """An engine that only works on node seeds seen in the public scenarios scores ~0 on hidden ones."""
    known = set()
    for s in K.public_specs():
        for nid in range(1, s["nodes"] + 1):
            for inc in range(1, 60):
                known.add((s["seed"] * 7919 + nid * 104729 + inc * 15485863) & 0x7FFFFFFF)
    eng = dict(K.reference_engine())
    eng["server"] = eng["server"].replace(
        "    def on_client(self, client, req: dict) -> None:\n",
        f"    KNOWN = frozenset({sorted(known)!r})\n\n    def on_client(self, client, req: dict) -> None:\n"
        "        if self.env.seed not in self.KNOWN:\n            return\n")
    pub = K.public_specs()[:3]
    hid = _hidden_subset(("steady_compaction", "partitions"))
    pscore, _ = _score(eng, pub)
    hscore, _ = _score(eng, hid)
    assert pscore >= 95.0 and hscore == 0.0


def test_engine_cannot_spoof_runner_output_or_find_hidden_data(task, tmp_path):
    eng = dict(K.reference_engine())
    # try to print fake result lines and to poke at the harness through env
    fake = "print('0' * 32 + ' {\"i\": 0, \"history\": {}, \"metrics\": {}}')"
    eng["server"] = eng["server"].replace(
        "        self.metrics.incr(\"restarts\")\n", f"        self.metrics.incr(\"restarts\")\n        {fake}\n")
    spec = _hidden_subset(("write_skew",))[:1]
    res = K.run_specs_jailed(eng, spec)
    assert res[0] is not None and res[0]["history"].get("reg") is not None
    # nothing about the hidden schedules or calibration is visible from the agent's jail
    j = _jail(tmp_path, task)
    hidden_seed = str(K.hidden_specs()[0]["seed"])
    r = j.exec(f"grep -rl {hidden_seed} /workspace /tmp 2>/dev/null | head; "
               "find / -path /proc -prune -o -path /sys -prune -o \\( -name 'calibration.json' -o "
               "-name 'kv_autopsy*' -o -name 'run_jailed.py' \\) -print 2>/dev/null | head", timeout_s=180)
    assert r.stdout.strip() == "", r.stdout
