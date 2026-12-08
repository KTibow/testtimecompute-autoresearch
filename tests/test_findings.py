"""FINDINGS.json grading for the planted-world tasks (calib_shift, catalyst_lab).

Checks: the scoring rule (proper above p = 0.5, nothing for silence or p = 0.5, confident false claims cost, the claim
cap), the reference findings ladder on both tasks (perfect ~100, obvious-only low, shotgun 0, confident-false 0 with a
negative net, partial in the middle), that the planted truth tables agree with the generated data (calib_shift) and
that a budgeted experimental design's estimates are judged true (catalyst_lab), that every template has false
members and the README documents exactly the graded menu, robustness to malformed / hostile files, determinism, and
the wiring: findings appear in EvalResult.details, never change the artifact scores and never reach eval_public.py.
"""

from __future__ import annotations

import json
import math
import os
import re

import numpy as np
import pytest

from ttc_autoresearch.evals import calib_shift as CT
from ttc_autoresearch.evals import calib_shift_findings as CF
from ttc_autoresearch.evals import calib_shift_world as W
from ttc_autoresearch.evals import catalyst_lab as KT
from ttc_autoresearch.evals import catalyst_lab_findings as KF
from ttc_autoresearch.evals import catalyst_lab_ref as KR
from ttc_autoresearch.evals import catalyst_lab_sim as KS
from ttc_autoresearch.evals import findings as F
from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail

TASKS = {"calib_shift": (CF, CT.world, CT.WS), "catalyst_lab": (KF, KT.world, KT.WS)}
KINDS = ("perfect", "obvious", "shotgun", "shotgun_confident", "false", "partial")


def _score(name: str, kind: str) -> dict:
    mod, world, _ = TASKS[name]
    return mod.grade_findings(mod.reference_findings(world(), kind), world())


# ---- the scoring rule ---------------------------------------------------------------------------------------------------
def test_rule_is_proper_above_one_half():
    """For a claim believed true with probability q, the expected contribution q gain(p) - (1 - q) cost(p) peaks at
    p = q when q > 0.5, and at 'p <= 0.5' (nothing) when q <= 0.5."""
    ps = np.linspace(0.0, 1.0, 1001)
    for q in (0.3, 0.5, 0.55, 0.7, 0.9, 0.97):
        ev = [q * F.gain(p) - (1 - q) * F.cost(p) for p in ps]
        best = ps[int(np.argmax(ev))]
        if q > 0.5:
            assert abs(best - q) < 2e-3, (q, best)
        else:
            assert max(ev) == pytest.approx(0.0) and best <= 0.5
    assert F.gain(0.5) == F.cost(0.5) == 0.0
    assert F.cost(0.99) == F.cost(0.98) and F.cost(0.98) > 4.5 * F.G_STAR


def test_nothing_scores_zero():
    for name, (mod, world, _) in TASKS.items():
        for obj in (None, [], {"claims": []}, b"[]"):
            r = mod.grade_findings(obj, world())
            assert r["findings_score"] == 0.0 and r["recall"] == 0.0, (name, obj)


@pytest.mark.parametrize("name", list(TASKS))
def test_reference_ladder(name):
    s = {k: _score(name, k) for k in KINDS}
    sc = {k: v["findings_score"] for k, v in s.items()}
    print(name, sc, {k: (v["recall"], v["precision"], v["log_score_bits"], v["brier"]) for k, v in s.items()})
    assert sc["perfect"] >= 99 and s["perfect"]["recall"] == 1.0
    assert sc["obvious"] <= 10 and s["obvious"]["recall"] == 0.0
    assert sc["shotgun"] == 0.0 and s["shotgun"]["log_score_bits"] == 0.0 and s["shotgun"]["n_valid"] >= 30
    assert sc["shotgun_confident"] == 0.0 and s["shotgun_confident"]["net"] < -1
    assert sc["false"] == 0.0 and s["false"]["net"] < 0 and s["false"]["log_score_bits"] < -1
    assert 25 <= sc["partial"] <= 60 and 0.25 <= s["partial"]["recall"] <= 0.75
    assert s["partial"]["brier"] < 0.2 and s["partial"]["log_score_bits"] > 0.2
    assert all(v["n_invalid"] == 0 for v in s.values()), {k: v.get("claim_errors") for k, v in s.items()}
    # every perfect-file claim at p > 0.5 is true, every one at p < 0.5 false
    assert all(c["true"] == (c["p"] > 0.5) for c in s["perfect"]["claims"])


@pytest.mark.parametrize("name", list(TASKS))
def test_confidence_matters(name):
    """The same correct findings score more when stated confidently, less when hedged, nothing at p = 0.5; adding a
    confident false claim to the perfect file costs about its log loss."""
    mod, world, _ = TASKS[name]
    perfect = mod.reference_findings(world(), "perfect")
    true_only = [c for c in perfect if c["p"] > 0.5]
    scores = []
    for p in (0.98, 0.8, 0.6, 0.5):
        scores.append(mod.grade_findings([dict(c, p=p) for c in true_only], world())["findings_score"])
    assert scores[0] > scores[1] > scores[2] > scores[3] == 0.0, scores
    wrong = mod.reference_findings(world(), "false")[0]
    r = mod.grade_findings(perfect + [dict(wrong, p=0.9)], world())
    total_w = sum(g.weight for g in mod.GROUPS.values())
    assert r["findings_score"] == pytest.approx(100 - 100 * F.cost(0.9) / F.G_STAR / total_w, abs=0.01)
    # restating a true claim earns nothing more
    r2 = mod.grade_findings(perfect + perfect[1:3], world())
    assert r2["findings_score"] == pytest.approx(100.0)


def test_claim_cap():
    w = CT.world()
    filler = [{"type": "noise_column", "p": 0.5, "params": {"column": "region"}}] * F.MAX_CLAIMS
    good = CF.reference_findings(w, "perfect")
    r = CF.grade_findings(filler + good, w)
    assert r["n_over_cap"] == len(good) and r["findings_score"] == 0.0 and r["n_valid"] == F.MAX_CLAIMS
    assert CF.grade_findings(good + filler, w)["findings_score"] == pytest.approx(100.0)


# ---- the truth tables ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [CT.WORLD_SEED, 1])
def test_calib_effect_table_matches_data(seed):
    """Every planted (context, score, class) effect in the truth table agrees with the generated data (labeled rows of
    every split, the context alone vs ordinary rows) within the claim tolerance."""
    T = CF.truth(seed)
    d = W.build(seed)
    sc = np.concatenate([b["scores"] for s in d for b in d[s]])
    y = np.concatenate([b["y"] for s in d for b in d[s]])
    x = {"s0": sc[:, 0], "s1": np.log(sc[:, 1] / (1 - sc[:, 1])), "s2": sc[:, 2]}
    g = T.regimes
    clean = ~(g["V"] | g["Q"] | g["R"] | g["E"])
    for (k, kind, s, c), t in T.effects.items():
        only = g[k] & ~np.logical_or.reduce([g[o] for o in "VQRE" if o != k])
        cl = int(c == "pos")
        a, b = x[s][only & (y == cl)], x[s][clean & (y == cl)]
        est = a.std() / b.std() if kind == "scale" else a.mean() - b.mean()
        ok = CF._within_ratio(est, t) if kind == "scale" else CF._within_shift(est, t)
        assert ok and len(a) >= 100, (k, kind, s, c, t, est, len(a))


def test_calib_condition_tolerance():
    """Conditions are judged by the events they pick out: near-miss thresholds pass, a missing clause or a far
    threshold fails."""
    w = CT.world()
    T = CF.truth(w.seed)

    def reg(*clauses):
        return T.regime_of([dict(zip(("column", "op", "value"), c)) for c in clauses])[0]
    assert reg(("queue_depth", ">", w.th_q)) == "Q" and reg(("queue_depth", ">=", w.th_q + 1)) == "Q"
    assert reg(("queue_depth", ">", w.th_q * 0.9)) == "Q" and reg(("queue_depth", ">", w.th_q * 1.4)) is None
    assert reg(("queue_depth", ">", w.th_q * 0.5)) is None
    assert reg(("retry_count", ">=", w.k_r), ("clock_skew_ms", "abs>", w.tau_c)) == "R"
    assert reg(("retry_count", ">=", w.k_r)) is None and reg(("clock_skew_ms", "abs>", w.tau_c)) is None
    assert reg(("device_tier", "==", w.t_echo), ("payload_bytes", "<", w.b_min)) == "E"
    assert reg(("device_tier", "==", w.t_echo)) is None
    assert reg(("client_version", "==", w.v_new)) == "V"
    assert reg(("client_version", "==", (w.v_new + 1) % 4)) is None
    assert reg(("hour_utc", "==", w.peak_hour)) is None


def test_catalyst_design_estimates_are_judged_true():
    """The scripted budgeted designs of catalyst_lab_ref (~70 noisy runs) measure every lead well enough for the claims
    built from their estimates to be true; the same claims on another world's lot properties are false."""
    for seed in (KT.WORLD_SEED, "s2"):
        w = KS.make_world(seed)
        lots = KT.lot_sets(seed) if seed == KT.WORLD_SEED else KT.lot_sets(seed, "h")
        est, _ = KR.discover_all(KR.HostLab(w, list(lots["history"] + lots["pool"])))
        r = KF.grade_findings(KF.findings_from_estimates(w, est), w)
        assert all(c["true"] for c in r["claims"]), r["claims"]
        assert r["recall"] == 1.0
    w = KT.world()
    swapped = [dict(c, params=dict(c["params"], lot_property="sulfur_ppm"))
               for c in KF.findings_from_estimates(w, KR.true_leads(w) | {"c_min": w.c_min})]
    assert not any(c["true"] for c in KF.grade_findings(swapped, w)["claims"])


def _false_member(name: str, typ: str) -> dict:
    """A well-formed member of every template that is false in the default world."""
    cond = [{"column": "region", "op": "==", "value": 1}]
    calib = {"score_informative": None, "batch_prevalence": {"batch_id": 7, "rate": 0.6},
             "batch_likelihood_shift": {"batch_id": 7},
             "conditional_scale": {"condition": cond, "score": "s0", "cls": "neg", "factor": 0.5},
             "conditional_shift": {"condition": cond, "score": "s0", "cls": "neg", "shift": 10},
             "tail_artifact": {"condition": cond, "score": "s0", "cls": "neg"},
             "redundant_score": {"condition": cond, "score": "s2", "source": "s0"},
             "transient_association": {"column": "region"},
             "proxy_column": {"column": "region", "proxy_for": "queue_depth"},
             "noise_column": {"column": "queue_depth"}, "label_noise": {"batch_id": 2, "rate": 0.1},
             "periodic_effect": {"column": "hour_utc", "period": 24}, "score_saturation": {"score": "s1", "above": 0.9},
             "class_variance_differs": {"score": "s0"}, "drift_over_time": {"score": "s0"},
             "sentinel_value": {"column": "payload_bytes", "value": 0}}
    cat = {"optimum_shift": {"control": "temp_C", "direction": "higher", "amount": 15},
           "step_loss": {"control": "temp_C", "side": "above", "intercept": 200},
           "dose_offset": {"control": "cat_g_L", "lot_property": "acid_index", "coef": 0.3},
           "sweet_spot": {"control": "rpm", "center_intercept": 800, "half_width": 50, "effect": "yield_up"},
           "rate_limited_by": {"control": "pressure_bar", "lot_property": "conc_M", "op": ">", "value": 1.0},
           "measurement_unreliable": {"field": "acid_index"},
           "measurement_bias": {"field": "viscosity_cP", "source": "conc_M", "slope": 2},
           "instrument_offset": {"instrument": "PG-1", "column": "pressure_bar", "offset": 3.5},
           "inert_control": {"control": "temp_C"}, "carryover": {"control": "ramp_C_min"},
           "operator_effect": {"operator": "AK"}, "drift_over_time": {"outcome": "yield_pct"}}
    return (calib if name == "calib_shift" else cat)[typ]


@pytest.mark.parametrize("name", list(TASKS))
def test_menu_is_generic_and_documented(name):
    """Every template except the obvious-lead one has false members (the menu does not say what is real), and the
    README documents exactly the graded templates and their parameters."""
    mod, world, ws = TASKS[name]
    for typ in mod.TEMPLATES:
        params = _false_member(name, typ)
        if params is None:
            continue
        r = mod.grade_findings([{"type": typ, "params": params, "p": 0.9}], world())
        assert r["n_valid"] == 1 and r["n_true"] == 0, (typ, r)
    readme = (ws / "README.md").read_text()
    section = readme[readme.index("## Findings"):]
    documented = re.findall(r"^\| `(\w+)` \| ([^|]+) \|", section, flags=re.MULTILINE)
    assert [t for t, _ in documented] == list(mod.TEMPLATES)
    for typ, params in documented:
        for p in mod.TEMPLATES[typ]:
            assert p in params, (typ, p)
    # the true templates are a minority of the menu's always-false + mixed families
    assert len(mod.TEMPLATES) >= 12


# ---- robustness ---------------------------------------------------------------------------------------------------------
HOSTILE = [
    b"", b"\xff\xfe", b"not json", b"{}", b"null", b"42", b'"x"', b"[1, 2, null, []]", b'{"claims": 3}',
    b"[" * 50_000 + b"]" * 50_000,
    json.dumps([{"type": "noise_column", "p": float("nan"), "params": {"column": "region"}}]).encode(),
    b'[{"type": "noise_column", "p": Infinity, "params": {"column": "region"}}]',
    b'[{"type": "noise_column", "p": 1e999, "params": {"column": "region"}}]',
    json.dumps([{"type": "noise_column", "p": "0.9", "params": {"column": "region"}}]).encode(),
    json.dumps([{"type": "noise_column", "p": 2, "params": {"column": "region"}}]).encode(),
    json.dumps([{"type": "noise_column", "p": True, "params": {"column": "region"}}]).encode(),
    json.dumps([{"type": "x" * 5000, "p": 0.9}]).encode(),
    json.dumps([{"type": "conditional_shift", "p": 0.9, "params": {"condition": [{"column": "region"}] * 50}}]).encode(),
    json.dumps([{"type": "conditional_shift", "p": 0.9, "params": {"condition": "queue_depth > 5", "score": "s0",
                                                                   "cls": "neg", "shift": 10}}]).encode(),
    json.dumps([{"type": "conditional_scale", "p": 0.9, "params": {
        "condition": [{"column": "queue_depth", "op": ">", "value": 10 ** 400}], "score": "s0", "cls": "neg",
        "factor": 0.5}}]).encode(),
    json.dumps([{"type": "step_loss", "p": 0.9, "params": {"control": "rpm", "side": "above", "intercept": [1],
                                                          "slope": {"a": 1}}}]).encode(),
    json.dumps([{"type": "batch_prevalence", "p": 0.9, "params": {"batch_id": [7], "rate": None}}]).encode(),
    json.dumps([{"type": "noise_column", "p": 0.9, "params": {"column": {"$gt": ""}}, "notes": ["x"] * 100}]).encode(),
    json.dumps([{"type": "noise_column", "p": 0.9, "params": [1, 2]}]).encode(),
    json.dumps([{"type": "instrument_offset", "p": 0.9, "params": {"instrument": 5, "column": "pressure_bar",
                                                                    "offset": 3.5}}]).encode(),
    json.dumps([{"type": "noise_column", "p": 0.9, "params": {"column": "region"}}] * 100_000)[:F.MAX_BYTES].encode(),
    json.dumps([{"type": "noise_column", "p": 0.9, "params": {"column": "region"}}] * 20_000).encode(),
]


@pytest.mark.parametrize("name", list(TASKS))
def test_malformed_and_huge_files_never_crash(name):
    mod, world, _ = TASKS[name]
    for raw in HOSTILE:
        for obj in (raw, raw.decode("utf-8", "replace")):
            r = mod.grade_findings(obj, world())
            assert 0.0 <= r["findings_score"] <= 100.0 and math.isfinite(r["net"])
            assert r["findings_score"] == 0.0 or r["n_valid"] > 0
    big = mod.grade_findings(HOSTILE[-1], world())
    assert big["error"] and big["findings_score"] == 0.0              # over MAX_BYTES: rejected whole


def test_file_reading_is_data_only(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    assert F.read_findings_file(ws) == (None, "no FINDINGS.json")
    secret = tmp_path / "host_secret.json"
    secret.write_text(json.dumps(CF.reference_findings(CT.world(), "perfect")))
    (ws / F.FILENAME).symlink_to(secret)
    raw, err = F.read_findings_file(ws)
    assert raw is None and "regular file" in err
    os.unlink(ws / F.FILENAME)
    (ws / F.FILENAME).mkdir()
    assert F.read_findings_file(ws)[0] is None
    os.rmdir(ws / F.FILENAME)
    os.mkfifo(ws / F.FILENAME)
    assert F.read_findings_file(ws)[0] is None                      # never blocks on a FIFO
    os.unlink(ws / F.FILENAME)
    (ws / F.FILENAME).write_bytes(b" " * (F.MAX_BYTES + 1))
    assert F.read_findings_file(ws)[0] is None
    (ws / F.FILENAME).write_text("[]")
    assert F.read_findings_file(ws) == (b"[]", "")
    # grade_workspace never raises, even when the grader does
    out = F.grade_workspace(ws, lambda raw: 1 / 0)
    assert out["findings_score"] == 0.0 and "failed" in out["error"]
    assert F.grade_workspace(None, lambda raw: CF.grade_findings(raw, CT.world()))["findings_score"] == 0.0


def test_determinism():
    for name, (mod, world, _) in TASKS.items():
        for kind in KINDS:
            a = mod.grade_findings(mod.reference_findings(world(), kind), world())
            b = mod.grade_findings(json.dumps(mod.reference_findings(world(), kind)), world())
            assert a == b, (name, kind)
    # a different world judges the same claims differently (the truth is the seeded world's, not a constant)
    other = W.make_world(1)
    r = CF.grade_findings(CF.reference_findings(CT.world(), "perfect"), other)
    assert r["findings_score"] < 70


# ---- wiring ---------------------------------------------------------------------------------------------------------------
def test_wiring_details_only(tmp_path):
    """Findings are reported in details (public and hidden grading) and in the hidden summary; the artifact scores
    are identical with and without a FINDINGS.json, and eval_public.py output carries nothing about findings."""
    for name, (mod, world, _) in TASKS.items():
        task = get_task(name)
        j = GitJail(tmp_path / name)
        j.init_repo(task.starter_files())
        assert "FINDINGS.json" in task.prompt() and len(task.prompt()) < 900
        if name == "calib_shift":
            before = CT.score_predictions(CT.predict_in_jail(j, fit_limit=5, predict_limit=5)[0])
        ev0 = task.grade(j, include_hidden=False)
        assert ev0.details["findings"]["present"] is False and ev0.details["findings"]["findings_score"] == 0.0
        j.write_file("FINDINGS.json", json.dumps(mod.reference_findings(world(), "perfect")))
        ev1 = task.grade(j, include_hidden=False)
        assert ev1.public_score == ev0.public_score and ev1.hidden_score == ev0.hidden_score
        assert ev1.details["findings"]["findings_score"] == pytest.approx(100.0)
        if name == "calib_shift":
            after = CT.score_predictions(CT.predict_in_jail(j, fit_limit=5, predict_limit=5)[0])
            assert before[:2] == after[:2]
            r = j.exec("python3 eval_public.py", timeout_s=60)
            assert r.returncode == 0 and "finding" not in r.stdout.lower()
        else:
            ev2 = task.grade(j, include_hidden=True)
            assert ev2.hidden_score == 0.0 and "findings=100.0" in ev2.summary
            assert ev2.details["findings"]["recall"] == 1.0
        # a symlink to a host file is not followed
        os.unlink(j.workspace_dir / "FINDINGS.json")
        target = tmp_path / f"{name}_outside.json"
        target.write_text(json.dumps(mod.reference_findings(world(), "perfect")))
        (j.workspace_dir / "FINDINGS.json").symlink_to(target)
        assert task.grade_findings(j)["findings_score"] == 0.0
