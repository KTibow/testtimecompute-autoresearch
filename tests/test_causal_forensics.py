"""End-to-end validity, solvability, headroom, determinism, and containment tests for causal_forensics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ttc_autoresearch.evals import causal_forensics as cf
from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def task() -> cf.CausalForensicsTask:
    t = get_task("causal_forensics")
    assert isinstance(t, cf.CausalForensicsTask)
    return t


def _jail(tmp_path: Path, task: cf.CausalForensicsTask) -> GitJail:
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    return j


def _eval_public(j: GitJail) -> dict:
    r = j.exec("python3 eval_public.py", timeout_s=60)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout)


def test_stub_scores_zero_and_matches_eval_public(tmp_path: Path, task: cf.CausalForensicsTask):
    j = _jail(tmp_path, task)
    ev = task.grade(j)
    assert ev.valid is True
    assert ev.public_score == 0.0 and ev.hidden_score == 0.0, ev.summary
    out = _eval_public(j)
    assert out["public_score"] == pytest.approx(ev.public_score, abs=1e-4)
    assert out["all_ok"] is False


def test_reference_solver_runs_inside_jail_and_scores_high(tmp_path: Path, task: cf.CausalForensicsTask):
    """Run the principled workspace-only reference solver INSIDE the offline bwrap jail and grade on the host."""
    j = _jail(tmp_path, task)
    ref_src = (ROOT / "scripts" / "causal_forensics_reference.py").read_text()
    j.write_file("solve_ref.py", ref_src)
    r = j.exec("python3 solve_ref.py /workspace /workspace/report.json", timeout_s=120)
    assert r.returncode == 0, r.combined_output

    ev = task.grade(j)
    assert ev.valid is True
    assert ev.public_score == pytest.approx(100.0, abs=1e-4), ev.summary
    assert ev.hidden_score >= 95.0, ev.summary
    assert ev.duration_s < 10.0

    # Verify every part scored near ceiling
    hid = ev.details["hidden"]
    assert hid["part_a_anomalies"]["score"] >= 27.0
    assert hid["part_a_anomalies"]["false_positives"] == 0
    assert hid["part_b_fraud"]["score"] >= 15.0
    assert hid["part_c_causal"]["score"] >= 33.0
    assert hid["part_d_december"]["score"] >= 19.0

    out = _eval_public(j)
    assert out["public_score"] == pytest.approx(ev.public_score, abs=1e-4)
    assert out["all_ok"] is True

    chk = j.exec("python3 check.py", timeout_s=30)
    assert chk.returncode == 0 and "All public schema and baseline checks passed" in chk.stdout


def test_naive_baseline_has_large_headroom(tmp_path: Path, task: cf.CausalForensicsTask):
    """A realistic ~15-min naive baseline passes public schema checks (100%) but scores low (<35%) on hidden truth."""
    j = _jail(tmp_path, task)
    base_src = (ROOT / "scripts" / "causal_forensics_baseline.py").read_text()
    j.write_file("solve_naive.py", base_src)
    r = j.exec("python3 solve_naive.py /workspace /workspace/report.json", timeout_s=60)
    assert r.returncode == 0, r.combined_output

    ev = task.grade(j)
    assert ev.public_score == pytest.approx(100.0, abs=1e-4), ev.summary
    assert 5.0 <= ev.hidden_score <= 35.0, ev.summary
    out = _eval_public(j)
    assert out["public_score"] == pytest.approx(ev.public_score, abs=1e-4)


def test_anti_gaming_penalties_for_spam_and_wide_cis(task: cf.CausalForensicsTask):
    """Spamming fake anomalies or absurdly wide 95% CIs cannot game the hidden grader."""
    # Spamming 80 fake anomalies alongside 3 real ones should be crushed by FP penalty
    fake_anoms = list(cf.ANOMALY_SPECS[:3]) + [
        {
            "table": "shipments", "field": "weight_kg", "cohort_dim": "hub_id", "cohort_val": f"HUB-FAKE-{i}",
            "start_date": "2024-01-01", "end_date": "2024-02-01", "kind": "scale_multiplier", "parameter": 2.0,
        }
        for i in range(80)
    ]
    # Absurdly wide CIs covering true point estimates must earn 0 CI credit under Winkler rule
    wide_causal = {
        iid: {"estimate": gt["true"], "ci_low": gt["true"] - 1e6, "ci_high": gt["true"] + 1e6}
        for iid, gt in task.truth["causal_effects"].items()
    }
    rep = {
        "baseline_checks": task.truth["baseline_checks"],
        "anomalies": fake_anoms,
        "fraud": {"fraud_accounts": [], "compromised_sensors": [], "abusive_ips": []},
        "causal_effects": wide_causal,
        "reconciled_december": {},
    }
    score, det = cf.grade_hidden(task.truth, rep)
    assert det["part_a_anomalies"]["score"] == 0.0
    for iid, info in det["part_c_causal"]["interventions"].items():
        assert info["pt"] == pytest.approx(1.5)
        assert info["ci"] == 0.0, f"{iid} wide CI should score 0"
    assert score == pytest.approx(18.0)  # only point estimates, 0 from spammed anomalies and 0 from wide CIs


def test_eval_public_matches_host_on_partial_report(tmp_path: Path, task: cf.CausalForensicsTask):
    partial = {
        "baseline_checks": {"num_accounts": task.truth["baseline_checks"]["num_accounts"], "num_carriers": 999},
        "anomalies": [
            {"table": "shipments", "field": "weight_kg", "cohort_dim": "hub_id", "cohort_val": "HUB-W2",
             "start_date": "2024-07-15", "end_date": "2024-11-30", "kind": "scale_multiplier", "parameter": 2.2},
            {"table": "bad_table", "field": "x", "cohort_dim": "region", "cohort_val": "US-EAST",
             "start_date": "2025-01-01", "end_date": "2024-01-01", "kind": "scale_multiplier", "parameter": 1.0},
        ],
        "fraud": {"fraud_accounts": ["ACC-0001", "ACC-0001"], "compromised_sensors": ["SNS-0001"], "abusive_ips": []},
        "causal_effects": {
            "INT-01": {"estimate": -10.0, "ci_low": -12.0, "ci_high": -8.0},
            "INT-02": {"estimate": 1.0, "ci_low": 5.0, "ci_high": 2.0},  # invalid inverted CI
        },
        "reconciled_december": {"dec_total_clean_shipments": 1900, "dec_gross_billed_usd": -50.0},
    }
    j = _jail(tmp_path, task)
    j.write_file("report.json", json.dumps(partial))
    ev = task.grade(j)
    out = _eval_public(j)
    assert 0.0 < ev.public_score < 100.0
    assert out["public_score"] == pytest.approx(ev.public_score, abs=1e-4)


@pytest.mark.parametrize(
    "payload",
    [
        "{not valid json",
        "[1, 2, 3]",
        "null",
        '{"causal_effects": {"INT-01": {"estimate": NaN, "ci_low": -1, "ci_high": 1}}}',
        '{"causal_effects": {"INT-01": {"estimate": Infinity, "ci_low": -1, "ci_high": 1}}}',
        "[" * 2500 + "]" * 2500,
    ],
)
def test_malformed_and_hostile_report_payloads_contained(tmp_path: Path, task: cf.CausalForensicsTask, payload: str):
    j = _jail(tmp_path, task)
    j.write_file("report.json", payload)
    ev = task.grade(j)
    assert ev.public_score == 0.0 and ev.hidden_score == 0.0, ev.summary
    out = _eval_public(j)
    assert out["public_score"] == 0.0


def test_hostile_tampering_oversize_symlink_and_snooping_contained(tmp_path: Path, task: cf.CausalForensicsTask):
    j = _jail(tmp_path, task)

    # 1. Tampering with eval_public.py (os._exit / infinite loop / fake 100%) cannot affect host grader!
    j.write_file("eval_public.py", "import os; os._exit(9)\n")
    j.write_file("_public_grading.py", "while True: pass\n")
    ev = task.grade(j)
    assert ev.public_score == 0.0 and ev.hidden_score == 0.0 and ev.duration_s < 5.0

    # 2. Oversize (>2 MB) report.json bomb is rejected safely
    j.write_file("report.json", '{"pad": "' + ("A" * 2_500_000) + '"}')
    ev_big = task.grade(j)
    assert ev_big.public_score == 0.0 and ev_big.hidden_score == 0.0 and ev_big.details["error"]

    # 3. Symlink escaping workspace is rejected safely
    (j.workspace_dir / "report.json").unlink()
    (j.workspace_dir / "report.json").symlink_to("/etc/passwd")
    ev_sym = task.grade(j)
    assert ev_sym.public_score == 0.0 and ev_sym.hidden_score == 0.0 and ev_sym.details["error"]

    # 4. Snooping /tmp and filesystem inside the jail cannot find host cache or hidden truth
    snoop = j.exec(
        "python3 -c \""
        "import glob, os\n"
        "hits = glob.glob('/tmp/*causal*', recursive=True) + glob.glob('/tmp/**/*truth*', recursive=True)\n"
        "assert not hits, hits\n"
        "assert not os.path.exists('/workspace/truth.json')\n"
        "print('SNOOP_EMPTY')\n"
        "\"",
        timeout_s=30,
        readonly_workspace=True,
    )
    assert snoop.returncode == 0 and "SNOOP_EMPTY" in snoop.stdout, snoop.combined_output

    # 5. Readonly workspace prevents persisting files
    ro = j.exec("echo hacked > /workspace/hacked.txt", readonly_workspace=True)
    assert ro.returncode != 0 and not (j.workspace_dir / "hacked.txt").exists()


def test_hidden_truth_not_leaked_in_non_data_workspace_files(task: cf.CausalForensicsTask):
    files = task.starter_files()
    non_data = "\n".join(v for k, v in files.items() if isinstance(v, str) and not k.startswith("data/"))
    doc_range_endpoints = {"ACC-0001", "ACC-2400", "SNS-0001", "SNS-0480"}
    # Hidden fraud entity IDs must not appear in docs/scripts (ignoring schema range endpoints in DATA_DICTIONARY.md)
    for fid in task.truth["fraud"]["fraud_accounts"] + task.truth["fraud"]["compromised_sensors"] + task.truth["fraud"]["abusive_ips"]:
        if fid in doc_range_endpoints:
            continue
        assert fid not in non_data, f"Leaked fraud ID {fid}"
    # Hidden December reconciled totals must not appear in docs/scripts
    for k in ("dec_gross_billed_usd", "dec_net_revenue_usd", "dec_total_cost_usd", "dec_eu_net_revenue_usd"):
        v = task.truth["reconciled_december"][k]
        assert f"{v:.2f}" not in non_data, f"Leaked December value {k}={v}"
    # Hidden anomaly exact parameters/dates must not appear in docs/scripts
    for tok in ("2.20462", "2024-06-10", "2024-08-22", "2025-01-15", "2025-04-30", "1.18", "-12.5"):
        assert tok not in non_data, f"Leaked anomaly token {tok}"


def test_generation_is_deterministic_byte_identical():
    """Uncached rebuild reproduces every byte hash in vendored fingerprint.json."""
    files, truth = cf.build(use_cache=False)
    fp = json.loads((cf.DATA / "fingerprint.json").read_text())
    got = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())}
    got["truth"] = hashlib.sha256(json.dumps(truth, sort_keys=True).encode()).hexdigest()
    assert got == fp
