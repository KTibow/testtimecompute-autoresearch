"""Benchmark v2 plumbing (prereg addendum 19b): shared context cap for single-agent runs, clean context-cap stops count
as finished, failed runs count as missing reports, invented vs mis-specified false-claim split."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import ttc_autoresearch.harness.methods as methods_mod
from test_swarm_ledger import LedgerTask

ROOT = Path(__file__).resolve().parents[1]


def _run_exp():
    spec = importlib.util.spec_from_file_location("run_exp_under_test_v2", ROOT / "scripts" / "run_exp.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reasoning_ctx_spec_and_cap_reach_the_session(tmp_path, monkeypatch):
    seen = {}

    def fake_session(**kw):
        seen.update(kw)
        return {"stop_reason": "context_cap", "turns": 3, "final_text": ""}

    monkeypatch.setattr(methods_mod, "run_agent_session", fake_session)
    s = methods_mod.run_reasoning_effort(None, LedgerTask(), "m", tmp_path / "run", "r", effort="high",
                                         max_context_tokens=120_000)
    assert seen["max_context_tokens"] == 120_000 and s["method"] == "reasoning_high_ctx120k"
    assert s["config"]["max_context_tokens"] == 120_000 and s["stop_reason"] == "context_cap"

    got = []
    rx = _run_exp()
    monkeypatch.setattr(rx, "get_task", lambda name: name)
    monkeypatch.setattr(rx, "run_reasoning_effort", lambda *a, **kw: got.append(kw) or {})
    rx.dispatch_method(None, "t", "m", "reasoning_ctx:high:120", Path("/nonexistent"), "r")
    rx.dispatch_method(None, "t", "m", "reasoning_v2:high", Path("/nonexistent"), "r")
    assert got[0] == {"effort": "high", "max_context_tokens": 120_000}
    assert got[1] == {"effort": "high", "name_suffix": "_v2"}


def test_v2_name_and_no_cap(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(methods_mod, "run_agent_session",
                        lambda **kw: seen.update(kw) or {"stop_reason": "natural", "turns": 1, "final_text": ""})
    s = methods_mod.run_reasoning_effort(None, LedgerTask(), "m", tmp_path / "run", "r", effort="high", name_suffix="_v2")
    assert s["method"] == "reasoning_high_v2" and seen["max_context_tokens"] is None
    assert s["config"]["benchmark_version"] == "v2"


def test_default_reasoning_method_unchanged(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(methods_mod, "run_agent_session",
                        lambda **kw: seen.update(kw) or {"stop_reason": "natural", "turns": 1, "final_text": ""})
    s = methods_mod.run_reasoning_effort(None, LedgerTask(), "m", tmp_path / "run", "r", effort="high")
    assert s["method"] == "reasoning_high" and seen["max_context_tokens"] is None


def _fake_run(root: Path, name: str, stop: str, findings: dict | None):
    d = root / name
    d.mkdir(parents=True)
    curve = [{"seq": 0, "agent_id": "main", "public_score": 1.0, "hidden_score": 2.0}]
    (d / "summary.json").write_text(json.dumps({
        "model": "x/model", "method": "reasoning_high_ctx120k", "stop_reason": stop, "curve": curve,
        "final_hidden_score": 2.0, "usage": {"weighted_tokens": 10.0}}))
    (d / "grades.jsonl").write_text(json.dumps({"details": {"findings": findings} if findings is not None else {}}) + "\n")
    return d


def test_findings_metrics_v2(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_findings as af

    claims = [
        {"type": "label_noise", "p": 0.95, "true": False, "why": "distractor"},
        {"type": "conditional_shift", "p": 0.9, "true": False, "why": "condition is no planted context: 9 rows"},
        {"type": "score_informative", "p": 0.95, "true": True, "why": ""},
    ]
    ok = {"present": True, "net": 0.3, "findings_score": 10.0, "recall": 0.4, "precision": 0.33, "claims": claims}
    m = af.run_metrics(_fake_run(tmp_path, "t__a__r1", "context_cap", ok))
    assert m["net"] == 0.3 and m["inv_conf"] == 1 and m["mis_conf"] == 1 and not m.get("missing_report")
    failed = af.run_metrics(_fake_run(tmp_path, "t__b__r1", "api_error: boom", ok))
    assert not failed.get("missing_report") and failed["net"] == 0.3  # graded on the report it had saved
    none = af.run_metrics(_fake_run(tmp_path, "t__e__r1", "api_error: context length exceeded", {"present": False}))
    assert none["missing_report"] and none["net"] == 0.0
    assert af.run_metrics(_fake_run(tmp_path, "t__c__r1", "spend_limit: x", ok)) is None
    assert af.run_metrics(_fake_run(tmp_path, "t__d__r1", "natural", None)) is None  # pre-findings grading


def test_infrastructure_failures_are_excluded_not_scored(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_findings as af

    ok = {"present": True, "net": 0.3, "findings_score": 10.0, "recall": 0.4, "precision": 0.5, "claims": []}
    cap = af.run_metrics(_fake_run(tmp_path, "t__f__r1", "api_error: RuntimeError: Failed after 12 attempts on zai/glm-5.4: "
                                   "Mid-stream SSE error: {'code': 'capacity_saturated', 'error_class': 'rate_limit'}", ok))
    assert cap is None  # provider congestion: rerun, not scored
    ctx = af.run_metrics(_fake_run(tmp_path, "t__g__r1", "api_error: context length exceeded (prompt too long)", ok))
    assert ctx is not None and ctx["net"] == 0.3  # the model's own limit: graded on its saved report
