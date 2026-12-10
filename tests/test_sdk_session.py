"""Subscription route (prereg addendum 20): routing, usage accounting, and the swarm re-pick submission rule."""
import json
import sys
from pathlib import Path

import pytest

from ttc_autoresearch.harness.sdk_session import LIST_PRICES, _usage_from_sdk, is_subscription_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from swarm_repick import repick  # noqa: E402


def test_subscription_prefix():
    assert is_subscription_model("sub/claude-sonnet-5-5")
    assert not is_subscription_model("mv/deepseek-v4-1-flash-1017")
    assert not is_subscription_model("cc/claude-haiku-5-5")


def test_usage_from_sdk_counts_cache_and_list_price():
    u = _usage_from_sdk("claude-sonnet-5-5", {"input_tokens": 100, "cache_read_input_tokens": 1000,
                                              "cache_creation_input_tokens": 200, "output_tokens": 50})
    assert u.prompt_tokens == 1300 and u.cached_tokens == 1000 and u.completion_tokens == 50
    assert u.cost_actual_usd == 0.0
    p_in, p_cr, p_cw, p_out = LIST_PRICES["claude-sonnet-5-5"]
    assert u.cost_list_usd == pytest.approx((100 * p_in + 1000 * p_cr + 200 * p_cw + 50 * p_out) / 1e6)
    assert p_cw == 2 * p_in  # Claude Code writes 1-hour cache entries


def test_usage_from_sdk_tolerates_missing_fields():
    u = _usage_from_sdk("unknown-model", None)
    assert u.prompt_tokens == 0 and u.cost_list_usd == 0.0


def test_subscription_route_rejects_unsupported_options(tmp_path):
    from ttc_autoresearch.harness.agent import run_agent_session
    with pytest.raises(ValueError):
        run_agent_session(client=None, tracker=None, jail=None, model="sub/claude-sonnet-5-5",
                          reasoning_effort="high", user_prompt="x", initial_messages=[{"role": "user", "content": "x"}])


def _write_run(d: Path, curve, grades):
    d.mkdir()
    (d / "summary.json").write_text(json.dumps({"curve": curve, "final_hidden_score": curve[-1]["hidden_score"]}))
    (d / "grades.jsonl").write_text("\n".join(json.dumps(g) for g in grades) + "\n")


def test_repick_uses_each_agents_last_checkpoint_and_public_score_only(tmp_path):
    curve = [
        {"seq": 0, "agent_id": "init", "public_score": 0, "hidden_score": 0},
        {"seq": 1, "agent_id": "a1", "public_score": 99, "hidden_score": 50},   # a1 early peak: not its last point
        {"seq": 2, "agent_id": "a2", "public_score": 90, "hidden_score": 95},
        {"seq": 3, "agent_id": "a1", "public_score": 80, "hidden_score": 99},   # a1 last point
        {"seq": 4, "agent_id": "a3", "public_score": 70, "hidden_score": 10},   # last-finishing agent
    ]
    grades = [{"seq": 2, "details": {"findings": {"present": True, "net": 0.4, "findings_score": 40.0}}},
              {"seq": 4, "details": {"findings": {"present": True, "net": -1.0, "findings_score": 0.0}}}]
    _write_run(tmp_path / "run", curve, grades)
    r = repick(tmp_path / "run")
    assert r["agent"] == "a2" and r["hidden"] == 95 and r["net"] == 0.4 and r["n_agents"] == 3
    assert r["recorded_final_hidden"] == 10
