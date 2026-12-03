"""Unit tests for coordination boards, wall-clock overhead accounting, and Ord's lambda math."""

from __future__ import annotations

import math
from ttc_autoresearch.analysis import estimate_ord_lambda, extract_xy
from ttc_autoresearch.harness.board import MessageBoard, RogueBlackboard
from ttc_autoresearch.evals.vliw_kernel import VliwKernelTask
from ttc_autoresearch.jail import GitJail


def test_message_board_flow(tmp_path):
    mb = MessageBoard(log_path=tmp_path / "board.jsonl")
    j1 = GitJail(tmp_path / "a1")
    j1.init_repo({"x.txt": "hello from a1"})
    j2 = GitJail(tmp_path / "a2")
    j2.init_repo({"x.txt": "hello from a2"})
    mb.register_agent("a1", j1)
    mb.register_agent("a2", j2)

    mb.post("a1", "general", "I claim vectorization @a2")
    notif = mb.pop_notifications("a2")
    assert notif and "I claim vectorization" in notif
    # Second pop returns None
    assert mb.pop_notifications("a2") is None
    # Peer file copy works
    msg = mb.copy_peer_file(j2, "a1", "x.txt", "from_a1.txt")
    assert "Copied" in msg
    assert j2.read_file("from_a1.txt") == "hello from a1"


def test_ord_lambda_math():
    # Suppose single agent gets score = 10 * log2(tokens / 1000)
    # At 1000 -> 0, 2000 -> 10, 4000 -> 20, 8000 -> 30, 16000 -> 40
    single_run = {
        "best_hidden_score": 40.0,
        "usage": {"weighted_tokens": 16000},
        "curve": [
            {"wall_time_s": 1, "best_hidden_so_far": 0.0, "usage": {"weighted_tokens": 1000}},
            {"wall_time_s": 2, "best_hidden_so_far": 10.0, "usage": {"weighted_tokens": 2000}},
            {"wall_time_s": 4, "best_hidden_so_far": 20.0, "usage": {"weighted_tokens": 4000}},
            {"wall_time_s": 8, "best_hidden_so_far": 30.0, "usage": {"weighted_tokens": 8000}},
            {"wall_time_s": 16, "best_hidden_so_far": 40.0, "usage": {"weighted_tokens": 16000}},
        ],
    }
    # Team of 4 spending 4 * 2000 = 8000 total, achieving score 20 (which single reaches at X=4000)
    # b = 2000, X = 4000 -> lambda = ln(4000/2000)/ln(4) = 0.5
    team_run = {
        "best_hidden_score": 20.0,
        "usage": {"weighted_tokens": 8000},
        "curve": [],
    }
    res = estimate_ord_lambda([single_run], [team_run], team_size=4)
    assert res["lambda"] is not None
    assert abs(res["lambda"] - 0.5) < 0.05, res
