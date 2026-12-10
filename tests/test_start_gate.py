"""run_exp.wait_start_gate: waits while the shared heavy lock is held or memory is short; no-op without env."""

from __future__ import annotations

import fcntl
import importlib.util
import threading
import time
from pathlib import Path


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_exp.py"
    spec = importlib.util.spec_from_file_location("run_exp_gate_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_disabled_is_noop(monkeypatch):
    m = _load()
    monkeypatch.setenv("TTC_HEAVY_LOCK", "")
    monkeypatch.setenv("TTC_START_MIN_AVAIL_MB", "0")
    t = time.monotonic()
    m.wait_start_gate(poll_s=0.01)
    assert time.monotonic() - t < 0.5


def test_waits_for_held_lock_then_proceeds(tmp_path, monkeypatch):
    m = _load()
    lock = tmp_path / "heavy.lock"
    monkeypatch.setenv("TTC_HEAVY_LOCK", str(lock))
    monkeypatch.setenv("TTC_START_MIN_AVAIL_MB", "0")
    fh = lock.open("a")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    threading.Timer(0.3, lambda: (fcntl.flock(fh.fileno(), fcntl.LOCK_UN), fh.close())).start()
    t = time.monotonic()
    m.wait_start_gate(poll_s=0.05)
    assert time.monotonic() - t >= 0.25
    # the gate only probes: the lock is free again afterwards
    with lock.open("a") as g:
        fcntl.flock(g.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_waits_for_memory(monkeypatch):
    m = _load()
    monkeypatch.setenv("TTC_HEAVY_LOCK", "")
    monkeypatch.setenv("TTC_START_MIN_AVAIL_MB", "5000")
    vals = iter([1000, 1000, 9000, 9000])
    monkeypatch.setattr(m, "_mem_available_mb", lambda: next(vals))
    m.wait_start_gate(poll_s=0.01)
