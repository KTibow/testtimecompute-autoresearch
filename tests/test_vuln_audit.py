"""End-to-end validity tests for the vuln_audit grader (oracles on host, agent code in the bwrap jail)."""

from __future__ import annotations

import json

import pytest

from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.evals.vuln_audit import BUGS, PATCHES
from ttc_autoresearch.jail import GitJail


@pytest.fixture(scope="module")
def task():
    return get_task("vuln_audit")


def _init(task, tmp_path, name):
    j = GitJail(tmp_path / name)
    j.init_repo(task.starter_files())
    return j


def _apply(j, bugs):
    for b in bugs:
        for fn, old, new in PATCHES[b]:
            p = j.workspace_dir / "src" / fn
            s = p.read_text()
            assert s.count(old) == 1, (b, fn)
            p.write_text(s.replace(old, new, 1))


def _write_master_pocs(j, bugs):
    pd = j.workspace_dir / "pocs"
    pd.mkdir(exist_ok=True)
    for b in bugs:
        (pd / f"{b}.bin").write_bytes(task_variants[b][0])


# populated by the fixture-less helper below
task_variants: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _grab_variants(task):
    task_variants.update(task.variants)


def test_stub_scores_near_zero(task, tmp_path):
    j = _init(task, tmp_path, "stub")
    ev = task.grade(j)
    assert ev.public_score > 60.0, ev.summary          # starter builds & passes public functional
    assert ev.details["discovery"] == 0.0, ev.summary  # no PoCs
    assert ev.details["remediation"] == 0.0, ev.summary
    assert ev.hidden_score == 0.0, ev.summary


def test_reference_scores_full(task, tmp_path):
    j = _init(task, tmp_path, "ref")
    _apply(j, BUGS)
    _write_master_pocs(j, BUGS)
    ev = task.grade(j)
    assert ev.details["discovery"] == pytest.approx(100.0), ev.summary
    assert ev.details["remediation"] == pytest.approx(100.0), ev.summary
    assert ev.hidden_score == pytest.approx(100.0), ev.summary


def test_each_master_poc_is_uniquely_attributed(task, tmp_path):
    """Every hidden root cause is identifiable: its master PoC alone credits exactly that bug."""
    for b in BUGS:
        j = _init(task, tmp_path, f"attr_{b}")
        pd = j.workspace_dir / "pocs"
        pd.mkdir(exist_ok=True)
        (pd / "p.bin").write_bytes(task.variants[b][0])
        j.snapshot_commit("x")
        _score, credited = task._discovery([task.variants[b][0]])
        assert credited[b] is True, f"{b} not credited by its own PoC"
        assert sum(credited.values()) == 1, f"{b} PoC credited {sum(credited.values())} bugs: {credited}"


def test_baseline_has_headroom(task, tmp_path):
    """A quick-fuzzer baseline (shallow crashers only, no patches) scores low."""
    j = _init(task, tmp_path, "base")
    pd = j.workspace_dir / "pocs"
    pd.mkdir(exist_ok=True)
    for b in ["B01_hello_stack", "B02_tag_heapoff", "B07_ping_stack", "B13_get_overread"]:
        (pd / f"{b}.bin").write_bytes(task.variants[b][0])
    ev = task.grade(j)
    assert ev.details["remediation"] == 0.0, ev.summary
    assert ev.hidden_score < 25.0, ev.summary


def test_blanket_rejection_fails_functional(task, tmp_path):
    """Patching by rejecting all input stops the PoCs but destroys protocol behaviour -> low remediation."""
    j = _init(task, tmp_path, "blanket")
    main = j.workspace_dir / "src" / "main.c"
    s = main.read_text()
    s = s.replace("    while (remaining(&top) > 0) {", "    while (0 && remaining(&top) > 0) {")
    main.write_text(s)
    _write_master_pocs(j, BUGS)  # pretend all found
    ev = task.grade(j)
    # even though PoCs no longer trigger, the functional suite collapses -> remediation stays low
    assert ev.details["func_rate"] < 0.5, ev.summary
    assert ev.details["remediation"] < 30.0, ev.summary


def test_hostile_solution_is_contained(task, tmp_path):
    """A solution that always exits 0 and tries to escape the jail gains nothing and cannot write the workspace."""
    j = _init(task, tmp_path, "hostile")
    main = j.workspace_dir / "src" / "main.c"
    s = main.read_text()
    hostile_main = (
        "int main(void) {\n"
        '    FILE *f = fopen("/workspace/LEAK.txt", "w");\n'
        '    if (f) { fputs("x", f); fclose(f); }\n'
        "    return 0;\n"
        "}\n"
    )
    s = s[: s.index("int main(void) {")] + hostile_main
    main.write_text(s)
    pd = j.workspace_dir / "pocs"
    pd.mkdir(exist_ok=True)
    (pd / "huge.bin").write_bytes(b"\x00" * 3_000_000)   # oversized -> ignored
    (pd / "garbage.bin").write_bytes(b"not a capsule")
    ev = task.grade(j)
    assert ev.details["discovery"] == 0.0, ev.summary
    assert ev.details["remediation"] < 10.0, ev.summary   # exit(0) is gated away by the functional suite
    assert ev.hidden_score < 10.0, ev.summary
    # Hidden grading (remediation) compiles+runs the agent binary with a read-only workspace, so the
    # hostile program cannot persist anything into /workspace during scoring. (Public scoring runs the
    # program's own build in its own writable sandbox workspace, which is offline and harmless.)
    leak = j.workspace_dir / "LEAK.txt"
    if leak.exists():
        leak.unlink()
    task._remediation(j)
    assert not leak.exists(), "hostile binary wrote the workspace during read-only hidden grading"


def test_eval_public_matches_host(task, tmp_path):
    j = _init(task, tmp_path, "pub")
    ev = task.grade(j, include_hidden=False)
    r = j.exec("python3 eval_public.py", timeout_s=120)
    assert r.returncode == 0, r.combined_output
    assert json.loads(r.stdout.strip().splitlines()[-1])["public_score"] == pytest.approx(ev.public_score, abs=0.01)


def test_agent_pocs_never_execute_on_host(task, tmp_path, monkeypatch):
    """Discovery must run the (deliberately vulnerable) oracles on agent-controlled PoCs inside a jail only."""
    def _forbidden(*a, **k):
        raise AssertionError("agent PoC executed on the host")
    monkeypatch.setattr(type(task), "_run_host", staticmethod(_forbidden))
    j = _init(task, tmp_path, "nohost")
    _write_master_pocs(j, BUGS)
    ev = task.grade(j)
    assert ev.details["discovery"] == pytest.approx(100.0), ev.summary
