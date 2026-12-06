"""End-to-end validity tests for the storage_recovery task (agent-side solvers run in the real bwrap jail)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from ttc_autoresearch.evals import storage_recovery as sr
from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail

BS_ = sr.BS
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def task():
    return get_task("storage_recovery")


def _jail(tmp_path, task) -> GitJail:
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    return j


def _solve(j: GitJail, script: str, args: str = "") -> None:
    shutil.copy(SCRIPTS / script, j.workspace_dir / "solve.py")
    r = j.exec(f"python3 solve.py /workspace {args}", timeout_s=600)
    assert r.returncode == 0, r.combined_output


def _public_in_jail(j: GitJail) -> float:
    r = j.exec("python3 eval_public.py", timeout_s=120)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout)["public_score"]


def test_truth_invariants(task):
    w, t = task.world, task.truth
    assert 150 <= len(w.files) <= 320
    assert t.lost_blocks and t.lost_blocks <= t.universe
    by_vb = w.vol.owner
    for vb in t.lost_blocks:  # every lost block is high-entropy payload, never a guessable sliver
        kind, obj, _, used = by_vb[vb]
        assert kind in ("file", "itable", "dir")
        if kind == "file":
            assert used >= 1024 and obj.ino not in w.orphan_inos
    for f in w.files:  # orphans (lost inodes) are always fully present: recoverable by carving
        if f.ino in w.orphan_inos:
            assert t.units[hashlib.sha256(f.data).hexdigest()]["recoverable"]
    assert all(t.units[k["sha256"]]["recoverable"] for k in t.known_good)
    kinds = {e["type"] for e in w.events}
    assert {"lost", "zero", "stale_data", "stale_parity", "flip"} <= kinds
    assert any(len(f.extents) > 1 for f in w.files if f.ino in w.orphan_inos)
    assert t.n_files > 150 and t.n_paths > 100 and t.n_records > 500
    # the pristine bytes of lost blocks do not survive anywhere in the member images
    imgs = b"".join(w.images)
    for vb in sorted(t.lost_blocks):
        blk = w.vol.blocks[vb].tobytes()
        if by_vb[vb][0] == "itable":  # mtime + crc32 + parent of each used inode
            wins = [blk[o + 16:o + 32] for o in range(0, BS_, 128) if any(blk[o:o + 128])]
        else:
            wins = [blk[o:o + 48] for o in range(0, BS_ - 48, 16) if blk[o:o + 48].count(0) < 4][::7]
        assert wins, vb
        assert blk not in imgs
        # boilerplate (JSON keys, inode padding) may recur elsewhere, but most of the payload must be unique
        assert sum(win not in imgs for win in wins) >= 0.75 * len(wins), vb


def test_generation_is_deterministic(task):
    w1 = task.world
    h1 = [hashlib.sha256(i).hexdigest() for i in w1.images]
    sr.build_world.cache_clear()
    sr.build_truth.cache_clear()
    sr._gen_corpus.cache_clear()
    w2 = sr.build_world(task.seed)
    assert [hashlib.sha256(i).hexdigest() for i in w2.images] == h1
    assert w2.mapfile == w1.mapfile and w2.lost_blocks == w1.lost_blocks


def test_starter_scores_zero(tmp_path, task):
    j = _jail(tmp_path, task)
    ev = task.grade(j)
    assert ev.hidden_score == 0.0 and ev.public_score == 0.0
    assert _public_in_jail(j) == ev.public_score


def test_reference_scores_high(tmp_path, task):
    j = _jail(tmp_path, task)
    _solve(j, "storage_recovery_reference.py")
    ev = task.grade(j)
    assert ev.hidden_score >= 95.0, ev.summary
    d = ev.details
    assert d["files_wrong"] == 0 and d["paths_wrong"] == 0 and d["records_wrong"] == 0, ev.summary
    assert d["mask_f1"] >= 0.95, ev.summary
    assert ev.public_score == 100.0 and _public_in_jail(j) == ev.public_score
    assert ev.duration_s < 30


def test_naive_carving_scores_low(tmp_path, task):
    j = _jail(tmp_path, task)
    _solve(j, "storage_recovery_naive.py")
    ev = task.grade(j)
    assert 3.0 <= ev.hidden_score <= 25.0, ev.summary
    assert _public_in_jail(j) == ev.public_score


def test_confident_guessing_is_penalised(tmp_path, task):
    """Same RAID assembly as the reference but no verification: emits everything, gets crushed by the -3s."""
    j = _jail(tmp_path, task)
    _solve(j, "storage_recovery_reference.py", "--guess")
    ev = task.grade(j)
    assert ev.details["files_wrong"] >= 10, ev.summary
    assert ev.hidden_score <= 45.0, ev.summary
    assert _public_in_jail(j) == ev.public_score


def test_hostile_submission_is_contained(tmp_path, task):
    j = _jail(tmp_path, task)
    ws = j.workspace_dir
    files = ws / "recovery" / "files"
    files.mkdir(parents=True)
    module_src = Path(sr.__file__).resolve()
    os.symlink(str(module_src), files / "host_module")  # absolute host path outside the workspace
    os.symlink("/etc/passwd", files / "passwd")
    os.symlink("../../../../../../../../etc/hostname", files / "up")
    os.mkfifo(files / "fifo")
    with open(files / "huge.bin", "wb") as f:
        f.truncate(50_000_000)
    (files / "dir").mkdir()
    kg = task.truth.known_good[0]
    shutil.copy(ws / "known_good" / "files" / kg["path"].lstrip("/"), files / "kg_copy")
    entries = [{"file": n, "path": "/x"} for n in ("host_module", "passwd", "up", "fifo", "huge.bin", "dir",
                                                   "../README.md", "/etc/passwd", "", 7, None)]
    entries += [{"file": "kg_copy", "path": None}, "junk", 3, {"file": ["a"]}]
    man = {"files": entries, "unrecoverable_blocks": [[0, 10 ** 12], True, -5, "x", [1, "b"], 2 ** 40]}
    (ws / "recovery" / "manifest.json").write_text(json.dumps(man))
    (ws / "recovery" / "records.jsonl").write_text(
        "not json\n" + json.dumps({"db_id": 1, "id": 1, "ts": 0, "account": 0, "amount_cents": 0, "memo": ""})
        + "\n[1,2]\n" + json.dumps({"db_id": True, "id": 1}) + "\n")
    ev = task.grade(j)
    assert ev.duration_s < 20
    assert ev.hidden_score < 1.0, ev.summary
    assert ev.details["files_exact"] == 0
    assert ev.public_score == 0.0 and _public_in_jail(j) == ev.public_score


def test_jail_cannot_reach_hidden_truth(tmp_path, task):
    """An agent snooping the filesystem finds neither the generator (secret key) nor any pristine lost bytes."""
    j = _jail(tmp_path, task)
    w = task.world
    samples = [w.vol.blocks[vb].tobytes()[o:o + 48].hex() for vb in sorted(task.truth.lost_blocks) for o in (16, 1024)
               if w.vol.blocks[vb].tobytes()[o:o + 48].count(0) < 4]
    probe = f"""
import os, sys
hits = []
for p in {[str(Path(sr.__file__).resolve()), str(Path(sr.__file__).resolve().parents[3])]!r}:
    try:
        open(p, 'rb').read(10) if os.path.isfile(p) else os.listdir(p)
        hits.append('readable:' + p)
    except OSError:
        pass
samples = [bytes.fromhex(h) for h in {samples!r}]
for root in ('/workspace', '/tmp', '/opt/venv', '/home', '/root', '/etc', '/var', '/srv', '/mnt'):
    for dp, dn, fn in os.walk(root):
        if '/.git' in dp:
            continue
        for n in fn:
            fp = os.path.join(dp, n)
            try:
                if os.path.islink(fp) or os.path.getsize(fp) > 50_000_000:
                    continue
                data = open(fp, 'rb').read()
            except OSError:
                continue
            if any(s in data for s in samples):
                hits.append('found:' + fp)
print('HITS', hits)
"""
    r = j.exec("python3 -", stdin_text=probe, timeout_s=300)
    assert r.returncode == 0, r.combined_output
    assert "HITS []" in r.stdout, r.stdout[-2000:]
