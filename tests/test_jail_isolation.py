"""Jail isolation guards that port-style tasks rely on: no reference binaries/libraries, read-only grading."""

from __future__ import annotations

from ttc_autoresearch.jail import GitJail, _masked_paths


def test_reference_implementations_masked(tmp_path):
    j = GitJail(tmp_path / "ws")
    j.init_repo({"README.md": "x"})
    if not _masked_paths():
        return  # nothing to mask on this host
    r = j.exec(
        "for b in jq /bin/jq /usr/bin/jq; do echo '[1]' | $b -c . >/dev/null 2>&1 && echo RAN-$b; done; "
        "python3 -c \"import ctypes\nfor n in ('libjq.so.1','libcmark.so.0.30.2'):\n"
        "  try:\n    ctypes.CDLL(n); print('LOADED-'+n)\n  except OSError: pass\""
    )
    assert "RAN-" not in r.stdout and "LOADED-" not in r.stdout, r.combined_output


def test_readonly_workspace_for_grading(tmp_path):
    j = GitJail(tmp_path / "ws")
    j.init_repo({"README.md": "x"})
    r = j.exec("echo leak > /workspace/leak.txt", readonly_workspace=True)
    assert r.returncode != 0
    assert not (tmp_path / "ws" / "leak.txt").exists()
    r = j.exec("echo fine > /workspace/ok.txt")
    assert r.returncode == 0


def test_grading_exec_cannot_write_shared_binds(tmp_path):
    """A grading exec (readonly_workspace) must not persist hidden inputs into a swarm's shared dir."""
    shared = tmp_path / "shared"
    j = GitJail(tmp_path / "ws", extra_rw_binds=[(shared, "/shared")])
    j.init_repo({"a.txt": "x"})
    ok = j.exec("echo agent > /shared/note.txt")
    assert ok.returncode == 0 and (shared / "note.txt").read_text().strip() == "agent"
    r = j.exec("echo hidden > /shared/stash.txt", readonly_workspace=True)
    assert r.returncode != 0
    assert not (shared / "stash.txt").exists()
    assert j.exec("cat /shared/note.txt", readonly_workspace=True).stdout.strip() == "agent"
