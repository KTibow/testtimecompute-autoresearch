"""Verify bwrap GitJail isolation (no net, no host secrets, working git, python+numpy+gcc)."""

from __future__ import annotations

import pytest
from ttc_autoresearch.jail import GitJail


def test_git_jail_isolation_and_toolchain(tmp_path):
    jail = GitJail(tmp_path / "ws")
    sha0 = jail.init_repo({"hello.py": "print('hi')\n"})
    assert len(sha0) == 40

    # 1. Working Python + numpy + scipy + gcc + git inside jail
    r = jail.exec("python3 -c 'import numpy, scipy; print(numpy.__version__, scipy.__version__)' && gcc --version | head -n1 && git status -s")
    assert r.returncode == 0, r.combined_output
    assert "gcc" in r.stdout.lower()

    # 2. Network completely isolated
    r_net = jail.exec(
        "python3 -c \"import socket; s=socket.socket(); s.settimeout(2); s.connect(('1.1.1.1', 80))\""
    )
    assert r_net.returncode != 0

    # 3. Host secrets / home repo inaccessible
    r_sec = jail.exec("cat /home/kendell/Code/testtimecompute-autoresearch/.env")
    assert r_sec.returncode != 0
    assert "INFERHUB_KEY" not in r_sec.stdout

    # 4. Path traversal blocked on file API
    with pytest.raises(ValueError):
        jail.read_file("../../.env")

    # 5. Git commits inside jail work and produce real git history
    jail.write_file("hello.py", "print('updated')\n")
    sha1 = jail.snapshot_commit("feat: update hello")
    assert sha1 != sha0
    r_log = jail.exec("git log --oneline")
    assert r_log.returncode == 0
    assert "feat: update hello" in r_log.stdout
    assert "chore: initialize task workspace" in r_log.stdout
