"""Bubblewrap (bwrap) offline execution jail that produces and maintains a real git repository."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ttc_autoresearch.services import SERVICE_MOUNT

VENV_DIR = Path(sys.prefix).resolve()

# Host binaries/libraries that would let an agent wrap a reference implementation instead of doing a port task
# (e.g. shelling out to jq, or ctypes into libjq/libcmark). Each match is overlaid with /dev/null inside the jail.
MASKED_GLOBS = (
    "/usr/bin/jq", "/usr/bin/gojq", "/usr/bin/cmark", "/usr/bin/cmark-gfm", "/usr/bin/pandoc",
    "/usr/lib/x86_64-linux-gnu/libjq.so*", "/usr/lib/x86_64-linux-gnu/libcmark*.so*",
    "/usr/lib/aarch64-linux-gnu/libjq.so*", "/usr/lib/aarch64-linux-gnu/libcmark*.so*",
)


def _masked_paths() -> list[str]:
    import glob as _glob

    out: list[str] = []
    pats = list(MASKED_GLOBS)
    # Python's bundled SQLite (sql_engine task must not wrap it): _sqlite3 extension + system libsqlite3
    for root in {Path(sys.base_prefix).resolve(), Path(sys.base_prefix)}:
        pats.append(str(root / "lib" / "python3*" / "lib-dynload" / "_sqlite3*.so"))
    pats += ["/usr/lib/x86_64-linux-gnu/libsqlite3.so*", "/usr/lib/aarch64-linux-gnu/libsqlite3.so*", "/usr/bin/sqlite3"]
    for pat in pats:
        for p in _glob.glob(pat):
            if not os.path.islink(p) and os.path.isfile(p):  # bwrap cannot mount onto symlinks; mask their targets
                out.append(p)
    return sorted(set(out))


@dataclass
class ExecResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float

    @property
    def combined_output(self) -> str:
        parts = []
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr:
            parts.append(f"[stderr]\n{self.stderr}")
        if self.timed_out:
            parts.append("[TIMEOUT]")
        return "\n".join(parts)


def truncate_output(text: str, max_chars: int = 16000) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head - 80
    omitted = len(text) - head - tail
    return f"{text[:head]}\n\n... [{omitted} chars omitted] ...\n\n{text[-tail:]}"


def _resolve_uv_python_mounts() -> list[tuple[Path, str]]:
    py = VENV_DIR / "bin" / "python"
    if not py.exists():
        return []
    mounts: list[tuple[Path, str]] = []
    resolved = py.resolve()
    res_root = resolved.parent.parent if resolved.parent.name == "bin" else resolved.parent
    mounts.append((res_root, str(res_root)))
    if py.is_symlink():
        raw_target = Path(os.readlink(py))
        if not raw_target.is_absolute():
            raw_target = (py.parent / raw_target)
        raw_root = raw_target.parent.parent if raw_target.parent.name == "bin" else raw_target.parent
        if str(raw_root) != str(res_root):
            mounts.append((res_root, str(raw_root)))
    return mounts


class GitJail:
    """An isolated, network-less bubblewrap sandbox backed by a real git repository."""

    def __init__(
        self,
        workspace_dir: Path | str,
        *,
        extra_ro_binds: Iterable[tuple[Path, str]] = (),
        extra_rw_binds: Iterable[tuple[Path, str]] = (),
        author_name: str = "research-agent",
        author_email: str = "agent@research.local",
        max_mem_mb: int = 2048,
    ):
        self.workspace_dir = Path(workspace_dir).resolve()
        self.extra_ro_binds = [(Path(src).resolve(), dst) for src, dst in extra_ro_binds]
        self.extra_rw_binds = [(Path(src).resolve(), dst) for src, dst in extra_rw_binds]
        self.author_name = author_name
        self.author_email = author_email
        self.max_mem_mb = max_mem_mb
        self._uv_py_mounts = _resolve_uv_python_mounts()
        # Host-side task service socket dirs (see ttc_autoresearch.services), bind-mounted read-only at /run/svc.
        # service_dir: the agent's own instance, mounted only for normal (non-readonly) execs and never inherited by
        # clone_to. grading_service_dir: a grading-purpose instance, mounted for every exec of a with_grading_service()
        # view of this jail.
        self.service_dir: Path | None = None
        self.grading_service_dir: Path | None = None

    def attach_service(self, host_dir: Path | str) -> None:
        """Mount a running HostService's socket directory at /run/svc for this jail's (non-grading) execs."""
        self.service_dir = Path(host_dir)

    def with_grading_service(self, host_dir: Path | str) -> "GitJail":
        """A view of this jail (same workspace) whose execs, including readonly grading execs, see only the given
        grading-purpose service at /run/svc (never the agent's own instance)."""
        import copy

        view = copy.copy(self)
        view.service_dir = None
        view.grading_service_dir = Path(host_dir)
        return view

    def init_repo(self, starter_files: dict[str, str | bytes] | None = None) -> str:
        """Create workspace directory, write starter files, initialize git repo, and commit."""
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        if not (self.workspace_dir / ".git").exists():
            self._host_git("init", "-b", "main")
            self._host_git("config", "user.name", self.author_name)
            self._host_git("config", "user.email", self.author_email)
            self._host_git("config", "commit.gpgsign", "false")
            # Ignore build artifacts and python caches
            (self.workspace_dir / ".gitignore").write_text(
                "__pycache__/\n*.pyc\n*.o\n*.so\n.tmp/\n"
            )
        if starter_files:
            for rel, content in starter_files.items():
                dest = self.resolve_workspace_path(rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, bytes):
                    dest.write_bytes(content)
                else:
                    dest.write_text(content)
        self._host_git("add", "-A")
        self._host_git("commit", "--allow-empty", "-m", "chore: initialize task workspace")
        return self.head_commit()

    def resolve_workspace_path(self, rel_path: str) -> Path:
        """Resolve a path strictly inside workspace_dir (blocks path traversal)."""
        cleaned = rel_path.lstrip("/")
        if cleaned.startswith("workspace/"):
            cleaned = cleaned[len("workspace/"):]
        target = (self.workspace_dir / cleaned).resolve()
        try:
            target.relative_to(self.workspace_dir)
        except ValueError as e:
            raise ValueError(f"Path escapes jail workspace: {rel_path!r}") from e
        return target

    def _host_git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(self.workspace_dir), *args],
            text=True,
            capture_output=True,
            check=check,
        )

    def head_commit(self) -> str:
        r = self._host_git("rev-parse", "HEAD", check=False)
        return r.stdout.strip() if r.returncode == 0 else ""

    def has_uncommitted_changes(self) -> bool:
        r = self._host_git("status", "--porcelain", check=False)
        return bool(r.stdout.strip())

    def snapshot_commit(self, message: str) -> str:
        """Auto-commit any changes in the workspace so every scored point has a real git SHA."""
        if not self.has_uncommitted_changes():
            return self.head_commit()
        self._host_git("add", "-A", check=False)
        self._host_git("commit", "-m", message, check=False)
        return self.head_commit()

    def _build_bwrap_cmd(self, shell_cmd: str, readonly_workspace: bool = False) -> list[str]:
        cmd = [
            "bwrap",
            "--unshare-net",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--hostname",
            "research-jail",
            "--die-with-parent",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
        ]
        # Standard read-only system dirs
        for sysdir in ("/usr", "/bin", "/lib", "/lib64", "/sbin"):
            if Path(sysdir).exists():
                cmd.extend(["--ro-bind", sysdir, sysdir])
        # Safe read-only /etc essentials (no user home or secrets)
        for etc_item in (
            "/etc/alternatives",
            "/etc/ld.so.cache",
            "/etc/ld.so.conf",
            "/etc/ld.so.conf.d",
            "/etc/passwd",
            "/etc/group",
            "/etc/nsswitch.conf",
            "/etc/localtime",
            "/etc/ssl",
        ):
            if Path(etc_item).exists():
                cmd.extend(["--ro-bind", etc_item, etc_item])

        # Expose uv's Python + venv read-only (NEVER exposing .env or repo code)
        for src_root, dst_root in self._uv_py_mounts:
            if src_root.exists():
                cmd.extend(["--ro-bind", str(src_root), dst_root])
        if VENV_DIR.exists():
            cmd.extend(["--ro-bind", str(VENV_DIR), "/opt/venv"])

        for masked in _masked_paths():
            cmd.extend(["--ro-bind", "/dev/null", masked])
            # usr-merged hosts: /bin, /lib, /sbin are bound separately above, so mask the alias path too
            for alias_root in ("/bin", "/lib", "/sbin", "/lib64"):
                if masked.startswith("/usr" + alias_root + "/") and Path(alias_root).exists():
                    cmd.extend(["--ro-bind", "/dev/null", masked[len("/usr"):]])

        for src, dst in self.extra_ro_binds:
            if src.exists():
                cmd.extend(["--ro-bind", str(src), dst])
        for src, dst in self.extra_rw_binds:
            src.mkdir(parents=True, exist_ok=True)
            # Grading runs (readonly_workspace) must not be able to persist anything: hidden inputs passed in for
            # grading could otherwise be stashed in a shared dir (e.g. a swarm's /shared) and read by agents later.
            cmd.extend(["--ro-bind" if readonly_workspace else "--bind", str(src), dst])

        # Task service socket dir (read-only bind: connect() works, nothing can be created/replaced in it). Agent
        # instances are hidden from grading execs: a stateful service would be a covert channel for hidden inputs.
        svc_dir = self.grading_service_dir or (None if readonly_workspace else self.service_dir)
        if svc_dir is not None and svc_dir.is_dir():
            cmd.extend(["--ro-bind", str(svc_dir), SERVICE_MOUNT])

        # Writable workspace mounted at /workspace
        cmd.extend(["--ro-bind" if readonly_workspace else "--bind", str(self.workspace_dir), "/workspace"])
        cmd.extend(["--chdir", "/workspace"])

        # Clean environment
        path_val = "/opt/venv/bin:/usr/local/bin:/usr/bin:/bin"
        site_pkgs = None
        if VENV_DIR.exists():
            matches = list((VENV_DIR / "lib").glob("python*/site-packages"))
            if matches:
                site_pkgs = f"/opt/venv/lib/{matches[0].parent.name}/site-packages"
        env_pairs = [
            ("PATH", path_val),
            ("VIRTUAL_ENV", "/opt/venv"),
            ("HOME", "/workspace"),
            ("TMPDIR", "/tmp"),
            ("LANG", "C.UTF-8"),
            ("LC_ALL", "C.UTF-8"),
            ("PYTHONDONTWRITEBYTECODE", "1"),
            ("OMP_NUM_THREADS", "1"),
            ("OPENBLAS_NUM_THREADS", "1"),
            ("MKL_NUM_THREADS", "1"),
            ("NUMEXPR_NUM_THREADS", "1"),
            ("GIT_AUTHOR_NAME", self.author_name),
            ("GIT_AUTHOR_EMAIL", self.author_email),
            ("GIT_COMMITTER_NAME", self.author_name),
            ("GIT_COMMITTER_EMAIL", self.author_email),
        ]
        if site_pkgs:
            env_pairs.append(("PYTHONPATH", site_pkgs))
        cmd.append("--clearenv")
        for k, v in env_pairs:
            cmd.extend(["--setenv", k, v])

        # Apply soft virtual memory limit inside shell to prevent OOMing host
        mem_kb = self.max_mem_mb * 1024
        wrapped = f"ulimit -v {mem_kb} 2>/dev/null || true; {shell_cmd}"
        cmd.extend(["--", "/bin/bash", "-c", wrapped])
        return cmd

    def exec(
        self, command: str, timeout_s: float = 60.0, max_output_chars: int = 16000, readonly_workspace: bool = False,
        stdin_text: str | None = None,
    ) -> ExecResult:
        """Execute a bash command strictly inside the offline bwrap jail.

        readonly_workspace=True is for graders that feed hidden tests to agent code: the code cannot persist them.
        stdin_text is piped to the command (for payloads larger than the ~128 KB per-argument limit).
        """
        bwrap_cmd = self._build_bwrap_cmd(command, readonly_workspace=readonly_workspace)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                bwrap_cmd,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                input=stdin_text if stdin_text is not None else None,
                stdin=None if stdin_text is not None else subprocess.DEVNULL,
            )
            dt = time.monotonic() - t0
            return ExecResult(
                returncode=proc.returncode,
                stdout=truncate_output(proc.stdout, max_output_chars),
                stderr=truncate_output(proc.stderr, max_output_chars),
                timed_out=False,
                duration_s=dt,
            )
        except subprocess.TimeoutExpired as e:
            dt = time.monotonic() - t0
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            return ExecResult(
                returncode=124,
                stdout=truncate_output(out, max_output_chars),
                stderr=truncate_output(err, max_output_chars),
                timed_out=True,
                duration_s=dt,
            )

    def read_file(self, rel_path: str, max_chars: int = 32000) -> str:
        p = self.resolve_workspace_path(rel_path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {rel_path}")
        if p.is_dir():
            raise IsADirectoryError(f"Path is a directory: {rel_path}")
        return truncate_output(p.read_text(errors="replace"), max_chars)

    def write_file(self, rel_path: str, content: str) -> None:
        p = self.resolve_workspace_path(rel_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)

    def edit_file(self, rel_path: str, old_text: str, new_text: str) -> int:
        p = self.resolve_workspace_path(rel_path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {rel_path}")
        src = p.read_text()
        count = src.count(old_text)
        if count == 0:
            raise ValueError(f"Target text not found in {rel_path}")
        p.write_text(src.replace(old_text, new_text, 1))
        return count

    def list_files(self, subdir: str = ".") -> list[str]:
        base = self.resolve_workspace_path(subdir)
        if not base.exists():
            return []
        out = []
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(self.workspace_dir)
            if ".git" in rel.parts or "__pycache__" in rel.parts:
                continue
            if p.is_file():
                out.append(str(rel))
        return out

    def clone_to(self, dest_dir: Path | str, branch: str | None = None) -> "GitJail":
        """Clone this git workspace to a new isolated jail (for restarts, subagents, or worktrees)."""
        dest = Path(dest_dir).resolve()
        if dest.exists():
            shutil.rmtree(dest)
        subprocess.run(
            ["git", "clone", str(self.workspace_dir), str(dest)],
            check=True,
            capture_output=True,
            text=True,
        )
        jail = GitJail(
            dest,
            extra_ro_binds=self.extra_ro_binds,
            extra_rw_binds=self.extra_rw_binds,
            author_name=self.author_name,
            author_email=self.author_email,
            max_mem_mb=self.max_mem_mb,
        )
        jail._host_git("config", "user.name", self.author_name)
        jail._host_git("config", "user.email", self.author_email)
        jail._host_git("config", "commit.gpgsign", "false")
        if branch:
            jail._host_git("checkout", "-b", branch)
        return jail
