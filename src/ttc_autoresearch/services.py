"""Host-side task services: hidden simulators that agent code inside a jail can query, but never read.

Some tasks need an oracle that agent code calls in loops (e.g. an undocumented accelerator the agent must probe), whose
hidden parameters must never enter the jail's filesystem or memory. A `HostService` runs in the HOST process (a
listener thread plus one thread per connection) and serves a path-based AF_UNIX socket in a private host directory.
The directory is bind-mounted READ-ONLY into the jail at `SERVICE_MOUNT` (/run/svc). Path-based Unix sockets work
across bubblewrap's `--unshare-net` (abstract sockets would not), and connect() works on a read-only bind (the kernel
only refuses writes to regular files, directories and symlinks on a read-only mount), so the jail can talk to the
service but cannot create, replace or delete anything in that directory.

Protocol: each message is a 4-byte big-endian length followed by a UTF-8 JSON object; a connection may carry many
request/response pairs. Every limit is enforced on the host side:
  * request size  <= max_request_bytes (larger -> error reply, connection closed; nothing is buffered)
  * a request must arrive completely within recv_timeout_s of its first byte (slowloris), idle connections are
    dropped after idle_timeout_s
  * at most max_connections concurrent connections (extra ones get an error reply and are closed)
  * requests are served one at a time per instance (a lock), each with a cooperative deadline of handle_timeout_s
    passed to handle(); a reply larger than max_response_bytes is replaced by an error
  * exceptions in handle() never crash the host and never echo internals (only ServiceError messages are returned)

Lifecycle in the harness (see RunTracker.attach_task_service / close_services): a task opts in by defining
`make_service(*, purpose, agent_id, run_dir) -> HostService | None`. The harness starts one "agent" instance per jail
(per workspace) when the jail is created; it is NOT inherited by `GitJail.clone_to`, so every clone gets its own instance
(and its own per-instance state such as a probe budget), and all of a run's instances stop when the run's summary is
saved. Agent instances are only mounted for normal execs: grading execs (readonly_workspace=True) never see them,
because a stateful service would otherwise be a covert channel from hidden grading inputs back to the agent. Tasks
that need interactive grading start a separate purpose="grade" instance and use `jail.with_grading_service(dir)`.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import socket
import struct
import tempfile
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SERVICE_MOUNT = "/run/svc"
_HDR = struct.Struct(">I")
_LIVE: "weakref.WeakSet[HostService]" = weakref.WeakSet()


class ServiceError(Exception):
    """An error whose message is safe to return to the (untrusted) client."""


class FrameError(Exception):
    pass


def _recv_exact(sock: socket.socket, n: int, deadline: float) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        left = deadline - time.monotonic()
        if left <= 0:
            raise FrameError("timed out receiving request")
        sock.settimeout(left)
        try:
            chunk = sock.recv(min(n - len(buf), 1 << 16))
        except socket.timeout as e:
            raise FrameError("timed out receiving request") from e
        if not chunk:
            raise EOFError
        buf += chunk
    return bytes(buf)


def send_frame(sock: socket.socket, obj: Any) -> None:
    data = json.dumps(obj, separators=(",", ":")).encode()
    sock.sendall(_HDR.pack(len(data)) + data)


def recv_frame(sock: socket.socket, *, max_bytes: int, first_byte_timeout: float, body_timeout: float) -> Any:
    """Receive one frame. Raises EOFError on a clean close before a frame starts, FrameError on protocol errors."""
    sock.settimeout(first_byte_timeout)
    try:
        first = sock.recv(1)
    except socket.timeout as e:
        raise FrameError("idle timeout") from e
    if not first:
        raise EOFError
    deadline = time.monotonic() + body_timeout
    hdr = first + _recv_exact(sock, _HDR.size - 1, deadline)
    (n,) = _HDR.unpack(hdr)
    if n > max_bytes:
        raise FrameError(f"request too large ({n} > {max_bytes} bytes)")
    body = _recv_exact(sock, n, deadline)
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise FrameError("request is not valid UTF-8 JSON") from e


def call(sock_path: str | Path, request: Any, *, timeout_s: float = 60.0, max_bytes: int = 64 << 20) -> Any:
    """Minimal client (host-side tests; the jail ships its own copy of this logic)."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout_s)
        s.connect(str(sock_path))
        send_frame(s, request)
        return recv_frame(s, max_bytes=max_bytes, first_byte_timeout=timeout_s, body_timeout=timeout_s)


def _service_base_dir() -> str:
    """A short base directory: AF_UNIX paths are limited to 107 bytes, run directories are often longer."""
    for cand in (os.environ.get("TTC_SERVICE_DIR"), "/tmp", tempfile.gettempdir()):
        if cand and os.path.isdir(cand) and os.access(cand, os.W_OK) and len(cand) < 60:
            return cand
    return tempfile.gettempdir()


class HostService:
    """Base class. Subclasses set `name` and implement `handle(request, deadline) -> dict` (cooperatively honouring
    `deadline`, a time.monotonic() value). All state lives in this host-process object."""

    name = "service"
    max_request_bytes = 1 << 20
    max_response_bytes = 8 << 20
    recv_timeout_s = 10.0
    idle_timeout_s = 120.0
    handle_timeout_s = 10.0
    max_connections = 8

    def __init__(self) -> None:
        self.host_dir: Path | None = None
        self.purpose = ""
        self.agent_id = ""
        self._listener: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._conns: set[socket.socket] = set()
        self._conn_lock = threading.Lock()
        self._handle_lock = threading.Lock()
        self._stop = threading.Event()
        self.n_requests = 0
        self.n_errors = 0
        self.n_rejected_connections = 0
        self.started_at = 0.0

    # ---- to override -------------------------------------------------------------------------------------------
    def handle(self, request: dict[str, Any], deadline: float) -> dict[str, Any]:
        raise NotImplementedError

    def extra_stats(self) -> dict[str, Any]:
        return {}

    # ---- lifecycle ----------------------------------------------------------------------------------------------
    @property
    def socket_path(self) -> Path:
        assert self.host_dir is not None, "service not started"
        return self.host_dir / f"{self.name}.sock"

    @property
    def running(self) -> bool:
        return self._listener is not None and not self._stop.is_set()

    def start(self, base_dir: str | Path | None = None) -> Path:
        """Create a private socket directory, listen, and return the directory (to bind into jails)."""
        if self._listener is not None:
            return self.host_dir  # type: ignore[return-value]
        self.host_dir = Path(tempfile.mkdtemp(prefix="ttcsvc-", dir=str(base_dir or _service_base_dir())))
        os.chmod(self.host_dir, 0o700)
        lst = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        lst.bind(str(self.socket_path))
        lst.listen(128)  # connection cap is enforced separately; a short queue caused EAGAIN under load
        lst.settimeout(0.2)
        self._listener = lst
        self.started_at = time.time()
        self._accept_thread = threading.Thread(target=self._accept_loop, name=f"svc-{self.name}", daemon=True)
        self._accept_thread.start()
        _LIVE.add(self)
        return self.host_dir

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        lst, self._listener = self._listener, None
        if lst is not None:
            try:
                lst.close()
            except OSError:
                pass
        with self._conn_lock:
            conns = list(self._conns)
        for c in conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
        if self.host_dir is not None:
            shutil.rmtree(self.host_dir, ignore_errors=True)
        _LIVE.discard(self)

    def __enter__(self) -> "HostService":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def stats(self) -> dict[str, Any]:
        return {"service": self.name, "purpose": self.purpose, "agent_id": self.agent_id,
                "requests": self.n_requests, "errors": self.n_errors,
                "rejected_connections": self.n_rejected_connections, **self.extra_stats()}

    # ---- serving ------------------------------------------------------------------------------------------------
    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            lst = self._listener
            if lst is None:
                break
            try:
                conn, _ = lst.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._conn_lock:
                full = len(self._conns) >= self.max_connections
                if not full:
                    self._conns.add(conn)
            if full:
                self.n_rejected_connections += 1
                try:
                    conn.settimeout(0.5)
                    send_frame(conn, {"ok": False, "error": "too many connections"})
                except OSError:
                    pass
                conn.close()
                continue
            threading.Thread(target=self._serve_conn, args=(conn,), name=f"svc-{self.name}-conn",
                             daemon=True).start()

    def _serve_conn(self, conn: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                try:
                    req = recv_frame(conn, max_bytes=self.max_request_bytes, first_byte_timeout=self.idle_timeout_s,
                                     body_timeout=self.recv_timeout_s)
                except EOFError:
                    return
                except FrameError as e:
                    self.n_errors += 1
                    try:
                        conn.settimeout(1.0)
                        send_frame(conn, {"ok": False, "error": str(e)})
                    except OSError:
                        pass
                    return
                resp = self._dispatch(req)
                data = json.dumps(resp, separators=(",", ":")).encode()
                if len(data) > self.max_response_bytes:
                    self.n_errors += 1
                    data = json.dumps({"ok": False, "error": "response too large; request less data"}).encode()
                conn.settimeout(self.recv_timeout_s)
                conn.sendall(_HDR.pack(len(data)) + data)
        except OSError:
            return
        finally:
            with self._conn_lock:
                self._conns.discard(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _dispatch(self, req: Any) -> dict[str, Any]:
        if not isinstance(req, dict):
            self.n_errors += 1
            return {"ok": False, "error": "request must be a JSON object"}
        if not self._handle_lock.acquire(timeout=self.handle_timeout_s + 5.0):
            self.n_errors += 1
            return {"ok": False, "error": "service busy; retry"}
        try:
            self.n_requests += 1
            deadline = time.monotonic() + self.handle_timeout_s
            resp = self.handle(req, deadline)
            if not isinstance(resp, dict):
                raise TypeError("handler returned a non-dict")
            resp.setdefault("ok", True)
            return resp
        except ServiceError as e:
            self.n_errors += 1
            return {"ok": False, "error": str(e)[:2000]}
        except Exception as e:  # never crash, never echo internals (messages could contain hidden state)
            self.n_errors += 1
            return {"ok": False, "error": f"internal service error ({type(e).__name__})"}
        finally:
            self._handle_lock.release()


@atexit.register
def _stop_all() -> None:
    for svc in list(_LIVE):
        try:
            svc.stop()
        except Exception:
            pass


def start_task_service(task: Any, *, purpose: str, agent_id: str, run_dir: Path | None) -> HostService | None:
    """Start the task's service for one jail, or return None if the task defines none."""
    factory = getattr(task, "make_service", None)
    if not callable(factory):
        return None
    svc = factory(purpose=purpose, agent_id=agent_id, run_dir=run_dir)
    if svc is None:
        return None
    svc.purpose, svc.agent_id = purpose, agent_id
    svc.start()
    return svc


@contextmanager
def grading_view(task: Any, jail: Any, agent_id: str = "grader") -> Iterator[Any]:
    """For task.grade(): a view of `jail` whose execs (readonly ones included) reach a FRESH purpose="grade" instance
    of the task's service, stopped afterwards. Yields the jail unchanged if the task defines no service."""
    svc = start_task_service(task, purpose="grade", agent_id=agent_id, run_dir=None)
    if svc is None:
        yield jail
        return
    try:
        yield jail.with_grading_service(svc.host_dir)
    finally:
        svc.stop()
