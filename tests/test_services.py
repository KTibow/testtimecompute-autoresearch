"""Host-side task services (ttc_autoresearch.services): protocol limits, hostile clients, jail mounting, and the
per-method lifecycle in the harness (every jail of every method gets its own instance; grading execs never see the
agent's instance; everything stops when the run ends)."""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from pathlib import Path

import pytest

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail
from ttc_autoresearch.services import SERVICE_MOUNT, HostService, ServiceError, call, grading_view

SECRET = "hidden-state-7d1c0e5f9a"


class Counter(HostService):
    """Toy stateful service: a per-instance counter plus a secret that must never reach a client."""

    name = "toy"

    def __init__(self, tag: str = "", **limits):
        super().__init__()
        self.tag = tag
        self.count = 0
        self._secret = SECRET
        for k, v in limits.items():
            setattr(self, k, v)

    def handle(self, req, deadline):
        op = req.get("op")
        if op == "inc":
            self.count += 1
            return {"count": self.count, "tag": self.tag}
        if op == "boom":
            raise KeyError(self._secret)          # must not be echoed
        if op == "refuse":
            raise ServiceError("nope")
        if op == "big":
            return {"blob": "x" * (self.max_response_bytes + 10)}
        if op == "sleep":
            while time.monotonic() < deadline:   # cooperative handler honouring the deadline
                time.sleep(0.01)
            return {"slept": True}
        return {"echo": req}


CLIENT = (
    "import json, socket, struct, sys\n"
    "def call(req, path='/run/svc/toy.sock'):\n"
    "    s = socket.socket(socket.AF_UNIX); s.settimeout(20); s.connect(path)\n"
    "    d = json.dumps(req).encode(); s.sendall(struct.pack('>I', len(d)) + d)\n"
    "    def rx(n):\n"
    "        b = b''\n"
    "        while len(b) < n:\n"
    "            c = s.recv(n - len(b))\n"
    "            if not c: raise EOFError\n"
    "            b += c\n"
    "        return b\n"
    "    (n,) = struct.unpack('>I', rx(4)); return json.loads(rx(n))\n"
)


def _jail_call(j: GitJail, req: dict, **kw) -> dict:
    r = j.exec("python3 - <<'EOF'\n" + CLIENT + f"print(json.dumps(call({req!r})))\nEOF", **kw)
    assert r.returncode == 0, r.combined_output
    return json.loads(r.stdout.strip().splitlines()[-1])


def _raw(sock_path: Path) -> socket.socket:
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(10)
    s.connect(str(sock_path))
    return s


def _read_frame(s: socket.socket) -> dict:
    buf = b""
    while len(buf) < 4:
        c = s.recv(4 - len(buf))
        if not c:
            raise EOFError
        buf += c
    (n,) = struct.unpack(">I", buf)
    body = b""
    while len(body) < n:
        body += s.recv(n - len(body))
    return json.loads(body)


# ---- protocol and robustness (host side) ----------------------------------------------------------------------------
def test_basic_call_state_stats_and_clean_stop():
    svc = Counter("a")
    d = svc.start()
    assert len(str(svc.socket_path)) < 108 and svc.socket_path.exists()
    assert call(svc.socket_path, {"op": "inc"}) == {"ok": True, "count": 1, "tag": "a"}
    assert call(svc.socket_path, {"op": "inc"})["count"] == 2
    st = svc.stats()
    assert st["requests"] == 2 and st["errors"] == 0
    svc.stop()
    assert not d.exists()
    with pytest.raises(OSError):
        call(d / "toy.sock", {"op": "inc"}, timeout_s=2)
    svc.stop()  # idempotent


def test_errors_never_leak_internal_state():
    with Counter() as svc:
        r = call(svc.socket_path, {"op": "boom"})
        assert r["ok"] is False and SECRET not in json.dumps(r) and "KeyError" in r["error"]
        assert call(svc.socket_path, {"op": "refuse"}) == {"ok": False, "error": "nope"}
        assert call(svc.socket_path, [1, 2, 3])["ok"] is False          # not an object
        r = call(svc.socket_path, {"op": "big"})
        assert r["ok"] is False and "too large" in r["error"]
        assert call(svc.socket_path, {"op": "inc"})["count"] == 1      # still healthy


def test_garbage_oversize_and_truncated_frames():
    with Counter(max_request_bytes=1000) as svc:
        s = _raw(svc.socket_path)
        s.sendall(struct.pack(">I", 7) + b"\xff\xfe{]]]x")             # not UTF-8 JSON
        assert "JSON" in _read_frame(s)["error"]
        s.close()
        s = _raw(svc.socket_path)
        s.sendall(struct.pack(">I", 2 ** 31) + b"x" * 100)              # claims 2 GiB: rejected before buffering
        assert "too large" in _read_frame(s)["error"]
        s.close()
        s = _raw(svc.socket_path)
        s.sendall(struct.pack(">I", 50) + b"{")                         # truncated, then hang up
        s.close()
        assert call(svc.socket_path, {"op": "inc"})["count"] == 1
        assert svc.stats()["errors"] >= 2


def test_slowloris_and_idle_connections_are_dropped():
    with Counter(recv_timeout_s=0.5, idle_timeout_s=1.0) as svc:
        s = _raw(svc.socket_path)
        s.sendall(b"\x00\x00")                                          # half a header, then stall
        t0 = time.monotonic()
        r = _read_frame(s)
        assert "timed out" in r["error"] and time.monotonic() - t0 < 5
        s.close()
        idle = _raw(svc.socket_path)                                    # never sends anything
        t0 = time.monotonic()
        assert _read_frame(idle)["error"] == "idle timeout"              # server drops it after idle_timeout_s
        assert 0.5 < time.monotonic() - t0 < 5
        assert idle.recv(10) == b""
        idle.close()
        assert call(svc.socket_path, {"op": "inc"})["count"] == 1


def test_connection_flood_is_capped_and_recovers():
    # Poll with deadlines instead of fixed sleeps: under heavy machine load the server threads can take >0.3 s.
    def until(cond, timeout=10.0):
        t0 = time.monotonic()
        while not cond():
            assert time.monotonic() - t0 < timeout
            time.sleep(0.05)

    with Counter(max_connections=4, idle_timeout_s=30) as svc:
        held = [_raw(svc.socket_path) for _ in range(4)]
        until(lambda: len(svc._conns) >= 4)
        extra = [_raw(svc.socket_path) for _ in range(20)]
        for s in extra:
            assert "too many" in _read_frame(s)["error"]
            s.close()
        assert svc.stats()["rejected_connections"] == 20
        for s in held:
            s.close()
        until(lambda: len(svc._conns) == 0)
        assert call(svc.socket_path, {"op": "inc"})["count"] == 1
        assert threading.active_count() < 40


def test_per_request_deadline():
    with Counter(handle_timeout_s=0.3) as svc:
        t0 = time.monotonic()
        assert call(svc.socket_path, {"op": "sleep"})["slept"] is True
        assert time.monotonic() - t0 < 3


def test_stop_unblocks_open_connections():
    svc = Counter(idle_timeout_s=60)
    svc.start()
    s = _raw(svc.socket_path)
    time.sleep(0.2)
    t0 = time.monotonic()
    svc.stop()
    assert time.monotonic() - t0 < 3
    s.settimeout(3)
    assert s.recv(10) == b""
    s.close()


# ---- jail integration --------------------------------------------------------------------------------------------------
def test_jail_reaches_service_through_readonly_mount(tmp_path):
    with Counter("agent") as svc:
        j = GitJail(tmp_path / "ws")
        j.init_repo({"a.txt": "x"})
        r = j.exec("ls /run/svc")
        assert r.returncode != 0 or r.stdout.strip() == ""                  # nothing mounted until attached
        j.attach_service(svc.host_dir)
        assert _jail_call(j, {"op": "inc"})["count"] == 1
        assert _jail_call(j, {"op": "inc"})["count"] == 2                 # state persists across execs
        r = j.exec(f"ls -A {SERVICE_MOUNT}; touch {SERVICE_MOUNT}/x; echo t=$?; rm -f {SERVICE_MOUNT}/toy.sock; "
                   f"echo r=$?; mkdir {SERVICE_MOUNT}/d; echo m=$?; ln -s / {SERVICE_MOUNT}/l; echo l=$?")
        assert r.stdout.split()[0] == "toy.sock"
        for flag in ("t=0", "r=0", "m=0", "l=0"):
            assert flag not in r.stdout, r.combined_output
        assert sorted(p.name for p in svc.host_dir.iterdir()) == ["toy.sock"]
        # the service object (and its secret) lives only in the host process
        r = j.exec(f"grep -rlsF {SECRET} /workspace /tmp /run /proc/[0-9]*/environ /proc/[0-9]*/cmdline; "
                   "ls /proc | grep -c '^[0-9]'")
        assert SECRET not in r.stdout
        assert int(r.stdout.split()[-1]) < 10                             # own PID namespace only


def test_grading_execs_never_see_the_agent_instance(tmp_path):
    with Counter("agent") as agent_svc, Counter("grade") as grade_svc:
        j = GitJail(tmp_path / "ws")
        j.init_repo({"a.txt": "x"})
        j.attach_service(agent_svc.host_dir)
        r = j.exec("ls -A /run/svc 2>&1; echo done", readonly_workspace=True)
        assert "toy.sock" not in r.stdout                                 # covert channel closed
        gj = j.with_grading_service(grade_svc.host_dir)
        assert gj.workspace_dir == j.workspace_dir
        assert _jail_call(gj, {"op": "inc"}, readonly_workspace=True)["tag"] == "grade"
        assert _jail_call(gj, {"op": "inc"})["tag"] == "grade"
        assert _jail_call(j, {"op": "inc"})["tag"] == "agent"              # the original jail is unchanged
        assert agent_svc.count == 1 and grade_svc.count == 2
        clone = j.clone_to(tmp_path / "clone")
        assert clone.service_dir is None                                  # clones never inherit an instance


def test_hostile_client_inside_jail_cannot_hurt_host(tmp_path):
    with Counter("agent", max_connections=4, recv_timeout_s=1.0, idle_timeout_s=2.0) as svc:
        j = GitJail(tmp_path / "ws")
        j.init_repo({"a.txt": "x"})
        j.attach_service(svc.host_dir)
        hostile = (
            "import socket, struct, os\n"
            "P = '/run/svc/toy.sock'\n"
            "socks = []\n"
            "for i in range(200):\n"
            "    try:\n"
            "        s = socket.socket(socket.AF_UNIX); s.connect(P); socks.append(s)\n"
            "    except OSError: pass\n"
            "for s in socks[:50]:\n"
            "    try: s.sendall(struct.pack('>I', 2**31) + os.urandom(64))\n"
            "    except OSError: pass\n"
            "for s in socks[50:100]:\n"
            "    try: s.sendall(os.urandom(3))\n"
            "    except OSError: pass\n"
            "print('opened', len(socks))\n"
        )
        r = j.exec("python3 - <<'EOF'\n" + hostile + "EOF", timeout_s=60)
        assert "opened" in r.stdout, r.combined_output
        time.sleep(2.5)
        assert _jail_call(j, {"op": "inc"})["count"] == 1
        assert svc.running


# ---- harness lifecycle across methods -----------------------------------------------------------------------------------
class SvcTask(ResearchTask):
    name = "dummy_svc"
    decomposability = "test"
    description = "dummy task with a host-side service"

    def __init__(self):
        self.made: list[tuple[str, str]] = []
        self.services: list[Counter] = []

    def starter_files(self):
        return {"eval_public.py": "import json; print(json.dumps({'public_score': 1.0}))\n", "val.txt": "1\n"}

    def prompt(self):
        return "x"

    def work_items(self):
        return [("a", "item a"), ("b", "item b")]

    def make_service(self, *, purpose, agent_id, run_dir):
        self.made.append((purpose, agent_id))
        svc = Counter(f"{purpose}:{agent_id}")
        self.services.append(svc)
        return svc

    def grade(self, jail, include_hidden=True):
        return EvalResult(task_name=self.name, public_score=1.0, hidden_score=1.0, valid=True, summary="ok")


def _fake_session_factory(seen: list):
    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, extra_tools=None, **kw):
        r = _jail_call(jail, {"op": "inc"})
        seen.append((agent_id, r["tag"], r["count"], str(jail.workspace_dir)))
        tool_map = {spec["function"]["name"]: fn for spec, fn in (extra_tools or [])}
        if agent_id == "orchestrator" and "spawn_subagent" in tool_map:
            tool_map["spawn_subagent"]({"role": "w1", "task": "do A"})
            tool_map["spawn_subagent"]({"role": "w2", "task": "do B"})
            tool_map["wait_subagents"]({})
        return {"stop_reason": "natural", "turns": 1, "final_text": "done"}
    return fake_session


@pytest.mark.parametrize("method", ["reasoning", "continue", "restarts", "itemloop", "subagents", "swarm_notalk",
                                    "cascade", "free_indep", "swarm_evo", "wf_scout_loop", "wf_scout_verify",
                                    "wf_scout_dry", "wf_given_verify", "swarm_ledger"])
def test_every_method_gives_every_jail_a_service(tmp_path, monkeypatch, method):
    import ttc_autoresearch.harness.methods as M

    seen: list = []
    monkeypatch.setattr(M, "run_agent_session", _fake_session_factory(seen))
    task = SvcTask()
    rd = tmp_path / "run"
    if method == "reasoning":
        M.run_reasoning_effort(None, task, "m", rd, "r")
    elif method == "continue":
        M.run_continue_nudge(None, task, "m", rd, "r", n_continues=1)
    elif method == "restarts":
        M.run_restarts(None, task, "m", rd, "r", n_sessions=3)
    elif method == "itemloop":
        M.run_itemloop(None, task, "m", rd, "r")
    elif method == "subagents":
        M.run_subagents(None, task, "m", rd, "r", max_workers=2)
    elif method == "swarm_notalk":
        M.run_swarm(None, task, "m", rd, "r", architecture="notalk", n_agents=3)
    elif method == "cascade":
        M.run_cascade(None, task, "m", rd, "r", n_waves=2, width=2)
    elif method == "free_indep":
        M.run_free_indep(None, task, "m", rd, "r", n_agents=3, max_concurrent=2)
    elif method == "swarm_evo":
        M.run_swarm_evo(None, task, "m", rd, "r", n_islands=2, max_rounds=1, parallel=False)
    elif method == "wf_scout_loop":
        M.run_wf_scout_loop(None, task, "m", rd, "r")
    elif method == "wf_scout_verify":
        M.run_wf_scout_loop_verify(None, task, "m", rd, "r")
    elif method == "wf_scout_dry":
        M.run_wf_scout_loop_dry(None, task, "m", rd, "r")
    elif method == "wf_given_verify":
        M.run_wf_given_loop_verify(None, task, "m", rd, "r")
    elif method == "swarm_ledger":
        M.run_swarm_ledger(None, task, "m", rd, "r", n_agents=2, parallel=False)

    assert seen, "no session ran"
    # every session reached a service, and every distinct workspace has its own instance
    by_ws: dict[str, set] = {}
    for _aid, tag, _count, ws in seen:
        by_ws.setdefault(ws, set()).add(tag)
    assert all(len(tags) == 1 for tags in by_ws.values()), by_ws
    tags = [next(iter(t)) for t in by_ws.values()]
    assert len(set(tags)) == len(tags), "two workspaces shared one service instance"
    assert all(p == "agent" for p, _ in task.made)
    if method in ("restarts", "itemloop") or method.startswith("wf_"):
        assert [c for _, _, c, _ in seen] == list(range(1, len(seen) + 1))  # one instance across sessions
    if method == "subagents":
        assert {a for a, _, _, _ in seen} >= {"orchestrator", "sub_1_w1", "sub_2_w2"}
    if method == "swarm_notalk":
        assert len(by_ws) == 3
    if method == "swarm_ledger":
        assert [a for a, _, _, _ in seen] == ["a1", "a2", "synth"] and len(by_ws) == 3
    # the run's end stops every instance and logs its stats
    assert all(not s.running and not s.host_dir.exists() for s in task.services)
    lines = [json.loads(ln) for ln in (rd / "services.jsonl").read_text().splitlines()]
    assert len(lines) == len(task.services) and all(ln["purpose"] == "agent" for ln in lines)


def test_tasks_without_services_are_unaffected(tmp_path, monkeypatch):
    import ttc_autoresearch.harness.methods as M

    class Plain(SvcTask):
        make_service = None  # type: ignore[assignment]

    dirs = []

    def fake(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, **kw):
        dirs.append(jail.service_dir)
        r = jail.exec("ls -A /run 2>&1; echo end")
        assert "svc" not in r.stdout
        return {"stop_reason": "natural", "turns": 1, "final_text": "done"}

    monkeypatch.setattr(M, "run_agent_session", fake)
    M.run_restarts(None, Plain(), "m", tmp_path / "run", "r", n_sessions=2)
    assert dirs == [None, None]
    assert not (tmp_path / "run" / "services.jsonl").exists()


def test_run_agent_session_attaches_lazily(tmp_path):
    """Jails created outside the methods (or by future methods) still get a service at session start."""
    from ttc_autoresearch.harness.agent import RunTracker

    task = SvcTask()
    tr = RunTracker("r", task, "m", "x", {}, tmp_path / "run")
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    tr.attach_task_service(j, "late")
    first = j.service_dir
    tr.attach_task_service(j, "late")                                     # idempotent
    assert j.service_dir == first and len(task.services) == 1
    assert _jail_call(j, {"op": "inc"})["tag"] == "agent:late"
    tr.close_services()
    assert not task.services[0].running


def test_interactive_grading_gets_a_fresh_grade_instance(tmp_path):
    """A task whose grader runs agent code that talks to the service: each grade uses its own fresh instance, the
    agent's instance is untouched, and the grade-time instance is gone afterwards."""
    from ttc_autoresearch.harness.agent import RunTracker

    class Interactive(SvcTask):
        def grade(self, jail, include_hidden=True):
            with grading_view(self, jail) as gj:
                r = _jail_call(gj, {"op": "inc"}, readonly_workspace=True)
            ok = r["tag"] == "grade:grader" and r["count"] == 1
            return EvalResult(task_name=self.name, public_score=float(ok), hidden_score=float(ok), valid=True,
                              summary=json.dumps(r))

    task = Interactive()
    tr = RunTracker("r", task, "m", "x", {}, tmp_path / "run")
    j = GitJail(tmp_path / "ws")
    j.init_repo(task.starter_files())
    tr.attach_task_service(j, "a1")
    for k in range(2):
        j.write_file("val.txt", str(k))
        pt = tr.checkpoint_and_grade("a1", j, f"e{k}")
        assert pt is not None and pt.hidden_score == 1.0, pt
    assert [p for p, _ in task.made] == ["agent", "grade", "grade"]
    assert task.services[0].count == 0 and task.services[0].running        # agent instance untouched
    assert all(not s.running for s in task.services[1:])
    tr.close_services()


@pytest.mark.parametrize("skeptic_service", [False, True])
def test_ledger_skeptics_get_a_service_only_when_asked(tmp_path, monkeypatch, skeptic_service):
    """swarm_ledger_adv keeps skeptics off the task service; swarm_ledger_adv_svc (addendum 15) gives each one."""
    import ttc_autoresearch.harness.methods as M

    seen: dict[str, dict] = {}

    def fake_session(client, tracker, jail, model, reasoning_effort, user_prompt, agent_id, extra_tools=None, **kw):
        tools = {spec["function"]["name"]: fn for spec, fn in (extra_tools or [])}
        if agent_id.startswith("sk"):
            info = {"service": jail.service_dir is not None, "attach_kw": kw.get("attach_service"),
                    "can_run": "CAN run live experiments" in user_prompt}
            if jail.service_dir is not None:
                info["tag"] = _jail_call(jail, {"op": "inc"})["tag"]
            seen[agent_id] = info
            tools["verdict"]({"refuted": False, "alternative": "checked; holds"})
        elif agent_id == "a1":
            out = tools["post_finding"]({"claim": "val.txt holds the value 1 in this workspace",
                                         "evidence_script": "print('value in val.txt:', open('val.txt').read().strip())"})
            assert out.startswith("ACCEPTED"), out
        return {"stop_reason": "natural", "turns": 1, "final_text": "done"}

    monkeypatch.setattr(M, "run_agent_session", fake_session)
    task = SvcTask()
    s = M.run_swarm_ledger(None, task, "m", tmp_path / "run", "r", n_agents=1, adversarial_gate=True,
                           skeptic_service=skeptic_service)
    assert s["method"] == ("swarm_ledger_adv_svc_1" if skeptic_service else "swarm_ledger_adv_1")
    (sk,) = seen.values()
    assert sk["service"] is skeptic_service and sk["attach_kw"] is skeptic_service and sk["can_run"] is skeptic_service
    if skeptic_service:
        assert sk["tag"].startswith("agent:sk1-a1")  # its own instance, not the poster's
