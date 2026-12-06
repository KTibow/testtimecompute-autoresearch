"""Task: calibrate an undocumented multi-channel detector (lost manual) with an automatic routine for unseen units.

Design source: docs/data/swarm_research_hydrogen_2026-12-06.md, "Task 3: dark_physics_calibration". Undocumented but
verifiable: the only ground truth is a bench unit the agent can probe (and three public test units). The instrument's
physics (sparse non-orthogonal mode mixing, 4 modes the sensors cannot see, sensor offsets, cubic actuators and
cross-talk, two slipping actuators with an undocumented re-home rule, a protective clamp, thermal drift) and every
unit's parameters (gains, offsets, aberrations, assembly faults: swapped / inverted channels) are generated from
secret seeds and live ONLY in this host process (detector_calibration_phys). The agent reaches units through a
host-side service (DetectorService, ttc_autoresearch.services) mounted at /run/svc/detector.sock.

Workspace: README.md (the story, the bench protocol, the scoring), bench.py (client), calibrate.py (stub for the
deliverable `calibrate(probe) -> settings`), eval_public.py.

Grading never runs agent code on the host and never lets it see a unit's parameters: for every graded unit the host
opens a session on a FRESH purpose="grade" service instance (one per grade) and runs `calibrate` INSIDE the jail
(read-only workspace, one exec per unit, a fresh process with a 10 s limit) with a probe function bound to that
session; the 250-probe budget is enforced by the service. The returned settings come back as data; the host leaves
the unit at them (one more knob move with its slip physics) and measures the noise-free quality. Per unit:
credit = clip((Q - Q_zero) / (Q_best - Q_zero), 0, 1), Q_zero = all knobs 0 at power-on, Q_best = the unit's peak.
Score = 100 x mean credit over 10 hidden units; public = the same on P1-P3 (exactly what eval_public.py computes).
Measurement noise is a pure function of (unit, probe index), so a deterministic calibrate scores identically on rerun.
"""

from __future__ import annotations

import json
import math
import secrets
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.evals import detector_calibration_phys as phys
from ttc_autoresearch.jail import GitJail
from ttc_autoresearch.services import HostService, ServiceError, start_task_service

DATA = Path(__file__).parent / "data" / "detector_calibration"
WS = DATA / "workspace"
FAMILY_SEED = "detector-family-2026-12-06-7c31e9a04d"   # never enters the workspace
BENCH_SEED = "detector-bench-2026-12-06-e5b28f1c90"
PUBLIC_SEED = "detector-public-2026-12-06-41ad6c7e2b"
HIDDEN_SEED = "detector-hidden-2026-12-06-9f04b3d58a"
BENCH_FAULTS = (("sensor_swap", 2, 3),)
PUBLIC_NAMES = ("P1", "P2", "P3")
N_HIDDEN = 10
UNIT_BUDGET = 250              # probes per unit for calibrate()
BENCH_BUDGET = 5000            # bench probes per experiment run, shared by all of the run's workspaces
PUBLIC_SESSIONS = 300          # public-unit sessions per experiment run, shared likewise (eval_public.py uses 3)
BUDGET_WARN = (0.5, 0.8, 0.95)  # a probe crossing these fractions of the bench budget carries a "note"
CAL_TIMEOUT_S = 10             # per unit, whole fresh process (as in eval_public.py)
MAX_OPEN_SESSIONS = 8


@lru_cache(maxsize=4)
def family(seed: str = FAMILY_SEED) -> phys.Family:
    return phys.make_family(seed)


@lru_cache(maxsize=8)
def units(family_seed: str, kind: str, seed: str) -> tuple[phys.Unit, ...]:
    fam = family(family_seed)
    if kind == "bench":
        return (phys.make_unit(fam, seed, "bench", faults=BENCH_FAULTS),)
    if kind == "public":
        return tuple(phys.make_unit(fam, f"{seed}/{n}", n) for n in PUBLIC_NAMES)
    return tuple(phys.make_unit(fam, f"{seed}/{k}", f"H{k + 1:02d}") for k in range(N_HIDDEN))


def _parse_settings(req: dict[str, Any]) -> np.ndarray:
    s = req.get("settings")
    if not (isinstance(s, list) and len(s) == phys.D
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in s)):
        raise ServiceError(f"'settings' must be a list of {phys.D} numbers")
    a = np.array(s, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ServiceError("'settings' must be finite")
    return a


class _Session:
    def __init__(self, fam: phys.Family, unit: phys.Unit):
        self.unit = unit
        self.state = phys.UnitState(fam, unit, budget=UNIT_BUDGET)
        self.opened = time.monotonic()


# ---- the bench: host-side unit service -------------------------------------------------------------------------------
class RunPool:
    """Bench probes and public sessions of one experiment run, shared by every workspace of the run (single, restarts,
    every subagent clone, every swarm agent / island): probes are a compute resource, so multi-agent methods must not
    get one budget per agent. Each workspace still has its own copy of the bench unit's state (knob positions)."""

    def __init__(self, bench_probes: int, public_sessions: int):
        self.bench_total, self.bench_used = bench_probes, 0
        self.sessions_total, self.sessions_used = public_sessions, 0
        self._lock = threading.Lock()

    def take_probe(self) -> tuple[bool, str | None]:
        with self._lock:
            if self.bench_used >= self.bench_total:
                return False, None
            self.bench_used += 1
            note = None
            for f in BUDGET_WARN:
                if self.bench_used == math.ceil(f * self.bench_total):
                    note = (f"{round(100 * f)}% of the bench probe budget is used: {self.bench_left} of "
                            f"{self.bench_total} probes left (no more will be granted)")
            return True, note

    def take_session(self) -> bool:
        with self._lock:
            if self.sessions_used >= self.sessions_total:
                return False
            self.sessions_used += 1
            return True

    @property
    def bench_left(self) -> int:
        return self.bench_total - self.bench_used

    @property
    def sessions_left(self) -> int:
        return self.sessions_total - self.sessions_used


class DetectorService(HostService):
    """purpose "agent": the workspace's bench unit + public sessions opened over the socket, both drawn from the
    run's RunPool (BENCH_BUDGET probes, PUBLIC_SESSIONS sessions).
    purpose "grade": no bench and no socket-side open/finish; the host grader opens one session per graded unit
    (start_session / end_session) and evaluates the settings itself."""

    name = "detector"
    max_request_bytes = 64 << 10
    max_response_bytes = 64 << 10
    handle_timeout_s = 5.0

    def __init__(self, fam: phys.Family, *, bench: phys.Unit | None, public: tuple[phys.Unit, ...],
                 graded: tuple[phys.Unit, ...] = (), grading: bool = False,
                 pool: RunPool | None = None):
        super().__init__()
        self._fam = fam
        self._grading = grading
        self._bench = phys.UnitState(fam, bench) if bench is not None else None
        self._public = {u.name: u for u in public}
        self._graded = {u.name: u for u in (*public, *graded)} if grading else {}
        self.pool = pool or RunPool(BENCH_BUDGET, PUBLIC_SESSIONS)
        self.public_used = 0                                     # sessions opened by THIS instance
        self._sessions: dict[str, _Session] = {}
        self.n_probes = 0

    def extra_stats(self) -> dict[str, Any]:
        return {"bench_probes": self._bench.n if self._bench else 0, "public_sessions": self.public_used,
                "probes": self.n_probes, "run_bench_probes": self.pool.bench_used,
                "run_public_sessions": self.pool.sessions_used,
                "bench_slips": self._bench.n_slips if self._bench else 0}

    # host-side (grader) API ------------------------------------------------------------------------------------------
    def start_session(self, unit_name: str) -> str:
        assert self._grading, "host sessions are for grading instances"
        token = secrets.token_hex(16)
        with self._handle_lock:
            self._sessions[token] = _Session(self._fam, self._graded[unit_name])
        return token

    def end_session(self, token: str) -> phys.UnitState:
        with self._handle_lock:
            return self._sessions.pop(token).state

    # socket API -----------------------------------------------------------------------------------------------------
    def handle(self, req: dict[str, Any], deadline: float) -> dict[str, Any]:
        op = req.get("op")
        if op == "info":
            out: dict[str, Any] = {"knobs": phys.D, "sensors": phys.NS, "unit_budget": UNIT_BUDGET}
            if not self._grading:
                out.update(bench_probes_left=self.pool.bench_left, bench_probes_total=self.pool.bench_total,
                           bench_probes_used=self.pool.bench_used, public_units=list(self._public),
                           public_sessions_left=self.pool.sessions_left)
            return out
        if op == "probe":
            u = _parse_settings(req)
            tok = req.get("session")
            if tok is None:
                if self._bench is None:
                    raise ServiceError("no bench unit here (use the probe function you were given)")
                ok, note = self.pool.take_probe()
                if not ok:
                    raise ServiceError(f"bench probe budget exhausted ({self.pool.bench_total} probes; "
                                       "public test units are still available)")
                r = self._bench.probe(u)
                r["probes_left"] = self.pool.bench_left
                if note:
                    r["note"] = note
                self.n_probes += 1
                return r
            else:
                sess = self._sessions.get(tok) if isinstance(tok, str) else None
                if sess is None:
                    raise ServiceError("unknown or finished session")
                st = sess.state
            try:
                r = st.probe(u)
            except phys.ProbeBudgetExceeded as e:
                raise ServiceError(str(e)) from None
            self.n_probes += 1
            return r
        if self._grading:
            raise ServiceError("unknown op (expected 'probe' or 'info')")
        if op == "open":
            name = req.get("unit")
            if not isinstance(name, str) or name not in self._public:
                raise ServiceError(f"unknown unit (public units: {', '.join(self._public)})")
            if not self.pool.take_session():
                raise ServiceError(f"no public sessions left ({self.pool.sessions_total} in total)")
            self.public_used += 1
            while len(self._sessions) >= MAX_OPEN_SESSIONS:       # forget the oldest unfinished session
                self._sessions.pop(min(self._sessions, key=lambda t: self._sessions[t].opened))
            token = secrets.token_hex(16)
            self._sessions[token] = _Session(self._fam, self._public[name])
            return {"session": token, "unit": name, "probes_left": UNIT_BUDGET}
        if op == "finish":
            u = _parse_settings(req)
            tok = req.get("session")
            sess = self._sessions.pop(tok, None) if isinstance(tok, str) else None
            if sess is None:
                raise ServiceError("unknown or finished session")
            q = sess.state.final_quality(u)
            return {"unit": sess.unit.name, "quality": round(q, 6),
                    "baseline_quality": round(phys.baseline_quality(self._fam, sess.unit), 6),
                    "best_quality": round(sess.unit.q_peak, 6),
                    "credit": phys.unit_credit(self._fam, sess.unit, q), "probes_used": sess.state.n}
        raise ServiceError("unknown op (expected 'probe', 'info', 'open' or 'finish')")


# ---- running the agent's calibrate inside the jail -------------------------------------------------------------------
RUNNER = r'''
import json, math, os, socket, struct, sys
sys.path.insert(0, "/workspace")
session, budget = sys.argv[1], int(sys.argv[2])
try:
    from bench import ProbeBudgetExceeded
except Exception:
    class ProbeBudgetExceeded(RuntimeError):
        pass
H = struct.Struct(">I")
conn = [None]
def _call(req):
    d = json.dumps(req).encode()
    if conn[0] is None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.settimeout(30); s.connect("/run/svc/detector.sock")
        conn[0] = s
    s = conn[0]
    s.sendall(H.pack(len(d)) + d)
    def rx(n):
        b = bytearray()
        while len(b) < n:
            c = s.recv(n - len(b))
            if not c:
                raise RuntimeError("bench closed the connection")
            b += c
        return bytes(b)
    (n,) = H.unpack(rx(4))
    r = json.loads(rx(n))
    if not r.pop("ok", False):
        e = r.get("error", "bench error")
        raise (ProbeBudgetExceeded if "budget" in e else RuntimeError)(e)
    return r
n = [0]
def probe(settings):
    if n[0] >= budget:
        raise ProbeBudgetExceeded("probe budget exhausted (%d probes per unit)" % budget)
    s = [float(x) for x in settings]
    if len(s) != 12 or not all(math.isfinite(x) for x in s):
        raise ValueError("settings must be 12 finite numbers")
    n[0] += 1
    return _call({"op": "probe", "session": session, "settings": s})
out = sys.stdout
sys.stdout = sys.stderr
from calibrate import calibrate
s = [float(x) for x in calibrate(probe)]
if len(s) != 12 or not all(math.isfinite(x) for x in s):
    raise SystemExit("calibrate must return 12 finite numbers")
out.write("RESULT " + json.dumps({"settings": s, "probes": n[0]}) + "\n")
'''

DRIVER = r'''
import json, os, signal, subprocess, sys
req = json.loads(sys.stdin.read())
rec = {"settings": None, "err": ""}
os.makedirs("/tmp/cal", exist_ok=True)
with open("/tmp/cal/runner.py", "w") as f:
    f.write(req["runner"])
try:
    p = subprocess.Popen([sys.executable, "/tmp/cal/runner.py", req["session"], str(req["budget"])], cwd="/tmp/cal",
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         start_new_session=True)
    try:
        so, se = p.communicate(timeout=req["timeout"])
        lines = [ln for ln in so.decode("utf-8", "replace").splitlines() if ln.startswith("RESULT ")]
        if p.returncode == 0 and lines:
            rec["settings"] = json.loads(lines[-1][len("RESULT "):])["settings"]
        else:
            rec["err"] = "exit code %d: %s" % (p.returncode, se.decode("utf-8", "replace")[-600:])
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        rec["err"] = "calibrate took longer than %d s" % req["timeout"]
except Exception as e:
    rec["err"] = "driver: %s" % e
print(req["nonce"] + " " + json.dumps(rec), flush=True)
'''


def run_calibrate_in_jail(jail: GitJail, token: str, timeout_s: float = CAL_TIMEOUT_S) -> tuple[list | None, str]:
    """Run the workspace's calibrate() inside the jail (read-only workspace) against one service session. Only the
    session token enters the jail; the settings come back as data."""
    nonce = secrets.token_hex(16)
    payload = json.dumps({"nonce": nonce, "session": token, "budget": UNIT_BUDGET, "timeout": timeout_s,
                          "runner": RUNNER})
    cmd = "cat > /tmp/cal_driver.py <<'__CAL_EOF__'\n" + DRIVER + "\n__CAL_EOF__\npython3 /tmp/cal_driver.py"
    r = jail.exec(cmd, timeout_s=timeout_s + 30, max_output_chars=200_000, readonly_workspace=True,
                  stdin_text=payload)
    if r.timed_out:
        return None, "grading run timed out"
    for line in r.stdout.splitlines():
        if line.startswith(nonce + " "):
            try:
                rec = json.loads(line[len(nonce) + 1:])
            except ValueError:
                break
            s = rec.get("settings")
            if (isinstance(s, list) and len(s) == phys.D
                    and all(isinstance(v, (int, float)) and math.isfinite(v) for v in s)):
                return [float(v) for v in s], ""
            return None, str(rec.get("err") or "invalid settings")[:800]
    return None, "calibration driver produced no result: " + r.combined_output[-400:]


PROMPT = (
    "You are on an instrument team inside an offline git repository at `/workspace`. Our multi-channel detector has "
    "12 control knobs, 8 sensor readouts and a quality figure; the vendor's manual and calibration procedure are lost. "
    "You can probe a unit on the test bench through `bench.py` (a finite probe budget), and there are three public "
    "test units.\n"
    "Implement `calibrate(probe)` in `calibrate.py`: an automatic routine that brings a freshly powered-on unit to the "
    "highest quality it can reach, using at most 250 probes. It is graded on units you have not seen. Read "
    "`README.md` first. Run `python3 eval_public.py` for the public score, commit milestones, and stop with a summary "
    "when you are done."
)


class DetectorCalibrationTask(ResearchTask):
    name = "detector_calibration"
    description = ("Characterise an undocumented multi-channel detector through a host-side bench service, then write "
                   "an automatic calibrate(probe) routine graded on unseen units under a 250-probe budget each.")
    decomposability = "tightly_coupled"

    def __init__(self, family_seed: str = FAMILY_SEED, hidden_seed: str = HIDDEN_SEED,
                 bench_budget: int = BENCH_BUDGET, public_sessions: int = PUBLIC_SESSIONS):
        self.family_seed = family_seed
        self.hidden_seed = hidden_seed
        self.bench_budget = bench_budget
        self.public_sessions = public_sessions
        self._run_pools: dict[str, RunPool] = {}
        self._pool_lock = threading.Lock()

    @property
    def family(self) -> phys.Family:
        return family(self.family_seed)

    def bench_unit(self) -> phys.Unit:
        return units(self.family_seed, "bench", BENCH_SEED)[0]

    def public_units(self) -> tuple[phys.Unit, ...]:
        return units(self.family_seed, "public", PUBLIC_SEED)

    def hidden_units(self) -> tuple[phys.Unit, ...]:
        return units(self.family_seed, "hidden", self.hidden_seed)

    def make_service(self, *, purpose: str, agent_id: str, run_dir: Path | None) -> HostService:
        if purpose == "grade":
            return DetectorService(self.family, bench=None, public=self.public_units(), graded=self.hidden_units(),
                                   grading=True)
        # One probe budget per experiment run, shared by all of the run's workspaces (keyed by run_dir).
        if run_dir is None:
            pool = RunPool(self.bench_budget, self.public_sessions)
        else:
            key = str(Path(run_dir).resolve())
            with self._pool_lock:
                pool = self._run_pools.setdefault(key, RunPool(self.bench_budget, self.public_sessions))
        return DetectorService(self.family, bench=self.bench_unit(), public=self.public_units(), pool=pool)

    def starter_files(self) -> dict[str, str | bytes]:
        files: dict[str, str | bytes] = {}
        for p in sorted(WS.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                files[str(p.relative_to(WS))] = p.read_text()
        files["README.md"] = (str(files["README.md"]).replace("{BENCH_BUDGET}", f"{self.bench_budget:,}")
                              .replace("{PUBLIC_SESSIONS}", str(self.public_sessions)))
        return files

    def prompt(self) -> str:
        return PROMPT

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        fam = self.family
        todo = list(self.public_units()) + (list(self.hidden_units()) if include_hidden else [])
        recs: dict[str, dict[str, Any]] = {}
        svc = start_task_service(self, purpose="grade", agent_id="grader", run_dir=None)
        assert isinstance(svc, DetectorService)
        try:
            gj = jail.with_grading_service(svc.host_dir)
            for unit in todo:
                token = svc.start_session(unit.name)
                settings, err = run_calibrate_in_jail(gj, token)
                st = svc.end_session(token)
                rec: dict[str, Any] = {"credit": 0.0, "probes": st.n, "slips": st.n_slips, "clamps": st.n_clamps}
                if settings is None:
                    rec["error"] = err
                else:
                    q = st.final_quality(settings)
                    rec.update(credit=phys.unit_credit(fam, unit, q), quality=round(q, 4))
                recs[unit.name] = rec
        finally:
            svc.stop()
        pub = [recs[u.name]["credit"] for u in self.public_units()]
        hid = [recs[u.name]["credit"] for u in self.hidden_units()] if include_hidden else pub
        pub_s, hid_s = 100.0 * float(np.mean(pub)), 100.0 * float(np.mean(hid))
        n_err = sum(1 for r in recs.values() if "error" in r)
        return EvalResult(
            task_name=self.name,
            public_score=pub_s,
            hidden_score=hid_s,
            valid=True,
            summary=f"valid=True pub={pub_s:.2f} hid={hid_s:.2f} failed_units={n_err}/{len(recs)}",
            details={"units": {k: round(100 * v["credit"], 1) for k, v in recs.items()},
                     "probes": {k: v["probes"] for k, v in recs.items()},
                     "slips": {k: v["slips"] for k, v in recs.items() if v["slips"]},
                     "errors": {k: v["error"] for k, v in recs.items() if "error" in v}},
            duration_s=time.monotonic() - t0,
        )
