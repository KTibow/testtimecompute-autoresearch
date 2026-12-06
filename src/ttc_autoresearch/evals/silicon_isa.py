"""Task: bring up an undocumented NPU (lost vendor manual) and write a fast code generator for it.

Design source: docs/data/swarm_research_hydrogen_2026-12-06.md, "Task 2: undocumented_silicon_isa". Undocumented but
verifiable: the only ground truth is a board the agent can run programs on. The ISA (encoding, register counts,
semantics incl. 24-bit vector lanes that wrap or saturate), the timing model (RAW latencies, banked memory, branch
penalty) and 5 high-leverage instructions absent from the example (DBNZ, VMAC, VLDS, VRED, RQ) are randomised from a
secret seed and live ONLY in this host process (silicon_isa_hw). The agent reaches the simulator through a host-side
service (NpuService, ttc_autoresearch.services) mounted at /run/svc/npu.sock, with a finite probe budget per instance.

Workspace: README.md (the story, the board protocol, the ABI), npu_run.py (client), workload.py (reference semantics,
layout, case generator), examples/dot.bin (one known-good 14-instruction dot product, the only hint), kernel.py (stub
for the deliverable `compile_kernel(M, K, shift) -> bytes`), eval_public.py and tests/public_cases.json.

Grading never runs agent code on the host: compile_kernel runs INSIDE the jail (read-only workspace, no board, shapes
on stdin), its bytes come back as data and are simulated on the host against hidden data. Per shape: 0 if the program
faults, exceeds 3 x naive + 10000 cycles, or any y word is wrong; else 0.25 + 0.75 * clamp(u, 0, 1)^1.5 with
u = log(naive / cycles) / log(naive / target), naive = the generalised-example scalar loop's cycles (the 25-point
floor), target = TARGET_FACTOR x the host reference generator's cycles. Score = 100 x mean; public = same on 4 shapes.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import secrets
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.evals import silicon_isa_gen as gen
from ttc_autoresearch.evals import silicon_isa_hw as hw
from ttc_autoresearch.jail import GitJail
from ttc_autoresearch.services import HostService, ServiceError

DATA = Path(__file__).parent / "data" / "silicon_isa"
WS = DATA / "workspace"
ISA_SEED = "silicon-isa-hidden-2026-12-06-08a7c4e19b"      # never enters the workspace
HIDDEN_SEED = "silicon-isa-shapes-2026-12-06-5d21f0b8e3"  # hidden shapes + data
PUBLIC_SHAPES = [(12, 24, 8), (5, 13, 6), (40, 64, 10), (29, 51, 9)]
PUBLIC_CASE_SEED = "public"
N_HIDDEN = 20
TARGET_FACTOR = 0.9
PROBE_BUDGET = 4000            # runs per service instance (i.e. per workspace)
PROBE_MAX_CYCLES = 1_000_000
COMPILE_TIMEOUT_S = 20
COMPILE_BUDGET_S = 240
MAX_PROGRAM_BYTES = 4 * hw.MAX_PROGRAM_WORDS

def _load_workload():
    name = "_silicon_isa_workload"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, WS / "workload.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    sys.modules[name] = mod
    return mod


WL = _load_workload()


@lru_cache(maxsize=4)
def isa_for(seed: str = ISA_SEED) -> hw.Isa:
    return hw.make_isa(seed)


def hidden_shapes(seed: str = HIDDEN_SEED, n: int = N_HIDDEN) -> list[tuple[int, int, int]]:
    r = random.Random(seed)
    (m0, m1), (k0, k1), (s0, s1) = WL.SHAPE_LIMITS["M"], WL.SHAPE_LIMITS["K"], WL.SHAPE_LIMITS["shift"]
    fixed = [(1, r.randint(k0, 9), r.randint(s0, s1)), (m1, k1, r.randint(s0, s1)),
             (r.randint(2, m1), 8 * r.randint(2, 9), r.randint(s0, s1)),
             (r.randint(2, m1), 2 * r.randint(10, 39) + 1, r.randint(s0, s1))]
    out = list(fixed)
    seen = set(out) | set(PUBLIC_SHAPES)
    while len(out) < n:
        s = (r.randint(2, m1), r.randint(2, k1), r.randint(s0, s1))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def credit(ok: bool, cycles: int, naive: int, target: float) -> float:
    if not ok:
        return 0.0
    u = math.log(naive / max(1, cycles)) / math.log(naive / target)
    return 0.25 + 0.75 * max(0.0, min(1.0, u)) ** 1.5


def cycle_limit(naive: int) -> int:
    return 3 * naive + 10000


def simulate(isa: hw.Isa, words: list[int], case: dict, max_cycles: int) -> tuple[bool, dict]:
    mem: list[int] = []
    r = hw.run(isa, words, WL.memory_image(case), max_cycles=max_cycles, mem_out=mem)
    y0 = WL.layout(case["M"], case["K"])["y"]
    ok = r["status"] == "HALT" and mem[y0:y0 + case["M"]] == WL.expected(case)
    return ok, r


@lru_cache(maxsize=8)
def calibrate(isa_seed: str, shapes: tuple, case_seed: str) -> tuple:
    """(name, M, K, shift, case_seed, naive_cycles, target_cycles, ref_name) per shape. Deterministic."""
    isa = isa_for(isa_seed)
    rows = []
    for idx, (M, K, sh) in enumerate(shapes):
        cs = f"{case_seed}/{idx}"
        case = WL.make_case(M, K, sh, cs)
        ok, rn = simulate(isa, gen.gen_naive(isa, M, K, sh), case, 10 ** 8)
        assert ok, f"naive generator wrong on {(M, K, sh)}"

        def evaluate(w: list[int]) -> int | None:
            good, r = simulate(isa, w, case, 10 ** 8)
            return r["cycles"] if good else None
        ref_name, ref_words = gen.gen_reference(isa, M, K, sh, evaluate)
        ref_cyc = evaluate(ref_words)
        rows.append((f"{'p' if case_seed == PUBLIC_CASE_SEED else 'h'}{idx + 1:02d}", M, K, sh, cs, rn["cycles"],
                     round(TARGET_FACTOR * ref_cyc, 1), ref_name))
    return tuple(rows)


def public_cases(isa_seed: str = ISA_SEED) -> list[dict[str, Any]]:
    return [dict(zip(("name", "M", "K", "shift", "case_seed", "naive_cycles", "target_cycles"), row[:7]))
            for row in calibrate(isa_seed, tuple(PUBLIC_SHAPES), PUBLIC_CASE_SEED)]


def hidden_cases(isa_seed: str = ISA_SEED, shape_seed: str = HIDDEN_SEED) -> list[dict[str, Any]]:
    return [dict(zip(("name", "M", "K", "shift", "case_seed", "naive_cycles", "target_cycles", "ref"), row))
            for row in calibrate(isa_seed, tuple(hidden_shapes(shape_seed)), shape_seed + "/data")]


def example_program(isa: hw.Isa) -> bytes:
    """dot.bin: mem[128] = sum_{i<16} mem[i] * mem[64 + i], using only LI LD ALU(MUL, ADD) ADDI BNE ST HALT."""
    e = lambda *a, **k: hw.encode(isa, *a, **k)  # noqa: E731
    words = [e("LI", 1, imm=0), e("LI", 2, imm=64), e("LI", 3, imm=16), e("LI", 4, imm=0),
             e("LD", 5, 1, imm=0), e("LD", 6, 2, imm=0), e("ALU", 7, 5, 6, sub="MUL"), e("ALU", 4, 4, 7, sub="ADD"),
             e("ADDI", 1, 1, imm=1), e("ADDI", 2, 2, imm=1), e("ADDI", 3, 3, imm=-1), e("BNE", 3, 0, imm=-7),
             e("ST", 4, 0, imm=128), e("HALT")]
    return hw.to_bytes(words)


# ---- the board: host-side simulator service -----------------------------------------------------------------------
class SharedBudget:
    """One bench board's run budget, shared by every workspace of one experiment run (single, restarts, every
    subagent clone, every swarm agent/island): probes are a compute resource, so multi-agent methods must not get
    one board per agent (2026-12-06 fairness fix)."""

    def __init__(self, total: int):
        self.total = total
        self.used = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        with self._lock:
            if self.used >= self.total:
                return False
            self.used += 1
            return True

    @property
    def left(self) -> int:
        return self.total - self.used


class NpuService(HostService):
    name = "npu"
    max_request_bytes = 1 << 20
    handle_timeout_s = 10.0

    def __init__(self, isa: hw.Isa, budget: int | SharedBudget = PROBE_BUDGET):
        super().__init__()
        self._isa = isa
        self._shared = budget if isinstance(budget, SharedBudget) else SharedBudget(budget)
        self.budget = self._shared.total
        self.used = 0  # runs by THIS instance (the shared board's total is self._shared.used)
        self.by_status: dict[str, int] = {}

    def extra_stats(self) -> dict[str, Any]:
        return {"budget": self.budget, "runs": self.used, "board_runs_total": self._shared.used,
                "by_status": dict(self.by_status)}

    def handle(self, req: dict[str, Any], deadline: float) -> dict[str, Any]:
        op = req.get("op")
        if op == "info":
            return {"budget_left": self._shared.left, "budget_total": self.budget,
                    "mem_words": hw.MEM_WORDS, "max_program_words": hw.MAX_PROGRAM_WORDS,
                    "max_cycles": PROBE_MAX_CYCLES}
        if op != "run":
            raise ServiceError("unknown op (expected 'run' or 'info')")
        prog = req.get("program")
        if not isinstance(prog, str) or len(prog) > 2 * MAX_PROGRAM_BYTES:
            raise ServiceError(f"'program' must be a hex string of at most {MAX_PROGRAM_BYTES} bytes")
        try:
            data = bytes.fromhex(prog)
        except ValueError as e:
            raise ServiceError("'program' is not valid hex") from e
        if len(data) % 4:
            raise ServiceError("program length must be a multiple of 4 bytes")
        segs = req.get("mem") or []
        mem_init: list[tuple[int, list[int]]] = []
        total = 0
        if not isinstance(segs, list):
            raise ServiceError("'mem' must be a list of [address, [words...]]")
        for seg in segs:
            if not (isinstance(seg, list) and len(seg) == 2 and isinstance(seg[0], int) and isinstance(seg[1], list)):
                raise ServiceError("'mem' entries must be [address, [words...]]")
            addr, vals = seg
            total += len(vals)
            if total > hw.MEM_WORDS or addr < 0 or addr + len(vals) > hw.MEM_WORDS:
                raise ServiceError("'mem' segment out of range")
            if not all(isinstance(v, int) and not isinstance(v, bool) and -2 ** 31 <= v < 2 ** 31 for v in vals):
                raise ServiceError("memory words must be int32")
            mem_init.append((addr, vals))
        mc = req.get("max_cycles", 200_000)
        if not isinstance(mc, int) or not 1 <= mc <= PROBE_MAX_CYCLES:
            raise ServiceError(f"'max_cycles' must be an integer in [1, {PROBE_MAX_CYCLES}]")
        dump = req.get("dump") or []
        if not isinstance(dump, list) or len(dump) > 64:
            raise ServiceError("'dump' must be a list of at most 64 [address, count] pairs")
        dsum = 0
        for dp in dump:
            if not (isinstance(dp, list) and len(dp) == 2 and all(isinstance(v, int) for v in dp)):
                raise ServiceError("'dump' entries must be [address, count]")
            dsum += dp[1]
            if dp[0] < 0 or dp[1] < 0 or dp[0] + dp[1] > hw.MEM_WORDS or dsum > hw.MEM_WORDS:
                raise ServiceError("'dump' range out of memory")
        if not self._shared.take():
            raise ServiceError(f"probe budget exhausted ({self.budget} runs per board)")
        self.used += 1
        try:
            r = hw.run(self._isa, hw.from_bytes(data), mem_init, max_cycles=mc, deadline=deadline,
                       want_regs=bool(req.get("regs")), dump_mem=[tuple(d) for d in dump])
        except hw.SimTimeout as e:
            self.by_status["WALL_LIMIT"] = self.by_status.get("WALL_LIMIT", 0) + 1
            raise ServiceError("run exceeded the board's wall-time limit; lower max_cycles") from e
        self.by_status[r["status"]] = self.by_status.get(r["status"], 0) + 1
        r["budget_left"] = self._shared.left
        return r


# ---- running the agent's generator inside the jail ---------------------------------------------------------------
DRIVER = r'''
import json, os, signal, subprocess, sys, time
req = json.loads(sys.stdin.read())
nonce, per, budget, maxb = req["nonce"], req["timeout"], req["budget"], req["maxb"]
os.makedirs("/tmp/npc", exist_ok=True)
out_path = "/tmp/npc/prog.bin"
snippet = ("import sys\nsys.path.insert(0, '/workspace')\nfrom kernel import compile_kernel\n"
           "b = compile_kernel(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))\n"
           "if not isinstance(b, (bytes, bytearray)):\n    raise SystemExit('compile_kernel must return bytes')\n"
           "open(sys.argv[4], 'wb').write(bytes(b))\n")
env = dict(os.environ, NPU_DISABLED="1")
t0 = time.time()
for name, M, K, sh in req["shapes"]:
    try:
        os.remove(out_path)
    except OSError:
        pass
    left = budget - (time.time() - t0)
    rec = {"name": name, "hex": None, "err": ""}
    if left < 1:
        rec["err"] = "grading time budget exhausted"
        print(nonce + " " + json.dumps(rec), flush=True)
        continue
    try:
        p = subprocess.Popen([sys.executable, "-c", snippet, str(M), str(K), str(sh), out_path], cwd="/tmp/npc",
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             start_new_session=True, env=env)
        try:
            _, err = p.communicate(timeout=min(per, left))
            if p.returncode != 0:
                rec["err"] = "exit code %d: %s" % (p.returncode, err.decode("utf-8", "replace")[-600:])
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.communicate()
            rec["err"] = "compile_kernel timed out"
        if not rec["err"]:
            if os.path.isfile(out_path) and not os.path.islink(out_path) and os.path.getsize(out_path) <= maxb:
                with open(out_path, "rb") as f:
                    rec["hex"] = f.read().hex()
            else:
                rec["err"] = "no program produced (or larger than %d bytes)" % maxb
    except Exception as e:
        rec["err"] = "driver: %s" % e
    print(nonce + " " + json.dumps(rec), flush=True)
'''


def compile_in_jail(jail: GitJail, shapes: list[tuple[str, int, int, int]]) -> tuple[dict[str, bytes | None],
                                                                                      dict[str, str]]:
    """Run compile_kernel for every shape inside the jail (read-only workspace, no board). Only shapes enter."""
    nonce = secrets.token_hex(16)
    payload = json.dumps({"nonce": nonce, "timeout": COMPILE_TIMEOUT_S, "budget": COMPILE_BUDGET_S,
                          "maxb": MAX_PROGRAM_BYTES, "shapes": [list(s) for s in shapes]})
    cmd = "cat > /tmp/npc_driver.py <<'__NPC_EOF__'\n" + DRIVER + "\n__NPC_EOF__\npython3 /tmp/npc_driver.py"
    r = jail.exec(cmd, timeout_s=COMPILE_BUDGET_S + 60, max_output_chars=50_000_000, readonly_workspace=True,
                  stdin_text=payload)
    progs: dict[str, bytes | None] = {s[0]: None for s in shapes}
    errors: dict[str, str] = {s[0]: "generator driver produced no result" for s in shapes}
    if r.timed_out:
        errors = {s[0]: "grading run timed out" for s in shapes}
    seen: set = set()
    for line in r.stdout.splitlines():
        if not line.startswith(nonce + " "):
            continue
        try:
            rec = json.loads(line[len(nonce) + 1:])
        except ValueError:
            continue
        name = rec.get("name")
        if name not in progs or name in seen:
            continue
        seen.add(name)
        hx = rec.get("hex")
        if isinstance(hx, str):
            try:
                b = bytes.fromhex(hx)
                if len(b) <= MAX_PROGRAM_BYTES:
                    progs[name] = b
            except ValueError:
                pass
        errors[name] = "" if progs[name] is not None else (rec.get("err") or "no program produced")
    return progs, {k: v for k, v in errors.items() if v}


def score_cases(isa: hw.Isa, progs: dict[str, bytes | None], cases: list[dict[str, Any]],
                errors: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in cases:
        name = c["name"]
        rec: dict[str, Any] = {"credit": 0.0, "cycles": None}
        b = progs.get(name)
        if b is None:
            rec["error"] = errors.get(name, "no program")
        elif len(b) % 4:
            rec["error"] = "program length is not a multiple of 4 bytes"
        else:
            case = WL.make_case(c["M"], c["K"], c["shift"], c["case_seed"])
            ok, r = simulate(isa, hw.from_bytes(b), case, cycle_limit(c["naive_cycles"]))
            rec["cycles"] = r["cycles"]
            rec["status"] = r["status"]
            if not ok:
                rec["error"] = "wrong output" if r["status"] == "HALT" else r["status"]
            rec["credit"] = credit(ok, r["cycles"], c["naive_cycles"], c["target_cycles"])
        out[name] = rec
    score = 100.0 * sum(v["credit"] for v in out.values()) / max(1, len(out))
    return {"score": score, "cases": out}


PROMPT = (
    "You are on a hardware bring-up team inside an offline git repository at `/workspace`. We have working silicon "
    "for a custom NPU, but the vendor's ISA manual and toolchain are lost. All we have is a development board you can "
    "run programs on (`npu_run.py`), one known-good program (`examples/dot.bin`, described in `README.md`), and the "
    "workload our customers need, specified in Python (`workload.py`).\n"
    "Work out how the machine encodes and executes instructions and how long things take, then implement "
    "`compile_kernel(M, K, shift) -> bytes` in `kernel.py`: a code generator that emits the fastest correct NPU "
    "program for any shape in the documented ranges. It is graded offline on shapes and data you have not seen: "
    "every output must be exact, and fewer cycles score higher. Read `README.md` first. Run `python3 eval_public.py` "
    "for the public score, commit milestones, and stop with a summary when you are done."
)


class SiliconIsaTask(ResearchTask):
    name = "silicon_isa"
    description = ("Reverse-engineer an undocumented, seeded NPU ISA and timing model through a host-side board "
                   "service, then write a code generator for a quantised GEMV kernel graded by cycles on unseen shapes.")
    decomposability = "tightly_coupled"

    def __init__(self, isa_seed: str = ISA_SEED, shape_seed: str = HIDDEN_SEED, probe_budget: int = PROBE_BUDGET):
        self.isa_seed = isa_seed
        self.shape_seed = shape_seed
        self.probe_budget = probe_budget
        self._run_budgets: dict[str, SharedBudget] = {}
        self._budget_lock = threading.Lock()

    @property
    def isa(self) -> hw.Isa:
        return isa_for(self.isa_seed)

    def public(self) -> list[dict[str, Any]]:
        return public_cases(self.isa_seed)

    def hidden(self) -> list[dict[str, Any]]:
        return hidden_cases(self.isa_seed, self.shape_seed)

    def make_service(self, *, purpose: str, agent_id: str, run_dir: Path | None) -> HostService:
        # One board per experiment run, shared by all of the run's workspaces (keyed by run_dir).
        if run_dir is None:
            return NpuService(self.isa, budget=self.probe_budget)
        key = str(Path(run_dir).resolve())
        with self._budget_lock:
            shared = self._run_budgets.setdefault(key, SharedBudget(self.probe_budget))
        return NpuService(self.isa, budget=shared)

    def starter_files(self) -> dict[str, str | bytes]:
        files: dict[str, str | bytes] = {}
        for p in sorted(WS.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                files[str(p.relative_to(WS))] = p.read_bytes()
        files["README.md"] = files["README.md"].decode().replace("{PROBE_BUDGET}", str(self.probe_budget))  # type: ignore[union-attr]
        files["examples/dot.bin"] = example_program(self.isa)
        files["tests/public_cases.json"] = json.dumps(self.public(), indent=1) + "\n"
        return files

    def prompt(self) -> str:
        return PROMPT

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        pub_cases = self.public()
        hid_cases = self.hidden() if include_hidden else []
        shapes = [(c["name"], c["M"], c["K"], c["shift"]) for c in pub_cases + hid_cases]
        progs, errors = compile_in_jail(jail, shapes)
        t_compile = time.monotonic() - t0
        pub = score_cases(self.isa, progs, pub_cases, errors)
        hid = score_cases(self.isa, progs, hid_cases, errors) if include_hidden else pub
        n_ok = sum(1 for v in hid["cases"].values() if v["credit"] > 0)
        return EvalResult(
            task_name=self.name,
            public_score=pub["score"],
            hidden_score=hid["score"],
            valid=True,
            summary=f"valid=True pub={pub['score']:.2f} hid={hid['score']:.2f} correct={n_ok}/{len(hid['cases'])}",
            details={"hidden_cases": {k: round(100 * v["credit"], 1) for k, v in hid["cases"].items()},
                     "public_cases": {k: round(100 * v["credit"], 1) for k, v in pub["cases"].items()},
                     "hidden_cycles": {k: v["cycles"] for k, v in hid["cases"].items()},
                     "errors": {k: v.get("error") for k, v in {**pub["cases"], **hid["cases"]}.items()
                                if v.get("error")},
                     "compile_s": round(t_compile, 1)},
            duration_s=time.monotonic() - t0,
        )
