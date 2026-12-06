"""Task: hand-optimise 10 kernels in assembly for a custom VLIW / banked-scratchpad accelerator (Kestrel-8).

Why this task (2026-12-05, Neon OOD design #1): spec-to-code tasks saturate; writing and scheduling kernels for a
brand-new accelerator that exists only here (no compiler, no pretraining idioms) is real engineering with no "done"
signal. The machine: 2 scalar + 2 vector (8 x int32) + 2 memory + 1 DMA + 1 branch slots per bundle, exposed
multi-cycle latencies with an interlocked scoreboard (wrong schedules are slow, never wrong), a scratchpad of 8
row-interleaved banks with conflict stalls, and an asynchronous FIFO DMA engine between DRAM and the scratchpad
(compute cannot touch DRAM). The agent gets the ISA manual, assembler, cycle-accurate simulator, the kernels'
reference semantics in Python, and 2 public cases per kernel.

Grading is entirely host-side and runs no agent code: each `solutions/<kernel>.s` is assembled and simulated by the
host's pristine copy of the toolchain on 3 hidden cases per kernel (secret shapes inside the documented ranges and
secret data). Any wrong output word (or fault / cycle-limit overrun) on any case zeros the kernel. A correct case
earns 0.1 + 0.9 * clamp(u, 0, 1)^1.5 with u = log(naive/cycles) / log(naive/target), where `naive` is our plain
scalar reference's cycle count on that case and `target` is 0.8 x our hand-scheduled strong reference's. The score
is the mean over kernels (x100). Public score: the same formula on the public cases shipped in the workspace.
"""

from __future__ import annotations

import importlib.util
import threading
import json
import random
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

DATA = Path(__file__).parent / "data" / "accel_kernels"
WS = DATA / "workspace"
CALIBRATION = DATA / "calibration.json"
HIDDEN_SEED = "kestrel-hidden-2026-12-05-c41f9e07b2"   # never enters the workspace
TARGET_FACTOR = 0.8

KERNEL_NAMES = ("dot", "gemv", "gemm", "conv3x3", "scan", "hist", "transpose", "fir", "spmv", "median3x3")

PUBLIC_CASES: list[tuple[str, dict[str, Any], int]] = [
    ("dot", {"n": 2048}, 1), ("dot", {"n": 704, "vals": "full"}, 2),
    ("gemv", {"m": 32, "n": 128}, 1), ("gemv", {"m": 8, "n": 40}, 2),
    ("gemm", {"M": 16, "N": 24, "K": 32}, 1), ("gemm", {"M": 8, "N": 8, "K": 8}, 2),
    ("conv3x3", {"H": 16, "W": 48}, 1), ("conv3x3", {"H": 5, "W": 8}, 2),
    ("scan", {"n": 2048}, 1), ("scan", {"n": 576, "vals": "full"}, 2),
    ("hist", {"n": 2048}, 1), ("hist", {"n": 512, "vals": "skew"}, 2),
    ("transpose", {"R": 32, "C": 48}, 1), ("transpose", {"R": 8, "C": 16}, 2),
    ("fir", {"n": 512, "T": 13}, 1), ("fir", {"n": 1024, "T": 3}, 2),
    ("spmv", {"m": 100, "n": 300, "nnz_max": 1200}, 1), ("spmv", {"m": 9, "n": 13, "nnz_max": 100}, 2),
    ("median3x3", {"H": 16, "W": 48}, 1), ("median3x3", {"H": 4, "W": 16}, 2),
]


def _hidden_params(k: str, tier: int, r: random.Random) -> dict[str, Any]:
    """tier 0: large, tier 1: anywhere in range, tier 2: small / edge."""
    lo, hi = {0: (0.6, 1.0), 1: (0.0, 1.0), 2: (0.0, 0.25)}[tier]

    def pick(a: int, b: int) -> int:
        return max(a, min(b, a + int((b - a) * r.uniform(lo, hi) + 0.5)))

    if k in ("dot", "scan", "hist"):
        p: dict[str, Any] = {"n": 64 * pick(8, 128)}
        if k == "hist":
            p["vals"] = r.choice(["uniform", "skew"])
        else:
            p["vals"] = r.choice(["mid", "full", "small"])
        return p
    if k == "gemv":
        return {"m": 8 * pick(1, 8), "n": 8 * pick(4, 32), "vals": r.choice(["small", "full"])}
    if k == "gemm":
        return {"M": 8 * pick(1, 4), "N": 8 * pick(1, 4), "K": 8 * pick(1, 4), "vals": r.choice(["small", "full"])}
    if k in ("conv3x3", "median3x3"):
        W = 8 * pick(1, 16)
        return {"W": W, "H": pick(4, min(64, 2048 // W))}
    if k == "transpose":
        R = 8 * pick(1, 16)
        return {"R": R, "C": 8 * pick(1, min(16, 8192 // (8 * R)))}
    if k == "fir":
        T = pick(1, 32) if tier != 2 else r.choice([1, 2, 5])
        return {"T": T, "n": 64 * pick(4, min(64, 16384 // T // 64)), "vals": r.choice(["small", "full"])}
    if k == "spmv":
        m, n = pick(8, 256), pick(8, 1024)
        return {"m": m, "n": n, "nnz_max": pick(m, 4096), "vals": r.choice(["small", "full"])}
    raise KeyError(k)


def hidden_cases() -> list[tuple[str, dict[str, Any], int]]:
    r = random.Random(HIDDEN_SEED)
    out = []
    for k in KERNEL_NAMES:
        for tier in range(3):
            out.append((k, _hidden_params(k, tier, r), r.randrange(1 << 30)))
    return out


def case_id(k: str, params: dict[str, Any], seed: int) -> str:
    return f"{k}:{json.dumps(params, sort_keys=True)}:{seed}"


_KESTREL_LOCK = threading.Lock()
_KESTREL_MOD = None


def kestrel():
    """Import the pristine toolchain shipped to the workspace (as an isolated package name).

    Thread-safe: run_exp grades several runs concurrently in one process. Previously a second thread could find the
    package in sys.modules before its submodules were imported and fail with "no attribute 'kernels'".
    """
    global _KESTREL_MOD
    if _KESTREL_MOD is not None:
        return _KESTREL_MOD
    with _KESTREL_LOCK:
        if _KESTREL_MOD is not None:
            return _KESTREL_MOD
        name = "_accel_kernels_kestrel"
        mod = sys.modules.get(name)
        if mod is None or not all(hasattr(mod, sub) for sub in ("asm", "sim", "kernels")):
            spec = importlib.util.spec_from_file_location(name, WS / "kestrel" / "__init__.py",
                                                          submodule_search_locations=[str(WS / "kestrel")])
            mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
            sys.modules[name] = mod
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            for sub in ("asm", "sim", "kernels"):  # noqa: B007
                importlib.import_module(f"{name}.{sub}")
        _KESTREL_MOD = mod
        return mod


@lru_cache(maxsize=1)
def calibration() -> dict[str, dict[str, int]]:
    return json.loads(CALIBRATION.read_text())


def manifest(cases: list[tuple[str, dict[str, Any], int]]) -> list[dict[str, Any]]:
    cal = calibration()
    return [{"kernel": k, "params": p, "seed": s, "naive_cycles": cal[case_id(k, p, s)]["naive"],
             "target_cycles": cal[case_id(k, p, s)]["target"]} for k, p, s in cases]


def workspace_files() -> dict[str, str | bytes]:
    files: dict[str, str | bytes] = {}
    for p in sorted(WS.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            files[str(p.relative_to(WS))] = p.read_bytes()
    return files


def read_solutions(jail: GitJail) -> dict[str, str | None]:
    """Agent assembly is plain data: read on the host (paths may not escape the workspace), never executed."""
    out: dict[str, str | None] = {}
    for k in KERNEL_NAMES:
        try:
            out[k] = kestrel().kernels.read_solution(jail.resolve_workspace_path(f"solutions/{k}.s"))
        except (OSError, ValueError):
            out[k] = None
    return out


PROMPT = (
    "You are a performance engineer working inside an offline git repository at `/workspace`.\n"
    "Our new accelerator, Kestrel-8, has no compiler yet. `ISA.md` is the hardware manual; `kestrel/` holds the "
    "assembler and the cycle-accurate simulator (the simulator is the ground truth for timing and semantics). "
    "Read `README.md`. Write the 10 kernels described in `kestrel/kernels.py` in Kestrel-8 assembly as "
    "`solutions/<kernel>.s`: every kernel must produce bit-exact outputs for every valid shape in its documented "
    "range (you are graded on hidden shapes and data), and should run in as few cycles as possible - each kernel "
    "earns credit on a log scale between a plain scalar implementation and an aggressively optimised one.\n"
    "Run `python3 eval_public.py` for the public score and `python3 check.py <kernel>` for per-case results and "
    "stall breakdowns, commit milestones, and stop with a summary when you are done."
)


class AccelKernelsTask(ResearchTask):
    name = "accel_kernels"
    description = ("Hand-write and schedule 10 kernels in assembly for a custom VLIW/SIMD accelerator with banked "
                   "scratchpad and async DMA; graded by cycle count on hidden shapes.")
    decomposability = "highly_decomposable"

    def __init__(self) -> None:
        self.public = list(PUBLIC_CASES)
        self.hidden = hidden_cases()

    def starter_files(self) -> dict[str, str | bytes]:
        files = workspace_files()
        files["tests/public_cases.json"] = json.dumps(manifest(self.public), indent=1) + "\n"
        return files

    def work_items(self) -> list[tuple[str, str]]:
        return [(k, f"kernel `{k}`: `solutions/{k}.s` (spec in `kestrel/kernels.py`)") for k in KERNEL_NAMES]

    def prompt(self) -> str:
        return PROMPT

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        sources = read_solutions(jail)
        score = kestrel().kernels.score_solutions
        pub = score(sources, manifest(self.public))
        hid = score(sources, manifest(self.hidden)) if include_hidden else pub
        per = {k: round(100 * v["credit"], 2) for k, v in hid["kernels"].items()}
        return EvalResult(
            task_name=self.name,
            public_score=pub["score"],
            hidden_score=hid["score"],
            valid=True,
            summary=f"valid=True pub={pub['score']:.2f} hid={hid['score']:.2f} "
                    + " ".join(f"{k}={v:.0f}" for k, v in per.items()),
            details={"hidden_kernels": per, "public_kernels": {k: round(100 * v["credit"], 2)
                                                               for k, v in pub["kernels"].items()},
                     "hidden_cases": {k: v["cases"] for k, v in hid["kernels"].items()},
                     "errors": {k: v.get("error") for k, v in hid["kernels"].items() if v.get("error")}},
            duration_s=time.monotonic() - t0,
        )
