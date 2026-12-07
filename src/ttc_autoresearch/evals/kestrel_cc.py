"""Task: write an optimising compiler from a small loop language (KL) to the invented Kestrel-8 accelerator.

Why this task (2026-12-05, commission after the itemloop control): tasks made of a known list of independent items
are solved as well by a scripted per-item for-loop as by any multi-agent method. Here the deliverable is ONE general
artifact - a compiler - graded on programs nobody in the jail has seen, so there is no item list to loop over; the
work is a set of interacting passes (vectorisation, if-conversion, scheduling, register allocation, DMA overlap,
scratchpad layout) inside one code base. Design sources: docs/data/task_designs_neon_2026-12-05.md (vliw_cc) and
docs/data/task_designs_hydrogen_2026-12-05.md (spatial_cc). The machine and toolchain are the accel_kernels ones.

Workspace: the KL spec and reference interpreter, the Kestrel-8 manual, assembler and simulator, a working but naive
compiler (scalar code, one op per bundle, load-everything-then-compute DMA), 20 public example programs and
eval_public.py. Grading never runs agent code on the host: the agent's compiler runs INSIDE the jail (read-only
workspace, fresh tmpfs /tmp, no network) on the program sources only; the assembly comes back as data and is
assembled and simulated on the host by the pristine toolchain against hidden input data and expected outputs, which
never enter the jail. Hidden programs are 36 fresh draws from the program generator (kestrel_cc_gen.py) under a
secret seed, with secret shapes and data.

Per program: 0 if any output word is wrong (or fault / cycle limit 2 x naive + 10000 / no assembly), else
0.1 + 0.9 * clamp(u, 0, 1)^1.5 with u = log(naive/cycles) / log(naive/target), naive = the starter compiler's
cycles, target = TARGET_FACTOR (0.82) x our reference optimising compiler's cycles (data/kestrel_cc/ref_cc, host-only).
Score = 100 x mean over programs; the public score is the same formula on the public programs.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import secrets
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.evals.kestrel_cc_gen import FAMILIES, generate
from ttc_autoresearch.jail import GitJail

DATA = Path(__file__).parent / "data" / "kestrel_cc"
WS = DATA / "workspace"
REF_CC = DATA / "ref_cc"
CALIBRATION = DATA / "calibration.json"
HIDDEN_SEED = "kestrel-cc-hidden-2026-12-05-7f3a91c2d8e4"   # never enters the workspace
PUBLIC_SEED = "kestrel-cc-public-2026-12-05"
TARGET_FACTOR = 0.82                          # target = 0.82 x the reference compiler's cycles
HIDDEN_PER_FAMILY, HIDDEN_EXTRA = 2, 6        # 36 hidden programs
PUBLIC_PER_FAMILY, PUBLIC_EXTRA = 1, 5        # 20 public programs
COMPILE_TIMEOUT_S = 20                        # per program
COMPILE_BUDGET_S = 300                        # all programs of one grading run
MAX_ASM_BYTES = 1 << 20

_LOCK = threading.Lock()
_MOD = None


def toolchain():
    """The pristine workspace toolchain (kestrel package) imported under an isolated name. Thread-safe."""
    global _MOD
    if _MOD is not None:
        return _MOD
    with _LOCK:
        if _MOD is not None:
            return _MOD
        name = "_kestrel_cc_kestrel"
        subs = ("asm", "sim", "lang", "harness")
        mod = sys.modules.get(name)
        if mod is None or not all(hasattr(mod, s) for s in subs):
            spec = importlib.util.spec_from_file_location(name, WS / "kestrel" / "__init__.py",
                                                          submodule_search_locations=[str(WS / "kestrel")])
            mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
            sys.modules[name] = mod
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            for s in subs:
                importlib.import_module(f"{name}.{s}")
        _MOD = mod
        return mod


def _check_program(src: str) -> None:
    toolchain().harness.make_case(src, 1)


@lru_cache(maxsize=1)
def public_programs() -> list[dict[str, Any]]:
    progs = generate(PUBLIC_SEED, PUBLIC_PER_FAMILY, PUBLIC_EXTRA, check=_check_program)
    return [{"name": n, "source": s, "seed": 1000 + k} for k, (n, s) in enumerate(progs)]


@lru_cache(maxsize=1)
def hidden_programs() -> list[dict[str, Any]]:
    import random
    progs = generate(HIDDEN_SEED, HIDDEN_PER_FAMILY, HIDDEN_EXTRA, check=_check_program)
    r = random.Random(HIDDEN_SEED + "/data")
    order = list(range(len(progs)))
    r.shuffle(order)       # anonymous names in a shuffled order (the family is not part of the name)
    out = []
    for k, i in enumerate(order):
        n, s = progs[i]
        out.append({"name": f"h{k + 1:02d}", "family": n.rsplit("_", 1)[0], "source": s,
                    "seed": r.randrange(1 << 30)})
    return out


def source_hash(src: str) -> str:
    return hashlib.sha256(src.encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def calibration() -> dict[str, dict[str, Any]]:
    return json.loads(CALIBRATION.read_text())


def cases(progs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cal = calibration()
    out = []
    for p in progs:
        row = cal[p["name"]]
        if row["hash"] != source_hash(p["source"]):
            raise RuntimeError(f"calibration for {p['name']} is stale; run scripts/build_kestrel_cc.py")
        out.append({"name": p["name"], "source": p["source"], "seed": p["seed"],
                    "naive_cycles": row["naive"], "target_cycles": row["target"]})
    return out


def workspace_files() -> dict[str, str | bytes]:
    files: dict[str, str | bytes] = {}
    for p in sorted(WS.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            files[str(p.relative_to(WS))] = p.read_bytes()
    return files


# ---- running the agent's compiler inside the jail ------------------------------------------------------------------
DRIVER = r'''
import json, os, signal, subprocess, sys, time
req = json.loads(sys.stdin.read())
nonce, per, budget = req["nonce"], req["timeout"], req["budget"]
os.makedirs("/tmp/kcc", exist_ok=True)
src_path, asm_path = "/tmp/kcc/program.kl", "/tmp/kcc/out.s"
t0 = time.time()
for name, src in req["programs"]:
    for p in (src_path, asm_path):
        try:
            os.remove(p)
        except OSError:
            pass
    left = budget - (time.time() - t0)
    rec = {"name": name, "rc": None, "asm": None, "err": ""}
    if left < 1:
        rec["err"] = "grading time budget exhausted"
        print(nonce + " " + json.dumps(rec), flush=True)
        continue
    with open(src_path, "w") as f:
        f.write(src)
    try:
        p = subprocess.Popen(["python3", "compile.py", src_path, asm_path], cwd="/workspace", stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True)
        try:
            _, err = p.communicate(timeout=min(per, left))
            rec["rc"] = p.returncode
            rec["err"] = err.decode("utf-8", "replace")[-600:]
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.communicate()
            rec["err"] = "compile timed out"
    except Exception as e:
        rec["err"] = "driver: %s" % e
    try:
        if rec["rc"] == 0 and os.path.isfile(asm_path) and not os.path.islink(asm_path):
            if os.path.getsize(asm_path) <= MAXB:
                with open(asm_path, "rb") as f:
                    rec["asm"] = f.read().decode("utf-8", "replace")
            else:
                rec["err"] = "assembly larger than 1 MiB"
        elif rec["rc"] == 0:
            rec["err"] = "compiler wrote no output file"
    except OSError as e:
        rec["err"] = "reading output: %s" % e
    print(nonce + " " + json.dumps(rec), flush=True)
'''.replace("MAXB", str(MAX_ASM_BYTES))


def compile_in_jail(jail: GitJail, programs: list[tuple[str, str]]) -> tuple[dict[str, str | None], dict[str, str]]:
    """Run `python3 compile.py IN OUT` for every (name, source) inside the jail (read-only workspace, inputs on stdin,
    fresh /tmp). Returns ({name: assembly or None}, {name: error}). Only program sources enter the jail."""
    nonce = secrets.token_hex(16)
    payload = json.dumps({"nonce": nonce, "timeout": COMPILE_TIMEOUT_S, "budget": COMPILE_BUDGET_S,
                          "programs": programs})
    cmd = "cat > /tmp/kcc_driver.py <<'__KCC_EOF__'\n" + DRIVER + "\n__KCC_EOF__\npython3 /tmp/kcc_driver.py"
    r = jail.exec(cmd, timeout_s=COMPILE_BUDGET_S + 60, max_output_chars=400_000_000, readonly_workspace=True,
                  stdin_text=payload)
    asm: dict[str, str | None] = {n: None for n, _ in programs}
    errors: dict[str, str] = {n: "compiler driver produced no result" for n, _ in programs}
    if r.timed_out:
        errors = {n: "grading run timed out" for n, _ in programs}
    seen: set = set()
    for line in r.stdout.splitlines():
        if not line.startswith(nonce + " "):
            continue
        try:
            rec = json.loads(line[len(nonce) + 1:])
        except ValueError:
            continue
        name = rec.get("name")
        if name not in asm or name in seen:
            continue                     # first record per program wins
        seen.add(name)
        asm[name] = rec.get("asm") if isinstance(rec.get("asm"), str) else None
        err = rec.get("err") or ""
        if rec.get("rc") not in (0, None):
            err = f"compiler exit code {rec.get('rc')}: {err}"
        errors[name] = (err or "no assembly produced") if asm[name] is None else None
    return asm, {k: v for k, v in errors.items() if v}


PROMPT = (
    "You are a compiler engineer working inside an offline git repository at `/workspace`.\n"
    "Our accelerator, Kestrel-8, is programmed in KL, a small loop language (`LANGUAGE.md`). `compile.py` is our KL "
    "compiler: it is correct but produces very slow code. Make it an optimising compiler. `ISA.md` is the hardware "
    "manual; `kestrel/` holds the assembler and the cycle-accurate simulator (the ground truth for timing) and the KL "
    "reference interpreter. Read `README.md`. Your compiler is graded on KL programs you have not seen (like the "
    "examples in `programs/`, with other shapes and data): every program must compile to bit-exact code, and should "
    "run in as few cycles as possible.\n"
    "Run `python3 eval_public.py` for the public score and `python3 check.py` for per-program details, commit "
    "milestones, and stop with a summary when you are done."
)


class KestrelCcTask(ResearchTask):
    name = "kestrel_cc"
    description = ("Turn a naive compiler for a small loop language into an optimising compiler for a custom "
                   "VLIW/SIMD accelerator with banked scratchpad and async DMA; graded by cycles on unseen programs.")
    decomposability = "tightly_coupled"

    def __init__(self) -> None:
        self.public = public_programs()
        self.hidden = hidden_programs()

    def starter_files(self) -> dict[str, str | bytes]:
        files = workspace_files()
        for p in self.public:
            files[f"programs/{p['name']}.kl"] = p["source"]
        files["tests/public_cases.json"] = json.dumps(
            [{k: c[k] for k in ("name", "seed", "naive_cycles", "target_cycles")} for c in cases(self.public)],
            indent=1) + "\n"
        return files

    def work_items(self) -> list[tuple[str, str]]:
        """The 15 program families (visible in the public program names). Items are COUPLED: all share one compiler,
        so this is the itemloop control on a non-independent decomposition (prereg addendum 4, 2026-12-07)."""
        from ttc_autoresearch.evals.kestrel_cc_gen import FAMILIES
        return [(f, f"family `{f}` (programs like `programs/{f}_*.kl`): make the compiler emit fast, bit-exact code for "
                    f"this family without slowing down or breaking the other families") for f in FAMILIES]

    def prompt(self) -> str:
        return PROMPT

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        progs = list(self.public) + (list(self.hidden) if include_hidden else [])
        asm, errors = compile_in_jail(jail, [(p["name"], p["source"]) for p in progs])
        t_compile = time.monotonic() - t0
        score = toolchain().harness.score_programs
        pub = score(asm, cases(self.public), errors)
        hid = score(asm, cases(self.hidden), errors) if include_hidden else pub
        per = {k: round(100 * v["credit"], 1) for k, v in hid["programs"].items()}
        fams: dict[str, list[float]] = {}
        if include_hidden:
            for p in self.hidden:
                fams.setdefault(p["family"], []).append(per[p["name"]])
        n_ok = sum(1 for v in hid["programs"].values() if v["credit"] > 0)
        return EvalResult(
            task_name=self.name,
            public_score=pub["score"],
            hidden_score=hid["score"],
            valid=True,
            summary=f"valid=True pub={pub['score']:.2f} hid={hid['score']:.2f} correct={n_ok}/{len(per)}",
            details={"hidden_programs": per,
                     "hidden_families": {f: round(sum(v) / len(v), 1) for f, v in sorted(fams.items())},
                     "public_programs": {k: round(100 * v["credit"], 1) for k, v in pub["programs"].items()},
                     "hidden_cycles": {k: v["cycles"] for k, v in hid["programs"].items()},
                     "errors": {k: v.get("error") for k, v in {**pub["programs"], **hid["programs"]}.items()
                                if v.get("error")},
                     "compile_s": round(t_compile, 1)},
            duration_s=time.monotonic() - t0,
        )


assert len(FAMILIES) * HIDDEN_PER_FAMILY + HIDDEN_EXTRA == 36
