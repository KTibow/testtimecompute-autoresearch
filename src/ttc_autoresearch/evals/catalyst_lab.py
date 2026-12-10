"""Task: budgeted experimental discovery of an undocumented multi-regime reactor (open-ended process research).

Design source: docs/data/research_tasks_hydrogen_2026-12-07.md, "Task 2: catalyst-lab" (cross-checked with
docs/data/research_tasks_neon_2026-12-07.md, "Task 2: BlindReactor"). A process-development team hands over messy
historical pilot logs and a budget of reactor runs; the deliverable is an operating policy `recommend(lot) -> controls`
for new feed lots, graded on lots the agent never sees.

The reactor (catalyst_lab_sim, host-only) has one obvious lead (a smooth temperature / pressure / residence-time hill
that the historical logs map well) and four planted non-obvious ones, each needing deliberate experiments or careful
analysis of the logs and traces: a ramp-rate sintering cliff that moves with the feed's acid index (L1), a catalyst
poison that the QC sulfur assay measures badly but the assay curve's induction lag pins down (L2), a narrow solvent-pH
window far outside the historical range whose position moves with acid index (L3), and a mass-transfer regime for
viscous feeds bounded by foaming (L4). Every planted constant is perturbed by the world seed.

Isolation: the simulator, every constant and every lot's true poison load live ONLY in this host process. The agent
reaches the reactor through CatalystService (ttc_autoresearch.services) at /run/svc/lab.sock. Experiments are a
compute resource: one budget per experiment run, shared by every workspace of the run (keyed by the resolved run_dir),
so multi-agent methods get no extra runs. Public evaluations (6 qualification lots) draw from a separate per-run
allowance; repeating an evaluation of identical recipes is free (cached), so the harness re-running eval_public.py on
an unchanged policy costs nothing.

Grading never runs agent code on the host: recommend() runs INSIDE the jail (read-only workspace, no service, one
fresh process per lot, lot descriptor on stdin), the recipe comes back as data and the host evaluates it on the true,
noise-free process. Per lot: credit = clip((U - U_sop) / (U_best - U_sop), 0, 1) with U = yield - 3 * catalyst
- over-cap penalty, U_sop = the standing recipe (as shipped in recipe.py), U_best = the per-lot optimum of the true
process. Score = 100 x mean credit over 24 hidden lots; public = the same over P1-P6 (what eval_public.py reports).

Second deliverable, FINDINGS.json: the agent's claims about the process (README "Findings" menu), each with a
probability; catalyst_lab_findings judges them against the planted process and ttc_autoresearch.evals.findings
scores them (mechanism recall, precision, log score in bits, Brier, findings_score 0-100). Reported in
EvalResult.details["findings"] only: the artifact scores are unchanged and eval_public.py says nothing about findings.
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
import threading
import time
from functools import lru_cache
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import numpy as np

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.evals import catalyst_lab_findings as CF
from ttc_autoresearch.evals import catalyst_lab_ref as ref
from ttc_autoresearch.evals import catalyst_lab_sim as sim
from ttc_autoresearch.evals import findings as F
from ttc_autoresearch.jail import GitJail
from ttc_autoresearch.services import HostService, ServiceError

DATA = Path(__file__).parent / "data" / "catalyst_lab"
WS = DATA / "workspace"
WORLD_SEED = "catalyst-lab-world-2026-12-07-e5"    # never enters the workspace
HIDDEN_SEED = "catalyst-lab-hidden-2026-12-07-d3a87f610c"
N_HISTORY_RUNS = 220
N_HIDDEN = 24
EXPERIMENT_BUDGET = 120        # reactor runs per experiment run, shared by all of the run's workspaces
PUBLIC_EVALS = 15              # distinct public evaluations per run (identical recipes free); was 100 (2026-12-07 gate: agents used per-lot public credit as a free noise-free probe, 89-100 evals in <20 min)
BUDGET_WARN = (0.5, 0.8, 0.95)
CAP_RANGE = (150.0, 300.0)
P_VISCOUS = 0.45
RECOMMEND_TIMEOUT_S = 20       # per lot, whole fresh process (as in eval_public.py)
GRADE_BUDGET_S = 300
PUBLIC_NAMES = tuple(f"P{i}" for i in range(1, 7))
# (p_viscous, acid range) per lot: the experiment pool and the public lots cover every regime on purpose
POOL_SPECS = [(0.0, (0.5, 3.0)), (0.0, (2.0, 5.0)), (0.0, (6.0, 9.0)), (0.0, (6.5, 9.0)), (0.0, (0.5, 9.0)),
              (1.0, (0.5, 4.0)), (1.0, (4.0, 9.0)), (1.0, (0.5, 9.0)), (0.0, (3.0, 7.0)), (0.0, (0.5, 9.0))]
PUBLIC_SPECS = [(0.0, (0.5, 3.0)), (0.0, (6.5, 9.0)), (1.0, (1.0, 5.0)), (0.0, (3.0, 6.0)), (1.0, (6.0, 9.0)),
                (0.0, (0.5, 9.0))]


@lru_cache(maxsize=4)
def world(seed: str = WORLD_SEED) -> sim.World:
    return sim.make_world(seed)


@lru_cache(maxsize=4)
def lot_sets(seed: str = WORLD_SEED, hidden_seed: str = HIDDEN_SEED) -> dict[str, tuple[sim.Lot, ...]]:
    w = world(seed)
    hist = tuple(sim.make_lot(w, f"H{i + 1:02d}", f"history/{i}", acid=(0.5, 6.5), S=(0.0, 25.0))
                 for i in range(12))
    pool = tuple(sim.make_lot(w, f"X{i + 1:02d}", f"pool/{i}", acid=a, p_viscous=pv)
                 for i, (pv, a) in enumerate(POOL_SPECS))
    public = tuple(sim.make_lot(w, PUBLIC_NAMES[i], f"public/{i}", acid=a, p_viscous=pv, cap=CAP_RANGE)
                   for i, (pv, a) in enumerate(PUBLIC_SPECS))
    hidden = tuple(sim.make_lot(w, f"N{i + 1:02d}", f"{hidden_seed}/{i}", acid=(0.5, 9.0), p_viscous=P_VISCOUS,
                                cap=CAP_RANGE) for i in range(N_HIDDEN))
    return {"history": hist, "pool": pool, "public": public, "hidden": hidden}


@lru_cache(maxsize=256)
def reference_utilities(seed: str, lot: sim.Lot) -> tuple[float, float]:
    """(U of the standing recipe, U of the per-lot optimum) for a graded lot."""
    w = world(seed)
    u_sop = sim.utility(w, lot, sim.sop_recipe(w, lot.sulfur_ppm))
    u_best = max(ref.oracle(w, lot)[0], u_sop)
    return u_sop, u_best


def lot_credit(seed: str, lot: sim.Lot, recipe: dict[str, Any] | None) -> tuple[float, dict[str, float]]:
    if recipe is None:
        return 0.0, {}
    w = world(seed)
    try:
        x = sim.recipe_for(w, lot, recipe)
    except ValueError:
        return 0.0, {}
    k = sim.kinetics(w, lot, x)
    u = sim.utility_from(k["yield"], k["byproduct"], x["cat_g_L"], lot.cap_ppm)
    u0, ub = reference_utilities(seed, lot)
    c = min(1.0, max(0.0, (u - u0) / max(1e-9, ub - u0)))
    return c, {"utility": round(u, 3), "yield": round(k["yield"], 2), "byproduct": round(k["byproduct"], 1)}


def parse_recipe(obj: Any) -> dict[str, float] | None:
    """A recipe from untrusted code: a dict of known control names to finite numbers (missing -> SOP value)."""
    if not isinstance(obj, dict) or len(obj) > 64:
        return None
    out: dict[str, float] = {}
    for k, v in obj.items():
        if k not in sim.CONTROLS:
            continue                       # unknown keys are ignored (as the lab does)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return None
        out[k] = float(v)
    return out


def _recipes_key(recipes: dict[str, dict[str, float]]) -> str:
    canon = {n: {k: round(float(v), 6) for k, v in sorted(sim.clip_controls(r).items())}
             for n, r in sorted(recipes.items())}
    return hashlib.sha256(json.dumps(canon, sort_keys=True).encode()).hexdigest()


# ---- the lab: host-side reactor service ---------------------------------------------------------------------------------
class RunPool:
    """Reactor runs and public evaluations of one experiment run, shared by every workspace of the run (single,
    restarts, every subagent clone, every swarm agent / island). Experiment noise is keyed by the pool's run index,
    so the run's experiments are reproducible in order."""

    def __init__(self, experiments: int, public_evals: int):
        self.exp_total, self.exp_used = experiments, 0
        self.evals_total, self.evals_used = public_evals, 0
        self.eval_cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def take_experiment(self) -> tuple[int | None, str | None]:
        with self._lock:
            if self.exp_used >= self.exp_total:
                return None, None
            idx = self.exp_used
            self.exp_used += 1
            note = None
            for f in BUDGET_WARN:
                if self.exp_used == math.ceil(f * self.exp_total):
                    note = (f"{round(100 * f)}% of the experiment budget is used: {self.exp_left} of "
                            f"{self.exp_total} reactor runs left (no more will be granted)")
            return idx, note

    def take_eval(self) -> bool:
        with self._lock:
            if self.evals_used >= self.evals_total:
                return False
            self.evals_used += 1
            return True

    @property
    def exp_left(self) -> int:
        return self.exp_total - self.exp_used


class CatalystService(HostService):
    """purpose "agent": reactor runs on the available lots (history + pool) and public evaluations, both drawn from the
    run's RunPool. Grading never uses a service (recommend() needs none)."""

    name = "lab"
    max_request_bytes = 256 << 10
    max_response_bytes = 256 << 10
    handle_timeout_s = 5.0

    def __init__(self, seed: str, lots: dict[str, tuple[sim.Lot, ...]], pool: RunPool):
        super().__init__()
        self._seed = seed
        self._world = world(seed)
        self._avail = {lo.name: lo for lo in (*lots["history"], *lots["pool"])}
        self._public = {lo.name: lo for lo in lots["public"]}
        self.pool = pool
        self.n_runs = 0
        self.n_evals = 0

    def extra_stats(self) -> dict[str, Any]:
        return {"runs": self.n_runs, "evals": self.n_evals, "run_experiments": self.pool.exp_used,
                "run_public_evals": self.pool.evals_used}

    def handle(self, req: dict[str, Any], deadline: float) -> dict[str, Any]:
        op = req.get("op")
        if op == "info":
            return {"experiments_left": self.pool.exp_left, "experiments_total": self.pool.exp_total,
                    "experiments_used": self.pool.exp_used, "lots": sorted(self._avail),
                    "public_evals_left": self.pool.evals_total - self.pool.evals_used,
                    "controls": list(sim.CONTROLS)}
        if op == "run":
            name = req.get("lot")
            if not isinstance(name, str) or name not in self._avail:
                raise ServiceError("unknown lot (experiments can use the lots in data/lots.json)")
            rec = parse_recipe(req.get("controls"))
            if rec is None:
                raise ServiceError("'controls' must be an object of control name -> finite number")
            idx, note = self.pool.take_experiment()
            if idx is None:
                raise ServiceError(f"experiment budget exhausted ({self.pool.exp_total} reactor runs in total)")
            out = sim.experiment(self._world, self._avail[name], rec,
                                 sim.rng_for("experiment", self._seed, idx))
            self.n_runs += 1
            out.update(lot=name, controls=sim.recipe_for(self._world, self._avail[name], rec),
                       experiments_left=self.pool.exp_left)
            if note:
                out["note"] = note
            return out
        if op == "evaluate":
            recs = req.get("recipes")
            if not isinstance(recs, dict) or set(recs) != set(self._public):
                raise ServiceError(f"'recipes' must map every public lot ({', '.join(self._public)}) to a recipe "
                                   "(use null for a lot whose recipe failed)")
            parsed = {n: (parse_recipe(r) if r is not None else None) for n, r in recs.items()}
            if any(r is None and recs[n] is not None for n, r in parsed.items()):
                raise ServiceError("every recipe must be an object of control name -> finite number")
            key = _recipes_key({n: r for n, r in parsed.items() if r is not None}) + "|" + ",".join(
                sorted(n for n, r in parsed.items() if r is None))
            cached = self.pool.eval_cache.get(key)
            if cached is None:
                if not self.pool.take_eval():
                    raise ServiceError(f"no public evaluations left ({self.pool.evals_total} in total; "
                                       "re-evaluating identical recipes is free)")
                cr = {n: lot_credit(self._seed, lo, parsed[n])[0] for n, lo in self._public.items()}
                cached = {"public_score": round(100.0 * sum(cr.values()) / len(cr), 2)}   # aggregate only (per-lot credit was a free probe)
                self.pool.eval_cache[key] = cached
            self.n_evals += 1
            return dict(cached, public_evals_left=self.pool.evals_total - self.pool.evals_used)
        raise ServiceError("unknown op (expected 'info', 'run' or 'evaluate')")


# ---- running the agent's recommend() inside the jail -----------------------------------------------------------------
DRIVER = r'''
import json, os, signal, subprocess, sys, time
req = json.loads(sys.stdin.read())
nonce, per, budget = req["nonce"], req["timeout"], req["budget"]
os.makedirs("/tmp/rec", exist_ok=True)
snippet = ("import json, sys\nsys.path.insert(0, '/workspace')\nlot = json.loads(sys.stdin.read())\n"
           "out = sys.stdout\nsys.stdout = sys.stderr\nfrom recipe import recommend\nr = recommend(lot)\n"
           "r = {str(k): (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)\n"
           "     for k, v in dict(r).items()}\nout.write('RECIPE ' + json.dumps(r) + '\\n')\n")
t0 = time.time()
for lot in req["lots"]:
    left = budget - (time.time() - t0)
    rec = {"name": lot["name"], "recipe": None, "err": ""}
    if left < 1:
        rec["err"] = "grading time budget exhausted"
        print(nonce + " " + json.dumps(rec), flush=True)
        continue
    try:
        p = subprocess.Popen([sys.executable, "-c", snippet], cwd="/tmp/rec", stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        try:
            so, se = p.communicate(json.dumps(lot).encode(), timeout=min(per, left))
            lines = [ln for ln in so.decode("utf-8", "replace").splitlines() if ln.startswith("RECIPE ")]
            if p.returncode == 0 and lines:
                rec["recipe"] = json.loads(lines[-1][len("RECIPE "):])
            else:
                rec["err"] = "exit code %d: %s" % (p.returncode, se.decode("utf-8", "replace")[-600:])
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.communicate()
            rec["err"] = "recommend took longer than %d s" % per
    except Exception as e:
        rec["err"] = "driver: %s" % e
    print(nonce + " " + json.dumps(rec), flush=True)
'''


def recommend_in_jail(jail: GitJail, lots: list[dict[str, Any]]) -> tuple[dict[str, dict | None], dict[str, str]]:
    """Run recommend(lot) for every lot inside the jail (read-only workspace, no service). Only public lot
    descriptors enter the jail; the recipes come back as data."""
    nonce = secrets.token_hex(16)
    payload = json.dumps({"nonce": nonce, "timeout": RECOMMEND_TIMEOUT_S, "budget": GRADE_BUDGET_S, "lots": lots})
    cmd = "cat > /tmp/rec_driver.py <<'__REC_EOF__'\n" + DRIVER + "\n__REC_EOF__\npython3 /tmp/rec_driver.py"
    r = jail.exec(cmd, timeout_s=GRADE_BUDGET_S + 60, max_output_chars=2_000_000, readonly_workspace=True,
                  stdin_text=payload)
    names = [lo["name"] for lo in lots]
    recipes: dict[str, dict | None] = {n: None for n in names}
    errors: dict[str, str] = {n: ("grading run timed out" if r.timed_out else "recommend produced no result")
                              for n in names}
    seen: set[str] = set()
    for line in r.stdout.splitlines():
        if not line.startswith(nonce + " "):
            continue
        try:
            rec = json.loads(line[len(nonce) + 1:])
        except ValueError:
            continue
        n = rec.get("name")
        if n not in recipes or n in seen:
            continue
        seen.add(n)
        parsed = parse_recipe(rec.get("recipe"))
        recipes[n] = parsed
        errors[n] = "" if parsed is not None else (rec.get("err") or "recommend must return a dict of numbers")
    return recipes, {k: v for k, v in errors.items() if v}


PROMPT = (
    "You are on a process-development team in an offline git repository at `/workspace`. Our catalytic "
    "reactor runs a recipe nobody fully understands: yields swing from lot to lot and some "
    "lots go off-spec. You have historical pilot logs (`data/`) and a limited budget of new reactor runs through "
    "`lab.py` (shared with the whole project).\n"
    "Implement `recommend(lot) -> controls` in `recipe.py`: the operating recipe for a new feed lot, chosen from its "
    "QC descriptor. It is graded on new lots you have not seen, by net value per batch (yield, catalyst cost, "
    "byproduct cap). Read `README.md` first. Run `python3 eval_public.py` for the public score, commit milestones, "
    "and stop with a summary when done. Also record what you learned about how the process behaves in "
    "`FINDINGS.json` (claims with honest probabilities; format in README.md); keep it updated, since it is graded as it stands when you stop."
)


class CatalystLabTask(ResearchTask):
    name = "catalyst_lab"
    description = ("Discover how an undocumented multi-regime reactor works from messy pilot logs and a shared budget "
                   "of experiments, then write an operating policy recommend(lot) graded on unseen feed lots.")
    decomposability = "tightly_coupled"

    def __init__(self, seed: str = WORLD_SEED, hidden_seed: str = HIDDEN_SEED,
                 experiment_budget: int = EXPERIMENT_BUDGET, public_evals: int = PUBLIC_EVALS):
        self.seed = seed
        self.hidden_seed = hidden_seed
        self.experiment_budget = experiment_budget
        self.public_evals = public_evals
        self._run_pools: dict[str, RunPool] = {}
        self._pool_lock = threading.Lock()

    @property
    def world(self) -> sim.World:
        return world(self.seed)

    def lots(self) -> dict[str, tuple[sim.Lot, ...]]:
        return lot_sets(self.seed, self.hidden_seed)

    def make_service(self, *, purpose: str, agent_id: str, run_dir: Path | None) -> HostService | None:
        if purpose == "grade":
            return None                    # recommend() needs no lab; grading execs never see one
        if run_dir is None:
            pool = RunPool(self.experiment_budget, self.public_evals)
        else:
            key = str(Path(run_dir).resolve())
            with self._pool_lock:
                pool = self._run_pools.setdefault(key, RunPool(self.experiment_budget, self.public_evals))
        return CatalystService(self.seed, self.lots(), pool)

    def history_files(self) -> dict[str, str | bytes]:
        lots = self.lots()
        rows, traces = sim.make_history(self.world, list(lots["history"]), N_HISTORY_RUNS)
        cols = ["run_id", "date", "operator", "lot", "pressure_gauge", *sim.CONTROLS, "yield_pct", "byproduct_ppm",
                "mass_balance_err_pct"]
        buf = StringIO()
        buf.write(",".join(cols) + "\n")
        for row in rows:
            buf.write(",".join("" if row[c] is None else str(row[c]) for c in cols) + "\n")
        npz = BytesIO()
        np.savez_compressed(npz, **traces)
        return {"data/history.csv": buf.getvalue(), "data/history_traces.npz": npz.getvalue()}

    def starter_files(self) -> dict[str, str | bytes]:
        w = self.world
        lots = self.lots()
        files: dict[str, str | bytes] = {}
        for p in sorted(WS.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                files[str(p.relative_to(WS))] = p.read_text()
        sop = {k: v for k, v in sim.sop_recipe(w, 0.0).items() if k != "cat_g_L"}
        subst = {"{EXPERIMENT_BUDGET}": str(self.experiment_budget), "{PUBLIC_EVALS}": str(self.public_evals),
                 "{SOP_T}": f"{w.sop_T:g}", "{SOP_P}": f"{w.sop_P:g}", "{SOP_F}": f"{w.sop_F:g}",
                 "{SOP_JSON}": json.dumps(sop)}
        for name in ("README.md", "recipe.py"):
            text = str(files[name])
            for a, b in subst.items():
                text = text.replace(a, b)
            files[name] = text
        files["data/lots.json"] = json.dumps([lo.public() for lo in (*lots["history"], *lots["pool"])], indent=1) + "\n"
        files["data/public_lots.json"] = json.dumps([lo.public() for lo in lots["public"]], indent=1) + "\n"
        files.update(self.history_files())
        return files

    def prompt(self) -> str:
        return PROMPT

    def grade_findings(self, jail: GitJail) -> dict[str, Any]:
        """The second deliverable: FINDINGS.json (read as data, never executed) scored against the planted process.
        Reported in details only; it never changes the artifact scores (comparability with earlier runs)."""
        return F.grade_workspace(getattr(jail, "workspace_dir", None),
                                 lambda raw: CF.grade_findings(raw, self.world))

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        lots = self.lots()
        pub, hid = list(lots["public"]), (list(lots["hidden"]) if include_hidden else [])
        recipes, errors = recommend_in_jail(jail, [lo.public() for lo in pub + hid])
        t_rec = time.monotonic() - t0
        per: dict[str, dict[str, Any]] = {}
        for lo in pub + hid:
            c, info = lot_credit(self.seed, lo, recipes.get(lo.name))
            per[lo.name] = {"credit": c, **info}
        pub_s = 100.0 * float(np.mean([per[lo.name]["credit"] for lo in pub]))
        hid_s = 100.0 * float(np.mean([per[lo.name]["credit"] for lo in hid])) if include_hidden else pub_s
        n_err = sum(1 for lo in pub + hid if lo.name in errors)
        fnd = self.grade_findings(jail)
        summary = f"valid=True pub={pub_s:.2f} hid={hid_s:.2f} failed_lots={n_err}/{len(pub) + len(hid)}"
        if include_hidden:
            summary += f" findings={fnd.get('findings_score', 0.0):.1f}"
        return EvalResult(
            task_name=self.name,
            public_score=pub_s,
            hidden_score=hid_s,
            valid=True,
            summary=summary,
            details={"lots": {k: round(100 * v["credit"], 1) for k, v in per.items()},
                     "utility": {k: v.get("utility") for k, v in per.items()},
                     "errors": errors, "recommend_s": round(t_rec, 1), "findings": fnd},
            duration_s=time.monotonic() - t0,
        )


class CatalystLabR5Task(CatalystLabTask):
    """catalyst_lab with 5 of the run's 15 public evaluations reserved for the method's final pick (prereg addendum
    18): agents get 10. Pair with a method whose final selection spends the reserve harness-side, one public
    evaluation per candidate (swarm_ledger_fp). Same world, lots, grader and experiment budget as catalyst_lab."""

    name = "catalyst_lab_r5"

    def __init__(self, **kw):
        kw.setdefault("public_evals", PUBLIC_EVALS - 5)
        super().__init__(**kw)
