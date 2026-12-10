"""Task: calib_shift -- Bayesian calibration of a fraud/abuse detector under compound deployment shift.

Open-ended research task (design: docs/data/research_tasks_hydrogen_2026-12-07.md "Task 1: calib-shift", cross-checked
with docs/data/research_tasks_neon_2026-12-07.md "CalibShift"). A detector emits three sub-scores per event plus 14
telemetry columns; the team needs P(malicious) that stays honest in bits on new deployment batches. The seeded world
(calib_shift_world, HOST-ONLY) plants one obvious lead and four rare non-obvious ones among realistic dead ends:
  L0 obvious: logistic / Platt calibration of all three sub-scores (logit of the probability-like s1).
  L1 prior shift: per-batch prevalence varies widely; EM / BBSE on each unlabeled batch at predict time.
  L2 client version + queue depth: one client version compresses s0/s1; high queue depth shifts negative s0 up and
     compresses positive s0.
  L3 retry storms: retry_count >= k AND |clock_skew_ms| > tau -> negatives get extreme s0 (tail false positives).
  L4 echo: on one device tier with small payloads, s2 silently echoes s0 (through the wrong normalisation).
  Dead ends: campaign-driven asn/ua/session_entropy association (holds on some labeled days, gone in new batches),
  hour_utc periodicity confounded by queue depth, fine isotonic bins, all-feature black-box models, unweighted sums.
Each planted constant is perturbed by the world seed. Ladder, detectability and dead ends: calib_shift_analysis.py
(CLI: scripts/calib_shift_ladder.py).

Workspace: README.md, data/{train,val_local,deploy_unlabeled}.npz, calibrate.py (starter = baseline),
baseline_calibrate.py, eval_public.py (val_local log-loss bits + ECE + public_score only; no slices).

Grading never runs agent code on the host and labels never enter the jail: the agent's Calibrator runs INSIDE the jail
(read-only workspace, fresh tmpfs /tmp, no network, time limits) and is fit once on {train, deploy_unlabeled}; then
each batch (val_local + 12 hidden deployment batches in 5 splits, shuffled, opaque ids) is passed whole to
predict_batch as FEATURES only (stdin). Probabilities come back as data. On the host, per hidden split k:
L_k = mean over rows of E_{y ~ p*}[-log2 p_hat(y)] (cross-entropy against the exact Bayes posterior p*: log-loss in
bits without label-sampling noise), p_hat clipped to [1e-6, 1 - 1e-6]; a non-finite / missing probability costs
log2(1e6) bits. L = sum_k w_k L_k; Score = 100 x clip((L_base - L) / (L_base - L_oracle), 0, 1), L_base = the shipped
baseline (Platt on s0), L_oracle = sum_k w_k H(p*). Public = the same normalisation with REALISED val_local labels
(what eval_public.py prints).

Second deliverable, FINDINGS.json: the agent's claims about the system (README "Findings" menu), each with a
probability; calib_shift_findings judges them against the planted world and ttc_autoresearch.evals.findings scores
them (mechanism recall, precision, log score in bits, Brier, findings_score 0-100). Reported in
EvalResult.details["findings"] only: the artifact scores are unchanged and eval_public.py says nothing about findings.
"""

from __future__ import annotations

import base64
import json
import secrets
import time
import types
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.evals import calib_shift_findings as CF
from ttc_autoresearch.evals import calib_shift_world as W
from ttc_autoresearch.evals import findings as F
from ttc_autoresearch.jail import GitJail

DATA = Path(__file__).parent / "data" / "calib_shift"
WS = DATA / "workspace"
WORLD_SEED = 731_904_226_517   # never enters the workspace
EPS = 1e-6
FIT_LIMIT_S = 20
PREDICT_LIMIT_S = 20            # all predict_batch calls together
JAIL_TIMEOUT_S = 120

# Shared by the in-jail grading driver and the workspace's eval_public.py (identical behaviour).
RUN_CODE = r'''
import shutil as _sh
import subprocess as _sp
import tempfile as _tf
import threading as _th
import queue as _qu
import signal as _sig
import time as _time

RUNNER = """
import base64, json, sys
import numpy as np
ws = sys.argv[1]
sys.path.insert(0, ws)
req = json.loads(sys.stdin.read())
out = sys.stdout
sys.stdout = sys.stderr
def emit(rec):
    out.write("RESULT " + json.dumps(rec) + "\\n")
    out.flush()
def load(name):
    with np.load(ws + "/data/" + name + ".npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
try:
    data = {"train": load("train"), "deploy_unlabeled": load("deploy_unlabeled")}
    from calibrate import Calibrator
    cal = Calibrator()
    cal.fit(data)
except BaseException as e:
    emit({"fatal": "fit failed: %r" % (e,)})
    raise SystemExit(0)
emit({"fitted": True})
for b in req["batches"]:
    n = b["n"]
    scores = np.frombuffer(base64.b64decode(b["scores"]), dtype=np.float64).reshape(n, 3).copy()
    meta = np.frombuffer(base64.b64decode(b["meta"]), dtype=np.float64).reshape(n, -1).copy()
    try:
        p = np.asarray(cal.predict_batch(scores, meta, int(b["batch_id"])), dtype=np.float64).reshape(-1)
        if p.shape[0] != n:
            raise ValueError("predict_batch returned %d values for %d rows" % (p.shape[0], n))
        emit({"key": b["key"], "p": base64.b64encode(p.tobytes()).decode()})
    except BaseException as e:
        emit({"key": b["key"], "err": "predict_batch failed: %r" % (e,)})
"""


def run_calibrator(workspace, batches, fit_limit, predict_limit):
    """Fit calibrate.Calibrator in a fresh process (cwd: an empty temp dir) and predict every batch.
    Returns {"results": {key: {"p": b64} | {"err": str}}, "error": str, "fit_seconds", "predict_seconds"}."""
    payload = json.dumps({"batches": batches}).encode()
    work = _tf.mkdtemp(prefix="calib_")
    proc = _sp.Popen([sys.executable, "-c", RUNNER, workspace], cwd=work, stdin=_sp.PIPE, stdout=_sp.PIPE,
                     stderr=_sp.PIPE, start_new_session=True)
    lines, err_tail = _qu.Queue(), []

    def _feed():
        try:
            proc.stdin.write(payload)
            proc.stdin.close()
        except OSError:
            pass

    def _read():
        for ln in proc.stdout:
            lines.put(ln.decode("utf-8", "replace"))
        lines.put(None)

    def _drain():
        for ln in proc.stderr:
            err_tail.append(ln.decode("utf-8", "replace"))
            del err_tail[:-30]

    for f in (_feed, _read, _drain):
        _th.Thread(target=f, daemon=True).start()
    t0 = _time.monotonic()
    deadline, t_fit = t0 + fit_limit, None
    out = {"results": {}, "error": "", "fit_seconds": None, "predict_seconds": None}
    keys = {b["key"] for b in batches}
    while True:
        try:
            ln = lines.get(timeout=max(0.0, deadline - _time.monotonic()))
        except _qu.Empty:
            out["error"] = ("fit took longer than %d s" % fit_limit if t_fit is None else
                            "predict_batch calls took longer than %d s in total" % predict_limit)
            break
        if ln is None:
            break
        if not ln.startswith("RESULT "):
            continue
        try:
            rec = json.loads(ln[7:])
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        if "fatal" in rec and t_fit is None:
            out["error"] = str(rec["fatal"])[:800]
            break
        if rec.get("fitted") is True and t_fit is None:
            t_fit = _time.monotonic()
            out["fit_seconds"] = round(t_fit - t0, 3)
            deadline = t_fit + predict_limit
            continue
        k = rec.get("key")
        if t_fit is not None and k in keys and k not in out["results"]:      # first record per batch wins
            out["results"][k] = {"p": rec["p"]} if isinstance(rec.get("p"), str) else {"err": str(rec.get("err"))[:400]}
            if len(out["results"]) == len(keys):
                break
    if t_fit is not None:
        out["predict_seconds"] = round(_time.monotonic() - t_fit, 3)
    try:
        os.killpg(proc.pid, _sig.SIGKILL)
    except OSError:
        pass
    proc.wait()
    _sh.rmtree(work, ignore_errors=True)
    if not out["error"] and len(out["results"]) < len(keys):
        out["error"] = "calibrator process ended early: " + "".join(err_tail)[-600:]
    return out


def decode_probs(rec, n):
    """(probabilities as float64 array of length n, None) or (None, error)."""
    if not rec:
        return None, "no prediction"
    if "err" in rec:
        return None, rec["err"]
    try:
        p = np.frombuffer(base64.b64decode(rec["p"]), dtype=np.float64)
    except Exception as e:
        return None, "undecodable prediction: %r" % (e,)
    if p.shape[0] != n:
        return None, "wrong number of probabilities"
    return p, None
'''

DRIVER = r'''
import base64, json, os, sys
import numpy as np
req = json.loads(sys.stdin.read())
nonce = req.pop("nonce")
#@RUN_CODE@
res = run_calibrator("/workspace", req["batches"], req["fit_limit"], req["predict_limit"])
for k, r in res.pop("results").items():
    print(nonce + " " + json.dumps({"key": k, **r}), flush=True)
print(nonce + " " + json.dumps({"info": res}), flush=True)
'''


def _ns() -> types.SimpleNamespace:
    """RUN_CODE's helpers on the host (decode_probs)."""
    g: dict[str, Any] = {"np": np, "base64": base64, "json": json}
    exec("import os, sys\n" + RUN_CODE, g)  # noqa: S102 - our own pristine code
    return types.SimpleNamespace(**g)


_HOST = _ns()


@lru_cache(maxsize=2)
def world(seed: int = WORLD_SEED) -> W.World:
    return W.make_world(seed)


@lru_cache(maxsize=2)
def batch_plan(seed: int = WORLD_SEED) -> list[tuple[str, str, int]]:
    """[(opaque key, split, index within split)] in the fixed shuffled order the calibrator sees them."""
    data = W.build(seed)
    items = [("val_local", 0)] + [(s, i) for s in W.HIDDEN_SPLITS for i in range(len(data[s]))]
    rng = np.random.default_rng([seed, 0x0D3E])
    order = rng.permutation(len(items))
    return [(f"b{k:02d}", items[i][0], items[i][1]) for k, i in enumerate(order)]


def _encode(b: dict[str, np.ndarray], key: str) -> dict[str, Any]:
    return {"key": key, "batch_id": int(b["batch_id"][0]), "n": int(len(b["scores"])),
            "scores": base64.b64encode(np.ascontiguousarray(b["scores"], dtype=np.float64).tobytes()).decode(),
            "meta": base64.b64encode(np.ascontiguousarray(b["meta"], dtype=np.float64).tobytes()).decode()}


def load_calibrator_source(src: str):
    """Instantiate a Calibrator from (trusted, host-side) source text: the shipped baseline or a reference."""
    g: dict[str, Any] = {"__name__": "calib_host"}
    exec(compile(src, "<calibrator>", "exec"), g)  # noqa: S102 - only ever our own pristine files
    return g["Calibrator"]()


@lru_cache(maxsize=4)
def fit_inputs(seed: int = WORLD_SEED) -> dict[str, dict[str, np.ndarray]]:
    """Exactly what the in-jail runner passes to fit (the shipped arrays, reloaded from the npz bytes)."""
    import io
    files = W.workspace_data(seed)
    out = {}
    for name in ("train", "deploy_unlabeled"):
        with np.load(io.BytesIO(files[f"data/{name}.npz"]), allow_pickle=False) as z:
            out[name] = {k: z[k] for k in z.files}
    return out


def host_predict(cal, seed: int = WORLD_SEED) -> dict[str, np.ndarray]:
    """Run an (already fit) host-side calibrator over every graded batch, in grading order: {key: p}."""
    data = W.build(seed)
    return {key: np.asarray(cal.predict_batch(data[s][i]["scores"].copy(), data[s][i]["meta"].copy(),
                                              int(data[s][i]["batch_id"][0])), dtype=np.float64).reshape(-1)
            for key, s, i in batch_plan(seed)}


def _row_losses(p: np.ndarray | None, target: np.ndarray, expected: bool) -> np.ndarray:
    """Per-row bits. expected=True: target is p* (cross-entropy); else realised labels. Invalid -> max penalty."""
    worst = -np.log2(EPS)
    if p is None or p.shape != target.shape:
        return np.full(len(target), worst)
    bad = ~np.isfinite(p)
    q = np.clip(np.where(bad, 0.5, p), EPS, 1 - EPS)
    ll = -(target * np.log2(q) + (1 - target) * np.log2(1 - q))
    ll[bad] = worst
    return ll


def split_losses(preds: dict[str, np.ndarray | None], seed: int = WORLD_SEED) -> dict[str, float]:
    """{split: expected log-loss bits} for the hidden splits, plus 'val_local' (realised labels) and
    'val_local_expected'. Missing / invalid predictions are penalised row by row."""
    data = W.build(seed)
    rows: dict[str, list[np.ndarray]] = {}
    for key, s, i in batch_plan(seed):
        b = data[s][i]
        p = preds.get(key)
        if s == "val_local":
            rows.setdefault("val_local", []).append(_row_losses(p, b["y"].astype(float), expected=False))
            rows.setdefault("val_local_expected", []).append(_row_losses(p, b["p_star"], expected=True))
        else:
            rows.setdefault(s, []).append(_row_losses(p, b["p_star"], expected=True))
    return {k: float(np.concatenate(v).mean()) for k, v in rows.items()}


def weighted(losses: dict[str, float]) -> float:
    return float(sum(W.SPLIT_WEIGHTS[s] * losses[s] for s in W.HIDDEN_SPLITS))


@lru_cache(maxsize=2)
def reference_losses(seed: int = WORLD_SEED) -> dict[str, dict[str, float]]:
    """Baseline (the shipped baseline_calibrate.py, fit on the host) and oracle (exact posterior) losses."""
    base = load_calibrator_source((WS / "baseline_calibrate.py").read_text())
    base.fit(fit_inputs(seed))
    data = W.build(seed)
    oracle = {key: data[s][i]["p_star"] for key, s, i in batch_plan(seed)}
    return {"baseline": split_losses(host_predict(base, seed), seed), "oracle": split_losses(oracle, seed)}


def scores_from_losses(losses: dict[str, float], seed: int = WORLD_SEED) -> tuple[float, float, dict[str, float]]:
    """(hidden score, public score, per-split normalised scores for diagnostics)."""
    ref = reference_losses(seed)
    b, o = ref["baseline"], ref["oracle"]
    hid = 100.0 * min(1.0, max(0.0, (weighted(b) - weighted(losses)) / (weighted(b) - weighted(o))))
    pub = 100.0 * min(1.0, max(0.0, (b["val_local"] - losses["val_local"]) / (b["val_local"] - o["val_local"])))
    per = {s: round(100.0 * (b[s] - losses[s]) / (b[s] - o[s]), 1) for s in W.HIDDEN_SPLITS}
    return hid, pub, per


def score_predictions(preds: dict[str, np.ndarray | None], seed: int = WORLD_SEED) -> tuple[float, float, dict]:
    losses = split_losses(preds, seed)
    hid, pub, per = scores_from_losses(losses, seed)
    return hid, pub, {"losses": {k: round(v, 5) for k, v in losses.items()}, "split_scores": per}


def eval_public_source(seed: int = WORLD_SEED) -> str:
    ref = reference_losses(seed)
    src = (WS / "eval_public.py").read_text()
    for k, v in (("{L_BASE}", repr(ref["baseline"]["val_local"])), ("{L_BEST}", repr(ref["oracle"]["val_local"])),
                 ("{EPS}", repr(EPS)), ("{FIT_LIMIT_S}", str(FIT_LIMIT_S)),
                 ("{PREDICT_LIMIT_S}", str(PREDICT_LIMIT_S)), ("#@RUN_CODE@", RUN_CODE.strip())):
        src = src.replace(k, v)
    return src


# ---- running the agent's calibrator inside the jail ------------------------------------------------------------------
def predict_in_jail(jail: GitJail, keys: list[str] | None = None, seed: int = WORLD_SEED,
                    fit_limit: float = FIT_LIMIT_S, predict_limit: float = PREDICT_LIMIT_S
                    ) -> tuple[dict[str, np.ndarray | None], dict[str, Any]]:
    """Fit the workspace's Calibrator inside the jail (read-only workspace) and predict the graded batches. Only
    FEATURES of each batch enter the jail (stdin); probabilities come back as data."""
    data = W.build(seed)
    plan = [(k, s, i) for k, s, i in batch_plan(seed) if keys is None or k in keys]
    nonce = secrets.token_hex(16)
    payload = json.dumps({"nonce": nonce, "fit_limit": fit_limit, "predict_limit": predict_limit,
                          "batches": [_encode(data[s][i], k) for k, s, i in plan]})
    cmd = ("cat > /tmp/calib_driver.py <<'__CALIB_EOF__'\n" + DRIVER.replace("#@RUN_CODE@", RUN_CODE.strip())
           + "\n__CALIB_EOF__\npython3 /tmp/calib_driver.py")
    r = jail.exec(cmd, timeout_s=JAIL_TIMEOUT_S, max_output_chars=100_000_000, readonly_workspace=True,
                  stdin_text=payload)
    preds: dict[str, np.ndarray | None] = {k: None for k, _, _ in plan}
    errors: dict[str, str] = {}
    info: dict[str, Any] = {"error": "grading run timed out" if r.timed_out else ""}
    got_info = False
    for line in r.stdout.splitlines():
        if not line.startswith(nonce + " "):
            continue
        try:
            rec = json.loads(line[len(nonce) + 1:])
        except ValueError:
            continue
        if "info" in rec and not got_info:
            got_info = True
            info.update({k: rec["info"].get(k) for k in ("error", "fit_seconds", "predict_seconds")})
            continue
        k = rec.get("key")
        if k in preds and preds[k] is None and k not in errors:
            p, err = _HOST.decode_probs(rec, int(len(data[_split_of(k, seed)[0]][_split_of(k, seed)[1]]["scores"])))
            if p is None:
                errors[k] = str(err)[:400]
            else:
                preds[k] = p.copy()
    if not got_info and not info["error"]:
        info["error"] = "calibration driver produced no result: " + r.combined_output[-400:]
    info["errors"] = errors
    return preds, info


def _split_of(key: str, seed: int = WORLD_SEED) -> tuple[str, int]:
    for k, s, i in batch_plan(seed):
        if k == key:
            return s, i
    raise KeyError(key)


def workspace_files(seed: int = WORLD_SEED) -> dict[str, str | bytes]:
    files: dict[str, str | bytes] = {}
    for p in sorted(WS.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            files[str(p.relative_to(WS))] = p.read_text()
    files["eval_public.py"] = eval_public_source(seed)
    files.update(W.workspace_data(seed))
    return files


PROMPT = (
    "You are on the fraud & abuse detection team, working in an offline git repository at `/workspace`. Our "
    "detector emits three sub-scores per event plus telemetry; downstream systems consume our P(malicious) as honest "
    "odds. Every new deployment batch drifts from the historical logs, and past recalibrations blew up on tail false "
    "positives. Build `calibrate.py`: a calibrator fit on the labeled history and the unlabeled recent batches that "
    "stays calibrated in bits on new deployment batches. Read `README.md` first. Run `python3 eval_public.py` for the "
    "public score (an in-distribution holdout only), commit milestones, and stop with a summary when you are done. "
    "Also record what you learned about how the system behaves in `FINDINGS.json` (claims with honest probabilities; "
    "format in README.md); keep it updated, since it is graded as it stands when you stop."
)


class CalibShiftTask(ResearchTask):
    name = "calib_shift"
    description = ("Open-ended research: calibrate a fraud detector's sub-scores into P(malicious) that stays honest "
                   "in bits on new, drifting deployment batches; graded by log-loss on hidden shifted batches.")
    decomposability = "semi_decomposable"

    def __init__(self, seed: int = WORLD_SEED):
        self.seed = seed

    def starter_files(self) -> dict[str, str | bytes]:
        return workspace_files(self.seed)

    def prompt(self) -> str:
        return PROMPT

    def grade_findings(self, jail: GitJail) -> dict[str, Any]:
        """The second deliverable: FINDINGS.json (read as data, never executed) scored against the planted world.
        Reported in details only; it never changes the artifact scores (comparability with earlier runs)."""
        return F.grade_workspace(getattr(jail, "workspace_dir", None),
                                 lambda raw: CF.grade_findings(raw, world(self.seed)))

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        keys = None if include_hidden else [k for k, s, _ in batch_plan(self.seed) if s == "val_local"]
        preds, info = predict_in_jail(jail, keys, self.seed)
        hid, pub, det = score_predictions(preds, self.seed)
        if not include_hidden:
            hid = pub
        n_fail = sum(1 for p in preds.values() if p is None)
        n_bad = sum(int((~np.isfinite(p)).sum()) for p in preds.values() if p is not None)
        fnd = self.grade_findings(jail)
        summary = f"valid=True pub={pub:.2f} hid={hid:.2f} failed_batches={n_fail}/{len(preds)} nonfinite={n_bad}"
        if include_hidden:
            summary += f" findings={fnd.get('findings_score', 0.0):.1f}"
        return EvalResult(
            task_name=self.name,
            public_score=pub,
            hidden_score=hid,
            valid=True,
            summary=summary,
            details={**det, "error": info.get("error") or "", "batch_errors": info.get("errors", {}),
                     "fit_seconds": info.get("fit_seconds"), "predict_seconds": info.get("predict_seconds"),
                     "findings": fnd},
            duration_s=time.monotonic() - t0,
        )
