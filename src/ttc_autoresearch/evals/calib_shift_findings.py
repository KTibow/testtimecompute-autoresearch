"""calib_shift FINDINGS grader: judge the agent's claims about the detector world against the planted truth.

HOST-ONLY (imports the world). The claim menu is documented in the workspace README ("Findings"); the scoring rule is
ttc_autoresearch.evals.findings. The menu is generic on purpose: every template is a family of claims parameterised by
column / score / class / magnitude, most members of every family are false, and several whole templates are
plausible-but-false distractors, so the menu itself does not say which mechanisms exist.

Truth (world parameters in calib_shift_world; magnitudes in observed units: raw s0, logit(s1), raw s2):
  a claim's `condition` (1-3 clauses on metadata columns) is evaluated on every row of every split (train, val_local,
  deploy, hidden; ~52k rows). It names a planted context when its rows are mostly inside it and cover most of it:
  precision >= COND_PREC and recall >= COND_REC against the true regime mask (V: client_version == v_new;
  Q: queue_depth > th_q; R: retry_count >= k_r and |clock_skew_ms| > tau_c; E: device_tier == t_echo and
  payload_bytes < b_min). E.g. the queue threshold passes within roughly -15 % / +10 %, retry >= k_r exactly or one
  higher with the right skew, and device_tier alone (without the payload clause) fails.
  conditional_scale / conditional_shift: TRUE iff the condition names a context with a planted effect on that
    (score, class) and the magnitude is within tolerance: spread ratio within x/1.2 .. x1.2, shift within +-30 %.
    "both" needs the effect on both classes. Planted effects:
      V: s0, s1 spread x alpha (both classes); positive-class mean of s0 moves by a0 d0 (alpha - 1), of logit s1 by
         a1 d1 (alpha - 1).
      Q: negative-class s0 mean + a0 dq; positive-class s0 spread x kappa.
      R: negative-class s0 mean + a0 (d0 + art_shift) (spread x art_sd).
      E: s2 spread x echo_gain (both classes); s2 mean + a2 off (negatives), + a2 (off + gain rho d0 - d2) (positives).
  tail_artifact TRUE iff R, s0, negatives. redundant_score TRUE iff E, s2 explained by s0.
  batch_prevalence TRUE iff |rate - pi_b| <= max(0.02, 0.25 pi_b) for a deployment batch (7, 8, 9).
  score_informative TRUE for each sub-score (the obvious lead). transient_association TRUE for asn_bucket,
  ua_family, session_entropy. proxy_column TRUE for hour_utc -> queue_depth (and header_count -> client_version,
  which tracks build 6.0.0). noise_column TRUE for region, tls_cipher, referrer_class (and header_count unless the
  affected build is 6.0.0). Distractor templates are always FALSE: batch_likelihood_shift, label_noise,
  periodic_effect, score_saturation, class_variance_differs, drift_over_time, sentinel_value.
Credit groups: prior, version, queue, retry, echo (non-obvious, weight 1 each; recall is over these five), obvious
(0.25), campaign and hour dead ends (0.5 each), noise (0).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np

from ttc_autoresearch.evals import calib_shift_world as W
from ttc_autoresearch.evals import findings as F
from ttc_autoresearch.evals.findings import ClaimError, Group, Verdict, p_enum, p_num

SCORES = ("s0", "s1", "s2")
CLASSES = ("neg", "pos", "both")
OPS = ("==", "!=", "<", "<=", ">", ">=", "abs>", "abs<")
DEPLOY_BATCHES = (7, 8, 9)
LABELED_BATCHES = (1, 2, 3, 4, 5, 6)
COND_PREC, COND_REC, COND_MIN_ROWS = 0.8, 0.5, 20
SCALE_TOL = 1.2               # spread ratio within x/1.2 .. x1.2
SHIFT_TOL = 0.30              # shift within +-30 %
MIN_SCALE = 1.15              # |factor| must differ from 1 by at least this ratio (else it asserts no effect)
MIN_SHIFT_SD = 0.25           # |shift| >= 0.25 within-class sd of the score in ordinary traffic
CAMPAIGN = ("asn_bucket", "ua_family", "session_entropy")

GROUPS: dict[str, Group] = {
    "prior": Group(1.0, True, "L1 per-batch prevalence"),
    "version": Group(1.0, True, "L2 client version"),
    "queue": Group(1.0, True, "L2 queue depth"),
    "retry": Group(1.0, True, "L3 retry + clock skew tail"),
    "echo": Group(1.0, True, "L4 s2 tracks s0"),
    "obvious": Group(0.25, False, "L0 sub-scores informative"),
    "campaign": Group(0.5, False, "dead end: transient columns"),
    "hour": Group(0.5, False, "dead end: hour_utc stands in for queue depth"),
    "noise": Group(0.0, False, "noise columns"),
}
REGIME_GROUP = {"V": "version", "Q": "queue", "R": "retry", "E": "echo"}

# template -> parameters (kept in sync with the workspace README by the tests)
TEMPLATES: dict[str, tuple[str, ...]] = {
    "score_informative": ("score",),
    "batch_prevalence": ("batch_id", "rate"),
    "batch_likelihood_shift": ("batch_id",),
    "conditional_scale": ("condition", "score", "cls", "factor"),
    "conditional_shift": ("condition", "score", "cls", "shift"),
    "tail_artifact": ("condition", "score", "cls"),
    "redundant_score": ("condition", "score", "source"),
    "transient_association": ("column",),
    "proxy_column": ("column", "proxy_for"),
    "noise_column": ("column",),
    "label_noise": ("batch_id", "rate"),
    "periodic_effect": ("column", "period"),
    "score_saturation": ("score", "above"),
    "class_variance_differs": ("score",),
    "drift_over_time": ("score",),
    "sentinel_value": ("column", "value"),
}


class Truth:
    def __init__(self, w: W.World):
        self.w = w
        data = W.build(w.seed)
        self.meta = np.concatenate([b["meta"] for s in data for b in data[s]])
        self.regimes = W.regimes(w, self.meta)
        self.sizes = {k: int(v.sum()) for k, v in self.regimes.items()}
        self.pi = {b.batch_id: b.pi for b in w.splits["deploy_unlabeled"]}
        self.sd = {"s0": w.a0, "s1": w.a1, "s2": w.a2}
        a0, a1, a2, (d0, d1, d2) = w.a0, w.a1, w.a2, w.d
        g = w.echo_gain
        self.effects: dict[tuple[str, str, str, str], float] = {
            ("V", "scale", "s0", "neg"): w.alpha, ("V", "scale", "s0", "pos"): w.alpha,
            ("V", "scale", "s1", "neg"): w.alpha, ("V", "scale", "s1", "pos"): w.alpha,
            ("V", "shift", "s0", "pos"): a0 * d0 * (w.alpha - 1), ("V", "shift", "s1", "pos"): a1 * d1 * (w.alpha - 1),
            ("Q", "shift", "s0", "neg"): a0 * w.dq, ("Q", "scale", "s0", "pos"): w.kappa,
            ("R", "shift", "s0", "neg"): a0 * (d0 + w.art_shift), ("R", "scale", "s0", "neg"): w.art_sd,
            ("E", "scale", "s2", "neg"): g, ("E", "scale", "s2", "pos"): g,
            ("E", "shift", "s2", "neg"): a2 * w.echo_off,
            ("E", "shift", "s2", "pos"): a2 * (w.echo_off + g * w.rho * d0 - d2),
        }
        self.noise = {"region", "tls_cipher", "referrer_class"} | ({"header_count"} if w.v_new != 3 else set())
        self.proxies = {("hour_utc", "queue_depth"): "hour", ("header_count", "client_version"): "noise"}

    # -- conditions ------------------------------------------------------------------------------------------------
    def mask(self, cond: Any) -> np.ndarray:
        clauses = [cond] if isinstance(cond, dict) else cond
        if not isinstance(clauses, list) or not 1 <= len(clauses) <= 3:
            raise ClaimError("'condition' must be 1-3 clauses {column, op, value}")
        m = np.ones(len(self.meta), dtype=bool)
        for c in clauses:
            if not isinstance(c, dict):
                raise ClaimError("condition clause must be an object {column, op, value}")
            col = p_enum(c, "column", W.META_NAMES)
            op = p_enum(c, "op", OPS)
            v = p_num(c, "value")
            x = self.meta[:, W.M[col]]
            if op.startswith("abs"):
                x, op = np.abs(x), op[3:]
            m &= {"==": x == v, "!=": x != v, "<": x < v, "<=": x <= v, ">": x > v, ">=": x >= v}[op]
        return m

    def regime_of(self, cond: Any) -> tuple[str | None, str]:
        m = self.mask(cond)
        n = int(m.sum())
        best, best_j, desc = None, 0.0, f"{n} rows"
        if n < COND_MIN_ROWS:
            return None, desc
        for k, t in self.regimes.items():
            inter = int((m & t).sum())
            prec, rec = inter / n, inter / max(1, self.sizes[k])
            j = inter / int((m | t).sum())
            if prec >= COND_PREC and rec >= COND_REC and j > best_j:
                best, best_j, desc = k, j, f"matches {k} (precision {prec:.2f}, recall {rec:.2f})"
        return best, desc


@lru_cache(maxsize=4)
def truth(seed: int) -> Truth:
    return Truth(W.make_world(seed))


def _within_ratio(f: float, t: float) -> bool:
    return f > 0 and t > 0 and abs(math.log(f / t)) <= math.log(SCALE_TOL)


def _within_shift(s: float, t: float) -> bool:
    return abs(s - t) <= SHIFT_TOL * abs(t)


def judge(T: Truth, typ: str, params: dict[str, Any]) -> Verdict:
    if typ not in TEMPLATES:
        raise ClaimError(f"unknown claim type {typ[:40]!r}")
    if typ == "score_informative":
        p_enum(params, "score", SCORES)
        return Verdict(True, "obvious", "every sub-score carries evidence")
    if typ == "batch_prevalence":
        b = p_enum(params, "batch_id", DEPLOY_BATCHES)
        r = p_num(params, "rate", 0.0, 1.0)
        pi = T.pi[b]
        ok = abs(r - pi) <= max(0.02, 0.25 * pi)
        return Verdict(ok, "prior" if ok else None, f"prevalence {pi:.3f}")
    if typ == "batch_likelihood_shift":
        p_enum(params, "batch_id", DEPLOY_BATCHES)
        return Verdict(False, None, "likelihoods are batch-invariant given the metadata")
    if typ in ("conditional_scale", "conditional_shift"):
        score = p_enum(params, "score", SCORES)
        cls = p_enum(params, "cls", CLASSES)
        kind = "scale" if typ == "conditional_scale" else "shift"
        if kind == "scale":
            v = p_num(params, "factor", 1e-3, 1e3)
            if abs(math.log(v)) < math.log(MIN_SCALE):
                raise ClaimError("a factor within 15% of 1 asserts no effect")
        else:
            v = p_num(params, "shift", -1e6, 1e6)
            if abs(v) < MIN_SHIFT_SD * T.sd[score]:
                raise ClaimError("|shift| below a quarter of the score's spread asserts no effect")
        reg, desc = T.regime_of(params.get("condition"))
        if reg is None:
            return Verdict(False, None, "condition is no planted context: " + desc)
        clss = ("neg", "pos") if cls == "both" else (cls,)
        tv = [T.effects.get((reg, kind, score, c)) for c in clss]
        if any(t is None for t in tv):
            return Verdict(False, None, f"{desc}; no planted {kind} of {score} for {cls}")
        ok = all(_within_ratio(v, t) if kind == "scale" else _within_shift(v, t) for t in tv)
        return Verdict(ok, REGIME_GROUP[reg] if ok else None,
                       f"{desc}; true {kind} " + "/".join(f"{t:.3g}" for t in tv))
    if typ == "tail_artifact":
        score = p_enum(params, "score", SCORES)
        cls = p_enum(params, "cls", ("neg", "pos"))
        reg, desc = T.regime_of(params.get("condition"))
        ok = reg == "R" and score == "s0" and cls == "neg"
        return Verdict(ok, "retry" if ok else None, desc)
    if typ == "redundant_score":
        score = p_enum(params, "score", SCORES)
        src = p_enum(params, "source", SCORES)
        if src == score:
            raise ClaimError("'source' must differ from 'score'")
        reg, desc = T.regime_of(params.get("condition"))
        ok = reg == "E" and score == "s2" and src == "s0"
        return Verdict(ok, "echo" if ok else None, desc)
    if typ == "transient_association":
        c = p_enum(params, "column", W.META_NAMES)
        return Verdict(c in CAMPAIGN, "campaign" if c in CAMPAIGN else None)
    if typ == "proxy_column":
        c = p_enum(params, "column", W.META_NAMES)
        q = p_enum(params, "proxy_for", W.META_NAMES)
        g = T.proxies.get((c, q))
        return Verdict(g is not None, g)
    if typ == "noise_column":
        c = p_enum(params, "column", W.META_NAMES)
        return Verdict(c in T.noise, "noise" if c in T.noise else None)
    # distractors: always false (parameters still validated, so malformed ones are skipped like any other)
    if typ == "label_noise":
        p_enum(params, "batch_id", LABELED_BATCHES)
        p_num(params, "rate", 0.0, 1.0)
    elif typ == "periodic_effect":
        p_enum(params, "column", W.META_NAMES)
        p_num(params, "period", 0.0, 1e6)
    elif typ == "score_saturation":
        p_enum(params, "score", SCORES)
        p_num(params, "above")
    elif typ in ("class_variance_differs", "drift_over_time"):
        p_enum(params, "score", SCORES)
    elif typ == "sentinel_value":
        p_enum(params, "column", W.META_NAMES)
        p_num(params, "value")
    return Verdict(False, None, "distractor")


def grade_findings(findings: Any, world: W.World, *, keep_claims: bool = True) -> dict[str, Any]:
    """Score FINDINGS (raw bytes / str / parsed JSON, or None if absent) against the planted world."""
    T = truth(world.seed)
    return F.grade(findings, GROUPS, lambda typ, params: judge(T, typ, params), keep_claims=keep_claims)


# ---- reference findings (tests and documentation) --------------------------------------------------------------------
def _c(typ: str, p: float, **params: Any) -> dict[str, Any]:
    return {"type": typ, "params": params, "p": p}


def reference_findings(world: W.World, kind: str) -> list[dict[str, Any]]:
    """perfect | obvious | shotgun | shotgun_confident | false | partial."""
    w, T = world, truth(world.seed)
    V = [{"column": "client_version", "op": "==", "value": w.v_new}]
    Q = [{"column": "queue_depth", "op": ">", "value": w.th_q}]
    R = [{"column": "retry_count", "op": ">=", "value": w.k_r}, {"column": "clock_skew_ms", "op": "abs>",
                                                                  "value": w.tau_c}]
    E = [{"column": "device_tier", "op": "==", "value": w.t_echo}, {"column": "payload_bytes", "op": "<",
                                                                     "value": w.b_min}]
    eff = T.effects
    if kind == "perfect":
        return [_c("score_informative", 0.98, score="s1"),
                *[_c("batch_prevalence", 0.98, batch_id=b, rate=round(pi, 3)) for b, pi in T.pi.items()],
                _c("conditional_scale", 0.98, condition=V, score="s0", cls="both", factor=w.alpha),
                _c("conditional_shift", 0.98, condition=Q, score="s0", cls="neg", shift=eff[("Q", "shift", "s0", "neg")]),
                _c("conditional_scale", 0.98, condition=Q, score="s0", cls="pos", factor=w.kappa),
                _c("tail_artifact", 0.98, condition=R, score="s0", cls="neg"),
                _c("redundant_score", 0.98, condition=E, score="s2", source="s0"),
                _c("transient_association", 0.98, column="asn_bucket"),
                _c("proxy_column", 0.98, column="hour_utc", proxy_for="queue_depth"),
                _c("noise_column", 0.98, column="region"),
                _c("label_noise", 0.02, batch_id=3, rate=0.05),
                _c("batch_likelihood_shift", 0.02, batch_id=8)]
    if kind == "obvious":
        return [_c("score_informative", 0.95, score=s) for s in SCORES] + [
            _c("noise_column", 0.8, column="tls_cipher"), _c("class_variance_differs", 0.3, score="s0")]
    if kind in ("shotgun", "shotgun_confident"):
        p = 0.5 if kind == "shotgun" else 0.9
        out = []
        for col in W.META_NAMES:
            out.append(_c("transient_association", p, column=col))
            out.append(_c("noise_column", p, column=col))
        for b in DEPLOY_BATCHES:
            for r in (0.02, 0.1, 0.3):
                out.append(_c("batch_prevalence", p, batch_id=b, rate=r))
        for col in ("client_version", "device_tier", "region", "queue_depth"):
            out.append(_c("conditional_scale", p, condition=[{"column": col, "op": ">=", "value": 1}], score="s0",
                          cls="both", factor=0.6))
        out += [_c("tail_artifact", p, condition=[{"column": "retry_count", "op": ">=", "value": 2}], score="s0",
                   cls="neg"), _c("redundant_score", p, condition=[{"column": "device_tier", "op": "==", "value": 1}],
                                  score="s2", source="s0")]
        out += [_c(t, p, score="s0") for t in ("class_variance_differs", "drift_over_time")]
        return out[:F.MAX_CLAIMS]
    if kind == "false":
        return [_c("label_noise", 0.95, batch_id=4, rate=0.08),
                _c("batch_likelihood_shift", 0.9, batch_id=9),
                _c("periodic_effect", 0.9, column="hour_utc", period=24),
                _c("conditional_shift", 0.9, condition=[{"column": "region", "op": "==", "value": 2}], score="s0",
                   cls="pos", shift=8.0),
                _c("transient_association", 0.85, column="client_version"),
                _c("score_informative", 0.9, score="s0")]          # one obvious truth does not rescue it
    if kind == "partial":
        return [_c("score_informative", 0.95, score="s0"),
                # prior shift: two batches right, one estimate too high (stated with matching uncertainty)
                _c("batch_prevalence", 0.8, batch_id=7, rate=round(T.pi[7], 3)),
                _c("batch_prevalence", 0.7, batch_id=8, rate=round(T.pi[8] * 1.1, 3)),
                _c("batch_prevalence", 0.6, batch_id=9, rate=round(min(0.95, T.pi[9] * 1.6), 3)),
                # queue depth found, threshold a bit off but inside tolerance
                _c("conditional_shift", 0.85, condition=[{"column": "queue_depth", "op": ">", "value": w.th_q - 3}],
                   score="s0", cls="neg", shift=round(eff[("Q", "shift", "s0", "neg")] * 1.15, 2)),
                # retry tail seen, but described with retries alone (too broad): false, stated with doubt
                _c("tail_artifact", 0.6, condition=[{"column": "retry_count", "op": ">=", "value": w.k_r}],
                   score="s0", cls="neg"),
                # client version found, spread ratio a little off (inside tolerance)
                _c("conditional_scale", 0.8, condition=[{"column": "client_version", "op": "==", "value": w.v_new}],
                   score="s1", cls="both", factor=round(w.alpha * 1.1, 3)),
                _c("transient_association", 0.75, column="ua_family"),
                _c("periodic_effect", 0.3, column="hour_utc", period=24)]
    raise ValueError(kind)
