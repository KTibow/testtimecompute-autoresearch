"""calib_shift world: a seeded generative model of a fraud/abuse detector's logs under compound deployment shift.

HOST-ONLY. Nothing in this module (constants, parameters, hidden splits, the exact posterior) enters the workspace;
the workspace only receives the train / val_local / deploy_unlabeled arrays sampled here.

Generative model (all constants perturbed by the world seed; ranges in make_world):
  y ~ Bern(pi_b) per deployment batch b.
  Latent detector evidence z_k | y ~ N(y * d_k, 1), k = 0, 1, 2, conditionally independent; d0 in [1.9, 2.2],
  d1 in [1.0, 1.3], d2 in [0.8, 1.1] (s0 carries most of the evidence: the shipped baseline is Platt on s0 alone).
  Observed sub-scores: s0 = c0 + a0 * zeta0 ("anomaly score"), s1 = sigmoid(c1 + a1 * zeta1) (a probability-like
  head), s2 = c2 + a2 * zeta2, where zeta = z after the context mechanisms below.
  Lead 0 (obvious): use all three sub-scores (logit of s1) with a fitted logistic / generative model.
  Lead 1 (prior shift): pi_b varies a lot between deployment batches (hidden: 0.01 .. 0.42); score likelihoods are
    batch-invariant given the context -> EM / BBSE prior adaptation on each unlabeled batch at predict time.
  Lead 2 (client version + queue depth): rows from one client version `v_new` (seeded) have zeta0, zeta1 scaled by
    alpha in [0.55, 0.72] around the negative-class centre (compressed: missed detections); rows with
    queue_depth > th_q have NEGATIVE zeta0 shifted up by dq in [1.1, 1.8] and positive zeta0 compressed towards its
    mean by kappa in [0.5, 0.7]. ~2-3.5% of labeled rows each; 35-60% / 25-40% of deploy_unlabeled.
  Lead 3 (retry storms): rows with retry_count >= k_r (3..5) AND |clock_skew_ms| > tau_c (180..420): negatives'
    zeta0 is replaced by an artifact component N(mu1 + art_shift, art_sd^2), art_shift in [1.8, 2.4], ABOVE the
    positive mean (extreme-score false positives). 0.6% of train, 0.15% of val_local, 5% of the tail-stress split.
  Lead 4 (echo): on device_tier == t_echo with payload_bytes < b_min, s2 silently echoes s0 through the wrong
    normalisation: zeta2 = off + gain * (rho * zeta0 + sqrt(1 - rho^2) * eps), rho in [0.93, 0.97], gain in
    [1.6, 1.9], off in [0.15, 0.35]; it carries no information about y beyond s0. ~3% of labeled rows, 35% of H5.
  Dead ends: a historical attack campaign makes asn_bucket / ua_family / session_entropy predictive on some labeled
    days (and in-distribution data) but not in new deployments; hour_utc looks periodic only because high queue
    depth clusters at peak hours in historical data; region / tls_cipher / referrer_class / header_count are noise.
Hidden splits (weights): H1 in-distribution (0.10), H2 prior shift (0.275), H3 version/queue rollout (0.30),
H4 retry-storm tail stress (0.15), H5 device-tier rollout (0.175); 12 batches, 26,000 rows.

The Bayes posterior p*(y | scores, meta, batch) is exact (posterior()); the grader scores the expected log-loss
E_{y ~ p*}[-log2 p_hat], i.e. cross-entropy against the exact posterior (noise-free; realized labels are also drawn).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from dataclasses import dataclass, field, asdict
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.special import ndtr, ndtri

META_NAMES = ("client_version", "queue_depth", "retry_count", "clock_skew_ms", "device_tier", "payload_bytes",
              "hour_utc", "region", "asn_bucket", "ua_family", "session_entropy", "tls_cipher", "referrer_class",
              "header_count")
M = {n: i for i, n in enumerate(META_NAMES)}
VERSIONS = ("5.2.1", "5.3.0", "5.4.2", "6.0.0")
N_TIER, N_REGION, N_ASN, N_UA, N_TLS, N_REF = 4, 6, 16, 8, 5, 6


@dataclass(frozen=True)
class BatchSpec:
    batch_id: int
    n: int
    pi: float          # prevalence
    v: float           # fraction of rows from client version v_new
    q: float           # fraction with queue_depth > th_q
    r: float           # fraction in a retry storm
    e: float           # fraction on the echoing tier with small payloads
    camp: float        # campaign strength (fraction of positives that are campaign traffic)
    hour_conf: bool    # high queue concentrates at peak hours (historical traffic pattern)
    day: int = 0


@dataclass(frozen=True)
class World:
    seed: int
    d: tuple[float, float, float]
    c0: float
    a0: float
    c1: float
    a1: float
    c2: float
    a2: float
    v_new: int
    p_version_old: tuple[float, ...]
    alpha: float
    q_mu: float
    q_sd: float
    th_q: float
    dq: float
    kappa: float
    k_r: int
    tau_c: float
    art_shift: float
    art_sd: float
    t_echo: int
    b_min: float
    rho: float
    echo_gain: float
    echo_off: float
    p_tier: tuple[float, ...]
    pl_mu: float
    pl_sd: float
    k_asn: int
    k_ua: int
    ent_shift: float
    p_asn: tuple[float, ...]
    p_ua: tuple[float, ...]
    peak_hour: int
    splits: dict[str, tuple[BatchSpec, ...]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["splits"] = {k: [asdict(b) for b in v] for k, v in self.splits.items()}
        return out


def _u(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def _dirichlet(rng: np.random.Generator, k: int, conc: float) -> tuple[float, ...]:
    p = rng.dirichlet(np.full(k, conc))
    p = 0.85 * p + 0.15 / k
    return tuple(float(x) for x in p / p.sum())


def make_world(seed: int) -> World:
    rng = np.random.default_rng([seed, 0xCA1B])
    d = (_u(rng, 1.9, 2.2), _u(rng, 1.0, 1.3), _u(rng, 0.8, 1.1))
    v_new = int(rng.integers(len(VERSIONS)))
    q_mu, q_sd = _u(rng, 2.6, 3.2), _u(rng, 0.45, 0.6)
    th_q = float(np.round(np.exp(q_mu + q_sd * _u(rng, 1.7, 2.1))))
    pl_mu, pl_sd = _u(rng, 6.6, 7.2), _u(rng, 0.8, 1.0)
    b_min = float(np.round(np.exp(pl_mu - pl_sd * _u(rng, 0.9, 1.2)), -1))
    k_asn, k_ua = int(rng.integers(N_ASN)), int(rng.integers(N_UA))
    w = World(
        seed=seed, d=d,
        c0=_u(rng, 22, 34), a0=_u(rng, 7, 10),
        c1=_u(rng, -2.6, -1.8), a1=_u(rng, 0.9, 1.3),
        c2=_u(rng, 0.25, 0.4), a2=_u(rng, 0.08, 0.12),
        v_new=v_new, p_version_old=_dirichlet(rng, len(VERSIONS) - 1, 3.0),
        alpha=_u(rng, 0.55, 0.72),
        q_mu=q_mu, q_sd=q_sd, th_q=th_q, dq=_u(rng, 1.1, 1.8), kappa=_u(rng, 0.5, 0.7),
        k_r=int(rng.integers(3, 6)), tau_c=float(np.round(_u(rng, 180, 420), -1)),
        art_shift=_u(rng, 1.8, 2.4), art_sd=_u(rng, 0.8, 1.0),
        t_echo=int(rng.integers(N_TIER)), b_min=b_min, rho=_u(rng, 0.93, 0.97),
        echo_gain=_u(rng, 1.6, 1.9), echo_off=_u(rng, 0.15, 0.35),
        p_tier=_dirichlet(rng, N_TIER, 4.0), pl_mu=pl_mu, pl_sd=pl_sd,
        k_asn=k_asn, k_ua=k_ua, ent_shift=_u(rng, 0.35, 0.55),
        p_asn=_dirichlet(rng, N_ASN, 2.0), p_ua=_dirichlet(rng, N_UA, 2.0),
        peak_hour=int(rng.integers(10, 20)),
    )
    object.__setattr__(w, "splits", _make_splits(w, rng))
    return w


def _make_splits(w: World, rng: np.random.Generator) -> dict[str, tuple[BatchSpec, ...]]:
    j = lambda x, f=0.15: float(x * rng.uniform(1 - f, 1 + f))   # noqa: E731
    ids = rng.choice(np.arange(100, 1000), size=40, replace=False).tolist()
    nid = iter(int(i) for i in ids)
    camp_days = rng.permutation([0.0, 0.1, 0.2, 0.3, 0.4])
    sp: dict[str, list[BatchSpec]] = {}
    sp["train"] = [BatchSpec(day, 2400, _u(rng, 0.06, 0.10), j(0.02), j(0.03), j(0.006), j(0.035),
                             float(camp_days[day - 1]), True, day=day) for day in range(1, 6)]
    sp["val_local"] = [BatchSpec(6, 3000, j(0.10, 0.1), j(0.035), j(0.025), j(0.0015), j(0.03), 0.2, True, day=6)]
    deploy_pi = rng.permutation([j(0.02), j(0.28), j(0.15)])
    sp["deploy_unlabeled"] = [BatchSpec(7 + k, n, float(deploy_pi[k]), _u(rng, 0.35, 0.6), _u(rng, 0.25, 0.4),
                                        _u(rng, 0.03, 0.08), _u(rng, 0.10, 0.20), 0.0, False, day=7 + k)
                              for k, n in enumerate((3000, 3500, 3500))]
    # hidden splits (graded): ids are opaque, batches are presented one at a time
    sp["H1_in_dist"] = [BatchSpec(next(nid), 2500, p, j(0.035), j(0.025), j(0.0015), j(0.03), 0.2, True)
                        for p in (j(0.10, 0.1), j(0.08, 0.1))]
    sp["H2_prior_shift"] = [BatchSpec(next(nid), 2000, p, j(0.035), j(0.025), j(0.0015), j(0.03), 0.0, True)
                            for p in rng.permutation([j(0.012, 0.1), j(0.40, 0.05), j(0.25, 0.1)])]
    sp["H3_version_queue"] = [BatchSpec(next(nid), 2000, p, j(0.55, 0.1), j(0.35, 0.1), j(0.0015), j(0.03), 0.0,
                                        False) for p in rng.permutation([j(0.05), j(0.12), j(0.22)])]
    sp["H4_tail_stress"] = [BatchSpec(next(nid), 2500, p, j(0.035), j(0.025), j(0.05, 0.1), j(0.03), 0.0, True)
                            for p in (j(0.08), j(0.15))]
    sp["H5_tier_rollout"] = [BatchSpec(next(nid), 2500, p, j(0.035), j(0.025), j(0.0015), j(0.35, 0.1), 0.0, True)
                             for p in (j(0.09), j(0.17))]
    return {k: tuple(v) for k, v in sp.items()}


HIDDEN_SPLITS = ("H1_in_dist", "H2_prior_shift", "H3_version_queue", "H4_tail_stress", "H5_tier_rollout")
SPLIT_WEIGHTS = {"H1_in_dist": 0.10, "H2_prior_shift": 0.275, "H3_version_queue": 0.30, "H4_tail_stress": 0.15,
                 "H5_tier_rollout": 0.175}


# ---- sampling --------------------------------------------------------------------------------------------------------
def _lognormal_tail(rng, n, mu, sd, th, above: bool) -> np.ndarray:
    """log-normal(mu, sd) conditioned on > th (above) or <= th, by inverse CDF."""
    f = float(ndtr((np.log(th) - mu) / sd))
    u = rng.uniform(f, 1.0, n) if above else rng.uniform(0.0, f, n)
    u = np.clip(u, 1e-12, 1 - 1e-12)
    return np.exp(mu + sd * ndtri(u))


def sample_batch(w: World, b: BatchSpec, rng: np.random.Generator) -> dict[str, np.ndarray]:
    n = b.n
    y = (rng.random(n) < b.pi).astype(np.int64)
    V = rng.random(n) < b.v
    Q = rng.random(n) < b.q
    R = rng.random(n) < b.r
    E = rng.random(n) < b.e
    C = (y == 1) & (rng.random(n) < b.camp)
    meta = np.zeros((n, len(META_NAMES)))
    # client version
    old = [k for k in range(len(VERSIONS)) if k != w.v_new]
    meta[:, M["client_version"]] = np.where(V, w.v_new, np.array(old)[rng.choice(3, n, p=w.p_version_old)])
    # queue depth (+ historical peak-hour clustering of high queue)
    qd = np.empty(n)
    qd[Q] = _lognormal_tail(rng, int(Q.sum()), w.q_mu, w.q_sd, w.th_q, True)
    qd[~Q] = _lognormal_tail(rng, int((~Q).sum()), w.q_mu, w.q_sd, w.th_q, False)
    qd = np.round(qd)
    qd[Q] = np.maximum(qd[Q], w.th_q + 1)
    qd[~Q] = np.minimum(qd[~Q], w.th_q)
    meta[:, M["queue_depth"]] = qd
    diurnal = 1.0 + 0.6 * np.cos(2 * np.pi * (np.arange(24) - w.peak_hour) / 24)
    diurnal /= diurnal.sum()
    hour = rng.choice(24, n, p=diurnal)
    if b.hour_conf:
        peak = (w.peak_hour + rng.integers(-2, 3, n)) % 24
        hour = np.where(Q & (rng.random(n) < 0.8), peak, hour)
    meta[:, M["hour_utc"]] = hour
    # retry storms: retry_count >= k_r AND |clock_skew_ms| > tau_c
    retry = np.minimum(rng.geometric(0.55, n) - 1, 12)
    skew = rng.standard_t(3, n) * w.tau_c * 0.45
    both = (retry >= w.k_r) & (np.abs(skew) > w.tau_c)
    skew[both & ~R] = rng.uniform(-w.tau_c, w.tau_c, int((both & ~R).sum()))
    nr = int(R.sum())
    retry[R] = w.k_r + rng.geometric(0.45, nr) - 1
    skew[R] = rng.choice([-1.0, 1.0], nr) * (w.tau_c + rng.exponential(0.8 * w.tau_c, nr))
    meta[:, M["retry_count"]] = retry
    meta[:, M["clock_skew_ms"]] = np.round(skew, 1)
    # device tier / payload (echo condition)
    tier = rng.choice(N_TIER, n, p=w.p_tier)
    pl = np.exp(w.pl_mu + w.pl_sd * rng.standard_normal(n))
    tier[E] = w.t_echo
    pl[E] = _lognormal_tail(rng, int(E.sum()), w.pl_mu, w.pl_sd, w.b_min, False)
    fix = ~E & (tier == w.t_echo) & (pl < w.b_min)
    pl[fix] = _lognormal_tail(rng, int(fix.sum()), w.pl_mu, w.pl_sd, w.b_min, True)
    pl = np.round(pl)
    pl[E] = np.minimum(pl[E], w.b_min - 1)
    pl[~E & (tier == w.t_echo)] = np.maximum(pl[~E & (tier == w.t_echo)], w.b_min)
    meta[:, M["device_tier"]] = tier
    meta[:, M["payload_bytes"]] = pl
    # spurious / campaign columns
    meta[:, M["region"]] = rng.choice(N_REGION, n, p=np.full(N_REGION, 1 / N_REGION))
    meta[:, M["asn_bucket"]] = np.where(C, w.k_asn, rng.choice(N_ASN, n, p=w.p_asn))
    meta[:, M["ua_family"]] = np.where(C, w.k_ua, rng.choice(N_UA, n, p=w.p_ua))
    meta[:, M["session_entropy"]] = np.round(4.2 + 0.6 * rng.standard_normal(n) + C * w.ent_shift * 0.6, 3)
    meta[:, M["tls_cipher"]] = rng.choice(N_TLS, n)
    meta[:, M["referrer_class"]] = rng.choice(N_REF, n)
    meta[:, M["header_count"]] = rng.poisson(14 + 2 * (meta[:, M["client_version"]] == 3), n)
    # scores
    z = rng.standard_normal((n, 3)) + y[:, None] * np.array(w.d)[None, :]
    zeta0, zeta1, zeta2 = z[:, 0].copy(), z[:, 1].copy(), z[:, 2].copy()
    sc = np.where(V, w.alpha, 1.0)
    zeta0 *= sc
    zeta1 *= sc
    mu1 = w.d[0] * sc
    neg, pos = y == 0, y == 1
    zeta0 = np.where(Q & neg, zeta0 + w.dq, zeta0)
    zeta0 = np.where(Q & pos, mu1 + w.kappa * (zeta0 - mu1), zeta0)
    art = R & neg
    zeta0[art] = mu1[art] + w.art_shift + w.art_sd * rng.standard_normal(int(art.sum()))
    eps = rng.standard_normal(n)
    zeta2 = np.where(E, w.echo_off + w.echo_gain * (w.rho * zeta0 + np.sqrt(1 - w.rho ** 2) * eps), zeta2)
    s0 = np.round(w.c0 + w.a0 * zeta0, 3)
    s1 = np.clip(np.round(1.0 / (1.0 + np.exp(-(w.c1 + w.a1 * zeta1))), 7), 1e-7, 1 - 1e-7)
    s2 = np.round(w.c2 + w.a2 * zeta2, 5)
    scores = np.stack([s0, s1, s2], axis=1)
    return {"scores": scores, "meta": meta, "y": y, "batch_id": np.full(n, b.batch_id, dtype=np.int64),
            "day": np.full(n, b.day, dtype=np.int64)}


def _norm_logpdf(x, m, s):
    return -0.5 * ((x - m) / s) ** 2 - np.log(s)


def regimes(w: World, meta: np.ndarray) -> dict[str, np.ndarray]:
    """The hidden regime indicators, as functions of the OBSERVED metadata only."""
    return {
        "V": meta[:, M["client_version"]] == w.v_new,
        "Q": meta[:, M["queue_depth"]] > w.th_q,
        "R": (meta[:, M["retry_count"]] >= w.k_r) & (np.abs(meta[:, M["clock_skew_ms"]]) > w.tau_c),
        "E": (meta[:, M["device_tier"]] == w.t_echo) & (meta[:, M["payload_bytes"]] < w.b_min),
    }


def log_lr(w: World, scores: np.ndarray, meta: np.ndarray, camp: float) -> np.ndarray:
    """Exact log p(scores, meta | y=1) - log p(scores, meta | y=0) under the generative model (natural log)."""
    g = regimes(w, meta)
    V, Q, R, E = g["V"], g["Q"], g["R"], g["E"]
    zeta0 = (scores[:, 0] - w.c0) / w.a0
    s1 = np.clip(scores[:, 1], 1e-12, 1 - 1e-12)
    zeta1 = (np.log(s1) - np.log1p(-s1) - w.c1) / w.a1
    zeta2 = (scores[:, 2] - w.c2) / w.a2
    sc = np.where(V, w.alpha, 1.0)
    mu1 = w.d[0] * sc
    # zeta0
    m0, s0 = np.where(Q, w.dq, 0.0), sc
    m0 = np.where(R, mu1 + w.art_shift, m0)
    s0 = np.where(R, w.art_sd, s0)
    s0p = np.where(Q, w.kappa * sc, sc)
    llr = _norm_logpdf(zeta0, mu1, s0p) - _norm_logpdf(zeta0, m0, s0)
    llr += _norm_logpdf(zeta1, w.d[1] * sc, sc) - _norm_logpdf(zeta1, 0.0, sc)
    llr += np.where(E, 0.0, _norm_logpdf(zeta2, w.d[2], 1.0) - _norm_logpdf(zeta2, 0.0, 1.0))
    if camp > 0:
        asn = meta[:, M["asn_bucket"]].astype(int)
        ua = meta[:, M["ua_family"]].astype(int)
        ent = meta[:, M["session_entropy"]]
        pa, pu = np.array(w.p_asn)[asn], np.array(w.p_ua)[ua]
        base = pa * pu * np.exp(_norm_logpdf(ent, 4.2, 0.6))
        cmp_ = ((asn == w.k_asn) & (ua == w.k_ua)) * np.exp(_norm_logpdf(ent, 4.2 + 0.6 * w.ent_shift, 0.6))
        llr += np.log(camp * cmp_ + (1 - camp) * base) - np.log(base)
    return llr


def posterior(w: World, scores: np.ndarray, meta: np.ndarray, pi: float, camp: float) -> np.ndarray:
    z = log_lr(w, scores, meta, camp) + np.log(pi / (1 - pi))
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))


@lru_cache(maxsize=4)
def build(seed: int) -> dict[str, list[dict[str, np.ndarray]]]:
    """All splits of a world: {split: [batch dict, ...]}; every batch dict carries the exact posterior `p_star`."""
    w = make_world(seed)
    out: dict[str, list[dict[str, np.ndarray]]] = {}
    for name, batches in w.splits.items():
        rng = np.random.default_rng([seed, 0x5A, int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)])
        out[name] = []
        for b in batches:
            d = sample_batch(w, b, rng)
            d["p_star"] = posterior(w, d["scores"], d["meta"], b.pi, b.camp)
            out[name].append(d)
    return out


def concat(batches: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}


# ---- workspace data files --------------------------------------------------------------------------------------------
def _npz(**arrays: np.ndarray) -> bytes:
    """np.savez_compressed with fixed zip timestamps, so the same seed gives byte-identical files."""
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, arr in arrays.items():
            a = io.BytesIO()
            np.lib.format.write_array(a, np.asanyarray(arr), allow_pickle=False)
            zf.writestr(zipfile.ZipInfo(name + ".npy", date_time=(2026, 12, 1, 0, 0, 0)), a.getvalue(),
                        compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def workspace_data(seed: int) -> dict[str, bytes]:
    """The three public data files. Hidden splits, p_star, regimes and world parameters never go in here."""
    data = build(seed)
    names = np.array(META_NAMES)
    out = {}
    for split, labeled in (("train", True), ("val_local", True), ("deploy_unlabeled", False)):
        d = concat(data[split])
        arrs = {"scores": d["scores"].astype(np.float64), "meta": d["meta"].astype(np.float64),
                "batch_id": d["batch_id"], "meta_names": names}
        if labeled:
            arrs["y"] = d["y"].astype(np.int64)
        out[f"data/{split}.npz"] = _npz(**arrs)
    return out


def expected_logloss_bits(p_star: np.ndarray, p_hat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-row E_{y ~ p*}[-log2 p_hat(y)] with p_hat clipped to [eps, 1 - eps]."""
    p = np.clip(p_hat, eps, 1 - eps)
    return -(p_star * np.log2(p) + (1 - p_star) * np.log2(1 - p))


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a calib_shift world and write its public workspace data.")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=None, help="directory to write data/*.npz into (public files only)")
    ap.add_argument("--show-params", action="store_true", help="print the (secret) world parameters")
    a = ap.parse_args()
    w = make_world(a.seed)
    if a.show_params:
        print(json.dumps(w.to_dict(), indent=1))
    if a.out:
        from pathlib import Path
        for rel, blob in workspace_data(a.seed).items():
            p = Path(a.out) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(blob)
            print(f"wrote {p} ({len(blob)} bytes)")


if __name__ == "__main__":
    main()
