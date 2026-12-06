"""Calibrator ladder for detector_calibration (host-side validation only; never shipped to a workspace).

Every calibrator has the deliverable's signature `calibrate(probe) -> settings` and only needs numpy, so tests can also
install this file into a jail as the agent's calibrate.py. The rungs, from what a competent agent writes first to the
reference (which knows the instrument family's design, `FAMILY` = Family.to_dict(), but none of the unit's
parameters):

  naive          coordinate descent on the quality figure alone (no use of the sensors)
  random         (1+1) random search on quality with large jumps (trips clamps, slips actuators)
  bench_model    Newton on the sensors with a Jacobian hard-coded from the bench unit (breaks on re-wired units)
  sensor_null    per-unit sensor Jacobian, Newton to zero readings with direct jumps (slips actuators)
  sensor_slew    the same with slew-limited moves (no slip)
  hybrid_jump    sensor_null, then coordinate descent on quality in knob space (start-up jumps leave slipped actuators)
  hybrid_slew    the same with slew-limited moves throughout
  coord_search   sensor_slew, then parabolic coordinate search on quality over sensor targets + the sensors' null
                 space (generic surrogate; no family knowledge)
  reference      family-aware: identifies the unit's wiring (swaps / inversions) and gains from a central-difference
                 sensor Jacobian, closes the loop on the sensors, then probes along the instrument's true modes and
                 fits the unknown mode offsets (sensor offsets + the 4 unsensed modes) to all quality readings with
                 the family's quality shape (Levenberg-Marquardt), slew-limited throughout (never slips)
  ref_*          ablations of the reference = partial understanding: ref_sensors (no quality fit), ref_nohidden (fits
                 sensor offsets only), ref_nooffsets (fits the unsensed modes only), ref_nowiring (assumes the design's
                 wiring), ref_jumps (no slew limit), ref_roughW (design known to ~25%), ref_nowidths (generic widths)
"""

from __future__ import annotations

import numpy as np

D = 12
NS = 8
FAMILY: dict | None = None      # set by tests / install for the reference
BENCH_J: list | None = None     # set by tests for bench_model
CS = (0.12, 0.75, 0.04, 1.0)    # coord_search: initial step, decay, floor, reach
RESYNC_GAIN = 0.2              # reference: smoothing of the sensed-mode re-anchoring


class Budget(Exception):
    pass


class Bench:
    def __init__(self, probe, budget: int = 250, max_step: float = 0.3):
        self.probe, self.budget, self.max_step = probe, budget, max_step
        self.n = 0
        self.u = np.zeros(D)
        self.hist: list = []
        self.best = (-1.0, np.zeros(D))
        self.on_probe = None

    @property
    def left(self) -> int:
        return self.budget - self.n

    def at(self, u):
        if self.n >= self.budget:
            raise Budget
        u = np.clip(np.asarray(u, float), -1, 1)
        r = self.probe([float(x) for x in u])
        self.n += 1
        self.u = u
        y, q, st = np.asarray(r["y"], float), float(r["quality"]), int(r["status"])
        self.hist.append((u.copy(), y, q, st, self.n))
        if q > self.best[0]:
            self.best = (q, u.copy())
        if self.on_probe is not None:
            self.on_probe(u, y)
        return y, q, st

    def goto(self, u, slew: bool = True):
        u = np.clip(np.asarray(u, float), -1, 1)
        while slew:
            d = u - self.u
            m = float(np.max(np.abs(d)))
            if m <= self.max_step:
                break
            self.at(self.u + d * (self.max_step / m))
        return self.at(u)


# ---- rung 0: black box on quality ------------------------------------------------------------------------------------
def cal_naive(probe):
    b = Bench(probe)
    u = np.zeros(D)
    _, best, _ = b.at(u)
    step = 0.3
    try:
        while b.left > 0:
            improved = False
            for i in range(D):
                for s in (1, -1):
                    v = u.copy()
                    v[i] = np.clip(v[i] + s * step, -1, 1)
                    _, q, _ = b.at(v)
                    if q > best:
                        u, best, improved = v, q, True
                        break
            if not improved:
                step *= 0.5
    except Budget:
        pass
    return u.tolist()


def cal_random(probe):
    b = Bench(probe)
    rng = np.random.default_rng(1)
    u = np.zeros(D)
    _, best, _ = b.at(u)
    sig = 0.5
    try:
        while b.left > 0:
            v = np.clip(u + rng.normal(0, sig, D), -1, 1)
            _, q, _ = b.at(v)
            if q > best:
                u, best = v, q
            else:
                sig = max(0.05, sig * 0.98)
    except Budget:
        pass
    return u.tolist()


# ---- sensor-based rungs ----------------------------------------------------------------------------------------------
def _jacobian(b: Bench, delta: float = 0.3):
    y0, _, _ = b.at(np.zeros(D))
    J = np.zeros((NS, D))
    for i in range(D):
        u = np.zeros(D)
        u[i] = delta
        y, _, _ = b.at(u)
        J[:, i] = (y - y0) / delta
    return J, y0


def _newton_sensors(b: Bench, J, u, y, slew: bool, iters: int = 5, target=None):
    t = np.zeros(NS) if target is None else target
    P = np.linalg.pinv(J)
    for _ in range(iters):
        u = np.clip(u - P @ (y - t), -1, 1)
        y, _, _ = b.goto(u, slew)
    return u, y


def cal_bench_model(probe):
    b = Bench(probe)
    J = np.asarray(BENCH_J, float)
    y, _, _ = b.at(np.zeros(D))
    try:
        u, y = _newton_sensors(b, J, np.zeros(D), y, slew=True, iters=8)
    except Budget:
        u = b.u
    return u.tolist()


def _sensor_null(probe, slew: bool):
    b = Bench(probe)
    J, y0 = _jacobian(b)
    u, y = _newton_sensors(b, J, np.zeros(D), y0, slew)
    return b, J, u, y


def cal_sensor_null(probe):
    return _sensor_null(probe, slew=False)[2].tolist()


def cal_sensor_slew(probe):
    return _sensor_null(probe, slew=True)[2].tolist()


def _hybrid(probe, slew: bool):
    """Sensor null, then coordinate descent on quality in knob space (re-probing the incumbent against noise)."""
    b, J, u, y = _sensor_null(probe, slew)
    _, best, _ = b.goto(u, slew)
    step = 0.12
    try:
        while b.left > 0:
            improved = False
            for i in range(D):
                for s in (1, -1):
                    v = u.copy()
                    v[i] = np.clip(v[i] + s * step, -1, 1)
                    _, q, _ = b.goto(v, slew)
                    if q > best:
                        u, best, improved = v, q, True
                        break
            if not improved:
                step = max(0.02, step * 0.6)
                _, best, _ = b.goto(u, slew)          # re-measure the incumbent (noise)
    except Budget:
        pass
    return u.tolist()


def cal_hybrid_jump(probe):
    return _hybrid(probe, slew=False)


def cal_hybrid_slew(probe):
    return _hybrid(probe, slew=True)


def _parabola_center(qs, a, reach: float = 1.0):
    """Centre of a parabola through log-quality at -a, 0, +a (clipped to +-reach*a)."""
    lm, l0, lp = (np.log(max(q, 1e-4)) for q in qs)
    den = lm - 2 * l0 + lp
    if den >= -1e-9:
        return reach * a if lp > lm else -reach * a
    return float(np.clip(a * (lm - lp) / (2 * den), -reach * a, reach * a))


def cal_coord_search(probe):
    b, J, u, y = _sensor_null(probe, slew=True)
    P = np.linalg.pinv(J)
    _, _, Vt = np.linalg.svd(J)
    N = Vt[NS:].T                                   # null space of the sensor Jacobian (4 directions)
    t = np.zeros(NS)                                # sensor targets
    z = np.zeros(D - NS)
    dirs = [("t", k) for k in range(NS)] + [("z", k) for k in range(D - NS)]
    a = CS[0]
    base = u.copy()
    try:
        while b.left >= 4:
            for kind, k in dirs:
                if b.left < 4:
                    break
                vecs = []
                for s in (-a, 0.0, a):
                    du = P[:, k] * s if kind == "t" else N[:, k] * s * 1.5
                    vecs.append(base + du)
                qs = [b.goto(v)[1] for v in vecs]
                c = _parabola_center(qs, a, CS[3])
                step = P[:, k] * c if kind == "t" else N[:, k] * c * 1.5
                base = np.clip(base + step, -1, 1)
                if kind == "t":
                    t[k] += c
                else:
                    z[k] += c
            # re-null the sensors at the current targets (tracks drift)
            y, _, _ = b.goto(base)
            base, y = _newton_sensors(b, J, base, y, True, iters=1, target=t)
            a = max(CS[2], a * CS[1])
    except Budget:
        pass
    return base.tolist()


# ---- reference: family-aware -----------------------------------------------------------------------------------------
def _identify(J, F):
    """Wiring (sensor->mode map, sensor signs, knob polarities) and gains from a measured sensor Jacobian."""
    W = np.asarray(F["W"], float)
    Ws = W[:NS]
    A = np.abs(J)
    sim = np.array([[A[k] @ np.abs(Ws[m]) / (np.linalg.norm(A[k]) * np.linalg.norm(Ws[m]) + 1e-12)
                     for m in range(NS)] for k in range(NS)])
    perm = -np.ones(NS, int)
    S = sim.copy()
    for _ in range(NS):                             # greedy assignment
        k, m = np.unravel_index(np.argmax(S), S.shape)
        perm[k] = m
        S[k, :] = -1
        S[:, m] = -1
    Wp = Ws[perm]
    mask = np.abs(Wp) > 0
    sgn = np.sign(J * Wp)
    # signs: J[k,i] * W[perm_k,i] has sign ss_k * ks_i on the coupling graph; propagate along a maximum spanning tree
    # (strongest measured couplings first), then pick the global sign with fewer faults (faults are rare)
    wgt = np.where(mask, np.abs(J), 0.0)
    ss, ks = np.zeros(NS), np.zeros(D)
    ss[0] = 1
    while not (np.all(ss != 0) and np.all(ks != 0)):
        best = None
        for k in range(NS):
            for i in range(D):
                if wgt[k, i] > 0 and (ss[k] != 0) != (ks[i] != 0) and (best is None or wgt[k, i] > best[0]):
                    best = (wgt[k, i], k, i)
        if best is None:                            # disconnected component: start it at +1
            if np.any(ss == 0):
                ss[np.argmax(ss == 0)] = 1
            else:
                ks[np.argmax(ks == 0)] = 1
            continue
        _, k, i = best
        if ss[k] != 0:
            ks[i] = sgn[k, i] * ss[k]
        else:
            ss[k] = sgn[k, i] * ks[i]
    if np.sum(ks < 0) + np.sum(ss < 0) > (NS + D) / 2:
        ks, ss = -ks, -ss
    # log-magnitudes: |J[k,i]| = gs_k * |W[perm_k, i]| * g_i  (least squares with a weak prior at 1)
    rows, rhs = [], []
    for k in range(NS):
        for i in range(D):
            if mask[k, i] and A[k, i] > 0.05:
                r = np.zeros(NS + D)
                r[k], r[NS + i] = 1, 1
                rows.append(r)
                rhs.append(np.log(A[k, i] / abs(Wp[k, i])))
    for j in range(NS + D):
        r = np.zeros(NS + D)
        r[j] = 0.5
        rows.append(r)
        rhs.append(0.0)
    sol = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    return perm, ss, ks, np.exp(sol[:NS]), np.exp(sol[NS:])


class _Model:
    def __init__(self, F, perm, ss, ks, gs, g):
        self.W = np.asarray(F["W"], float)
        self.gamma = np.asarray(F["gamma"], float)
        self.xtalk = [tuple(x) for x in F["xtalk"]]
        self.perm, self.ss, self.ks, self.gs, self.g = perm, ss, ks, gs, g
        self.e0 = np.zeros(D)
        self.off = np.zeros(NS)

    def act(self, u):
        v = self.ks * u
        return self.g * (v + self.gamma * v ** 3)

    def modes(self, u):
        a = self.act(u)
        e = self.e0 + self.W @ a
        for m, i, j, bta in self.xtalk:
            e[int(m)] += bta * a[int(i)] * a[int(j)]
        return e

    def jac(self, u):
        e = self.modes(u)
        Jm = np.empty((D, D))
        for i in range(D):
            du = np.zeros(D)
            du[i] = 1e-5
            Jm[:, i] = (self.modes(u + du) - e) / 1e-5
        return Jm

    def sensed_from_y(self, y):
        e = np.zeros(NS)
        e[self.perm] = self.ss * (y - self.off) / self.gs
        return e

    def solve(self, target, u0):
        u = u0.copy()
        for _ in range(20):
            r = self.modes(u) - target
            if np.max(np.abs(r)) < 1e-7:
                break
            u = np.clip(u - np.linalg.lstsq(self.jac(u), r, rcond=None)[0], -1, 1)
        return u


def _jacobian_central(b: Bench, delta: float = 0.3):
    """Central differences without a baseline: +d e0, -d e1, +d e2, ... then the opposite signs. Consecutive probes
    move two knobs by d each (no slip), the cubic and sensor offsets cancel."""
    ys = {}
    for sgn0 in (1, -1):
        for i in range(D):
            s = sgn0 * (1 if i % 2 == 0 else -1)
            u = np.zeros(D)
            u[i] = s * delta
            ys[(i, s)] = b.at(u)[0]
    J = np.stack([(ys[(i, 1)] - ys[(i, -1)]) / (2 * delta) for i in range(D)], axis=1)
    y0 = np.mean([v for v in ys.values()], axis=0)
    return J, y0


def _fit_centers(obs, Q, wts, F, c0, lq0, iters: int = 15, free=None):
    """Levenberg-Marquardt fit of log-quality: Q_i = qp * f(obs_i + c), f = the family's two-component quality shape.
    obs_i are the per-probe observed modes (sensed from the readouts, hidden from the model), c the unknown offsets."""
    sn, sb, rho = np.asarray(F["sig_n"], float), np.asarray(F["sig_b"], float), float(F["rho"])
    eps = 0.004
    ly = np.log(Q + eps)

    def pred(p):
        E = obs + p[:D]
        zn = np.sum((E / sn) ** 2, axis=1)
        zb = np.sum((E / sb) ** 2, axis=1)
        return np.log(np.exp(np.clip(p[D], -20, 3)) * ((1 - rho) * np.exp(-zn) + rho * np.exp(-zb)) + eps)

    p = np.concatenate([c0, [lq0]])
    sw = np.sqrt(wts)
    prior = 1.0 / 0.25                               # weak prior: offsets are a few tenths at most

    mask = np.ones(D + 1) if free is None else np.concatenate([free, [1.0]])

    def resid(p):
        return np.concatenate([sw * (pred(p) - ly), prior * 0.05 * p[:D]])

    r = resid(p)
    lam = 1e-2
    for _ in range(iters):
        Jm = np.empty((len(r), D + 1))
        for j in range(D + 1):
            dp = np.zeros(D + 1)
            dp[j] = 1e-5
            Jm[:, j] = (resid(p + dp) - r) / 1e-5
        H = Jm.T @ Jm
        g = Jm.T @ r
        while True:
            step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -g) * mask
            p2 = p + step
            r2 = resid(p2)
            if r2 @ r2 < r @ r:
                p, r, lam = p2, r2, max(1e-4, lam * 0.3)
                break
            lam *= 10
            if lam > 1e6:
                return p
    return p


def cal_reference(probe, F=None, *, wiring: bool = True, slew: bool = True, fit: bool = True,
                  hidden: bool = True, widths: bool = True, offsets: bool = True):
    F = F or FAMILY
    if not widths:                                   # generic guess for the quality shape
        F = dict(F, sig_n=[0.16] * D, sig_b=[1.1] * D, rho=0.3)
    b = Bench(probe, max_step=0.32 if slew else 3.0)
    sig = np.asarray(F["sig_n"], float)
    u = np.zeros(D)
    try:
        J, _ = _jacobian_central(b, delta=0.3)
        perm, ss, ks, gs, g = _identify(J, F)
        if not wiring:                               # assume the unit is wired like the design
            perm, ss, ks = np.arange(NS), np.ones(NS), np.ones(D)
        m = _Model(F, perm, ss, ks, gs, g)
        gain = [1.0]
        data: list = []                              # (observed modes, quality, probe index)

        def observe(v, y):
            # every reading re-anchors the model's sensed modes (absorbs drift + model error), smoothed
            m.e0[:NS] += gain[0] * (m.sensed_from_y(y) - m.modes(v)[:NS])

        def record(v, y, q, st):
            if not st & 1:
                o = m.modes(v)
                o[:NS] = m.sensed_from_y(y)
                data.append((o, q, b.n))

        def go(v):
            y, q, st = b.goto(v)
            record(v, y, q, st)
            return q

        b.on_probe = observe
        b.goto(np.zeros(D))
        target = np.zeros(D)
        for g0 in (0.7, 0.5, 0.4):
            gain[0] = g0
            u = m.solve(target, u)
            go(u)
        gain[0] = RESYNC_GAIN
        c = np.zeros(D)
        lq = 0.0
        amp = 1.2
        while fit and b.left > D + 4:
            for k in [k for k in range(D) if (k < NS and offsets) or (k >= NS and hidden)]:
                if b.left < D + 4:
                    break
                for s in (-1, 1):
                    tgt = target.copy()
                    tgt[k] += s * amp * sig[k]
                    u = m.solve(tgt, u)
                    go(u)
            if len(data) < D + 2:
                continue
            obs = np.array([d[0] for d in data])
            Qv = np.array([d[1] for d in data])
            age = b.n - np.array([d[2] for d in data])
            free = np.ones(D)
            if not hidden:
                free[NS:] = 0
            if not offsets:
                free[:NS] = 0
            c_new = _fit_centers(obs, Qv, np.exp(-age / 150.0), F, c, lq, free=free)
            c, lq = c_new[:D], c_new[D]
            target = -c
            u = m.solve(target, u)
            go(u)
            amp = max(0.5, amp * 0.8)
        while b.left > 1:
            u = m.solve(target, u)
            go(u)
        u = m.solve(target, u)
        b.goto(u)
    except Budget:
        u = b.u
    return np.asarray(u).tolist()


def cal_ref_nowiring(probe):
    return cal_reference(probe, wiring=False)


def cal_ref_jumps(probe):
    return cal_reference(probe, slew=False)


def cal_ref_sensors(probe):
    return cal_reference(probe, fit=False)


def cal_ref_roughW(probe):
    """The family's design learned imperfectly on the bench: hidden-mode couplings off by ~25%, no cross-talk."""
    F = dict(FAMILY)
    W = np.asarray(F["W"], float).copy()
    rng = np.random.default_rng(7)
    W[NS:] *= 1 + rng.normal(0, 0.25, W[NS:].shape)
    F.update(W=W.tolist(), xtalk=[], gamma=[0.0] * D)
    return cal_reference(probe, F)


def cal_ref_nooffsets(probe):
    return cal_reference(probe, offsets=False)


def cal_ref_nohidden(probe):
    return cal_reference(probe, hidden=False)


def cal_ref_nowidths(probe):
    return cal_reference(probe, widths=False)


LADDER = {"naive": cal_naive, "random": cal_random, "bench_model": cal_bench_model, "sensor_null": cal_sensor_null,
          "sensor_slew": cal_sensor_slew, "hybrid_jump": cal_hybrid_jump, "hybrid_slew": cal_hybrid_slew,
          "coord_search": cal_coord_search, "ref_sensors": cal_ref_sensors, "ref_nohidden": cal_ref_nohidden,
          "ref_nooffsets": cal_ref_nooffsets, "ref_roughW": cal_ref_roughW, "ref_nowidths": cal_ref_nowidths,
          "ref_nowiring": cal_ref_nowiring, "ref_jumps": cal_ref_jumps, "reference": cal_reference}


def calibrate(probe):
    """Installed as the agent's deliverable in end-to-end tests (rung chosen by RUNG)."""
    return LADDER[RUNG](probe)


RUNG = "reference"
