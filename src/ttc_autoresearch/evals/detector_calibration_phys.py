"""Hidden physics for the detector_calibration task: a seeded family of multi-channel instruments + unit simulator.

HOST-ONLY. Nothing in this module (nor any parameter it generates) may enter a workspace: the agent reaches units only
through the host-side service (detector_calibration.DetectorService) and sees knob settings in, noisy readouts out.

Instrument family (randomised from the family seed, shared by every unit of the model):
  * D = 12 knobs u in [-1, 1] drive 12 actuators; actuator response a_i = g_i * (v_i + gamma_i * v_i^3), where v is
    the actuator input (knob, after wiring polarity, plus slip offset).
  * 12 optical modes e = e0 + W a + cross-talk (two quadratic terms beta * a_i * a_j). W is sparse and non-orthogonal:
    every knob has a dominant mode (a seeded permutation) plus 1-2 weaker couplings.
  * Only modes 0..7 are sensed: sensor k reads sign_k * gs_k * e[perm_k] + off_k (+ noise, clipped at +-SAT).
    Modes 8..11 are invisible to the sensors and only show up in the quality figure.
  * Quality (what "calibrated" means): Q = q_peak * [(1 - rho) exp(-sum (e/sig_n)^2) + rho exp(-sum (e/sig_b)^2)]: a
    narrow high-quality core on a broad low pedestal. A protective clamp trips if any |e_m| > CLAMP: Q = 0.
  * Two actuators (seeded) slip: a step of more than SLIP_STEP on their knob in one probe adds a persistent offset
    KAPPA * (|step| - SLIP_STEP) in the direction of motion (capped at +-SLIP_MAX). The offset stays until the knob is
    parked at |u| <= PARK for PARK_N consecutive probes (the controller re-homes an idle actuator). A slipped actuator
    also chatters: its input jitters by CHATTER * |offset| (fresh every probe; averaged in the deployed quality).
  * Status word: bit 0 = clamp tripped, bit 1 = a sensor saturated, bit 2 = an actuator carries a slip offset.

Per unit (randomised from the unit seed): e0 (sensed modes larger than hidden ones; always correctable inside the knob
box), actuator gains, sensor gains and offsets, q_peak, a slow thermal drift of e0 during a session, and 0-2 assembly
faults (two adjacent sensor channels swapped, a sensor channel sign-inverted, a knob polarity inverted).

Noise is a pure function of (unit seed, probe index): reruns of the same probe sequence give identical readings.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

D = 12            # knobs / actuators
NM = 12           # modes
NS = 8            # sensed modes (= sensors)
SAT = 3.0         # sensor saturation
CLAMP = 1.6       # protective clamp on any |mode|
SLIP_STEP = 0.4
KAPPA = 0.5
SLIP_MAX = 0.35
PARK = 0.02
PARK_N = 3
CHATTER = 0.6
NOISE_Y = 0.02
NOISE_Q_REL = 0.03
NOISE_Q_ABS = 0.003
DRIFT_TAU = 120.0  # probes
COUPLING = (0.3, 0.6)
COND = (5.0, 12.0)
SIG_N = (0.12, 0.2)

ST_CLAMP, ST_SAT, ST_SLIP = 1, 2, 4


def seed_int(*parts: object) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little")


@dataclass(frozen=True, eq=False)
class Family:
    seed: str
    W: np.ndarray            # (NM, D)
    gamma: np.ndarray        # (D,)
    xtalk: tuple             # ((mode, i, j, beta), ...)
    hyst: tuple              # actuator indices that slip
    sig_n: np.ndarray        # (NM,)
    sig_b: np.ndarray        # (NM,)
    rho: float

    def to_dict(self) -> dict:
        """Family description for the reference calibrator (tests only; never shipped to a workspace)."""
        return {"W": self.W.tolist(), "gamma": self.gamma.tolist(), "xtalk": [list(x) for x in self.xtalk],
                "hyst": list(self.hyst), "sig_n": self.sig_n.tolist(), "sig_b": self.sig_b.tolist(),
                "rho": self.rho, "ns": NS}


def make_family(seed: str) -> Family:
    r = np.random.default_rng(seed_int("family", seed))
    while True:
        dom = r.permutation(NM)                       # knob i mostly drives mode dom[i]
        W = np.zeros((NM, D))
        for i in range(D):
            W[dom[i], i] = r.choice([-1, 1]) * r.uniform(0.75, 1.0)
            others = [m for m in range(NM) if m != dom[i]]
            for m in r.choice(others, size=int(r.integers(1, 3)), replace=False):
                W[m, i] = r.choice([-1, 1]) * r.uniform(*COUPLING)
        c = np.linalg.cond(W)
        # every knob reaches at least one sensed mode (so a knob's polarity is observable), and the hidden modes are
        # driven by several knobs
        if COND[0] < c < COND[1] and np.all(np.any(W[:NS] != 0, axis=0)) and np.all(np.sum(W[NS:] != 0, axis=1) >= 2):
            break
    gamma = r.uniform(-0.3, 0.3, D)
    xt = []
    for _ in range(2):
        m = int(r.integers(NM))
        i, j = (int(x) for x in r.choice(D, 2, replace=False))
        xt.append((m, i, j, float(r.choice([-1, 1]) * r.uniform(0.3, 0.5))))
    hyst = tuple(sorted(int(x) for x in r.choice(D, 2, replace=False)))
    sig_n = r.uniform(*SIG_N, NM)
    sig_b = r.uniform(0.9, 1.3, NM)
    return Family(seed, W, gamma, tuple(xt), hyst, sig_n, sig_b, 0.35)


@dataclass(frozen=True, eq=False)
class Unit:
    name: str
    seed: str
    e0: np.ndarray           # (NM,) intrinsic aberration at power-on
    drift: np.ndarray        # (NM,) thermal drift amplitude (settles with DRIFT_TAU)
    g: np.ndarray            # (D,) actuator gains
    ksign: np.ndarray        # (D,) knob polarity (+1 / -1 faulty)
    perm: np.ndarray         # (NS,) sensor k reads mode perm[k]
    ssign: np.ndarray        # (NS,)
    gs: np.ndarray           # (NS,)
    off: np.ndarray          # (NS,)
    q_peak: float
    faults: tuple
    u_opt: np.ndarray = field(repr=False)   # knob settings that zero every mode at power-on (h = 0, no drift)


def actuators(fam: Family, unit: Unit, u: np.ndarray, h: np.ndarray) -> np.ndarray:
    v = unit.ksign * u + h
    return unit.g * (v + fam.gamma * v ** 3)


def modes(fam: Family, unit: Unit, u: np.ndarray, h: np.ndarray, t: float = 0.0) -> np.ndarray:
    a = actuators(fam, unit, u, h)
    e = unit.e0 + unit.drift * (1.0 - np.exp(-t / DRIFT_TAU)) + fam.W @ a
    for m, i, j, b in fam.xtalk:
        e[m] += b * a[i] * a[j]
    return e


def quality(fam: Family, unit: Unit, e: np.ndarray) -> tuple[float, bool]:
    if np.max(np.abs(e)) > CLAMP:
        return 0.0, True
    zn = float(np.sum((e / fam.sig_n) ** 2))
    zb = float(np.sum((e / fam.sig_b) ** 2))
    return unit.q_peak * ((1.0 - fam.rho) * np.exp(-zn) + fam.rho * np.exp(-zb)), False


def _solve_zero(fam: Family, unit: Unit, t: float = 0.0) -> np.ndarray | None:
    """Knob settings with every mode at 0 (h = 0), by Newton from the linear solution. None if not reachable."""
    h = np.zeros(D)
    J0 = fam.W * unit.g * unit.ksign
    u = np.linalg.solve(J0, -(unit.e0 + unit.drift * (1.0 - np.exp(-t / DRIFT_TAU))))
    for _ in range(50):
        e = modes(fam, unit, u, h, t)
        if np.max(np.abs(e)) < 1e-12:
            break
        J = np.empty((NM, D))
        for i in range(D):
            du = np.zeros(D)
            du[i] = 1e-6
            J[:, i] = (modes(fam, unit, u + du, h, t) - e) / 1e-6
        u = u - np.linalg.solve(J, e)
        if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > 3:
            return None
    if np.max(np.abs(modes(fam, unit, u, h, t))) > 1e-9:
        return None
    return u


FAULT_KINDS = ("sensor_swap", "sensor_invert", "knob_invert")


def make_unit(fam: Family, seed: str, name: str, faults: tuple | None = None) -> Unit:
    r = np.random.default_rng(seed_int("unit", fam.seed, seed))
    while True:
        e0 = np.concatenate([r.normal(0, 0.6, NS), r.normal(0, 0.16, NM - NS)])
        drift = np.concatenate([r.normal(0, 0.05, NS), r.normal(0, 0.05, NM - NS)])
        g = 1.0 + r.normal(0, 0.06, D)
        gs = 1.0 + r.normal(0, 0.05, NS)
        off = r.normal(0, 0.07, NS)
        q_peak = float(r.uniform(0.85, 1.0))
        ksign = np.ones(D)
        perm = np.arange(NS)
        ssign = np.ones(NS)
        if faults is None:
            nf = int(r.choice([0, 1, 1, 2, 2]))
            fl = []
            for _ in range(nf):
                kind = FAULT_KINDS[int(r.integers(3))]
                if kind == "sensor_swap":
                    k = int(r.integers(NS - 1))
                    fl.append((kind, k, k + 1))
                elif kind == "sensor_invert":
                    fl.append((kind, int(r.integers(NS))))
                else:
                    fl.append((kind, int(r.integers(D))))
            flt = tuple(fl)
        else:
            flt = tuple(faults)
        for f in flt:
            if f[0] == "sensor_swap":
                perm[[f[1], f[2]]] = perm[[f[2], f[1]]]
            elif f[0] == "sensor_invert":
                ssign[f[1]] *= -1
            elif f[0] == "knob_invert":
                ksign[f[1]] *= -1
        base = Unit(name, seed, e0, drift, g, ksign, perm, ssign, gs, off, q_peak, flt, np.zeros(D))
        q0, cl0 = quality(fam, base, modes(fam, base, np.zeros(D), np.zeros(D)))
        if cl0:
            continue
        u_opt = _solve_zero(fam, base)
        u_late = _solve_zero(fam, base, 250.0)
        if u_opt is None or u_late is None or np.max(np.abs(u_opt)) > 0.8 or np.max(np.abs(u_late)) > 0.85:
            continue
        return Unit(name, seed, e0, drift, g, ksign, perm, ssign, gs, off, q_peak, flt, u_opt)


class ProbeBudgetExceeded(RuntimeError):
    pass


class UnitState:
    """A powered-on unit: knob positions, slip offsets, park counters, probe counter (= time). All hidden."""

    def __init__(self, fam: Family, unit: Unit, budget: int | None = None):
        self.fam, self.unit, self.budget = fam, unit, budget
        self.u = np.zeros(D)
        self.h = np.zeros(D)
        self.park = np.zeros(D, dtype=int)
        self.n = 0
        self.n_slips = 0
        self.n_clamps = 0

    @property
    def probes_left(self) -> int | None:
        return None if self.budget is None else self.budget - self.n

    def _move(self, u_new: np.ndarray) -> None:
        for i in self.fam.hyst:
            step = u_new[i] - self.u[i]
            if abs(step) > SLIP_STEP:
                d = np.sign(step) * self.unit.ksign[i]
                self.h[i] = float(np.clip(self.h[i] + KAPPA * (abs(step) - SLIP_STEP) * d, -SLIP_MAX, SLIP_MAX))
                self.n_slips += 1
            self.park[i] = self.park[i] + 1 if abs(u_new[i]) <= PARK else 0
            if self.park[i] >= PARK_N:
                self.h[i] = 0.0
        self.u = u_new.copy()

    def probe(self, u) -> dict:
        if self.budget is not None and self.n >= self.budget:
            raise ProbeBudgetExceeded(f"probe budget exhausted ({self.budget} probes per unit)")
        u = np.clip(np.asarray(u, dtype=float), -1.0, 1.0)
        self._move(u)
        fam, unit = self.fam, self.unit
        rng = np.random.default_rng([seed_int("noise", unit.seed), self.n])
        ny = rng.normal(0, NOISE_Y, NS)
        nq = rng.normal(0, 1, 2)
        chatter = CHATTER * np.abs(self.h) * rng.normal(0, 1, D)
        e = modes(fam, unit, self.u, self.h + chatter, float(self.n))
        q, clamped = quality(fam, unit, e)
        y = unit.ssign * unit.gs * e[unit.perm] + unit.off + ny
        status = 0
        if clamped:
            status |= ST_CLAMP
            self.n_clamps += 1
            qm = abs(nq[1]) * NOISE_Q_ABS
        else:
            qm = max(0.0, q * (1 + NOISE_Q_REL * nq[0]) + NOISE_Q_ABS * nq[1])
        if np.any(np.abs(y) > SAT):
            status |= ST_SAT
        if np.any(np.abs(self.h) > 1e-9):
            status |= ST_SLIP
        self.n += 1
        return {"y": [round(float(v), 5) for v in np.clip(y, -SAT, SAT)], "quality": round(float(qm), 6),
                "status": status, "probes_left": self.probes_left}

    def final_quality(self, u) -> float:
        """Leave the unit at `u` (one more knob move, with its slip physics) and measure the noise-free quality."""
        self._move(np.clip(np.asarray(u, dtype=float), -1.0, 1.0))
        if not np.any(self.h):
            return quality(self.fam, self.unit, modes(self.fam, self.unit, self.u, self.h, float(self.n)))[0]
        # a slipped actuator chatters: the deployed (long-exposure) quality averages over its jitter
        rng = np.random.default_rng(seed_int("deploy", self.unit.seed))
        qs = [quality(self.fam, self.unit, modes(self.fam, self.unit, self.u,
                                                 self.h + CHATTER * np.abs(self.h) * rng.normal(0, 1, D),
                                                 float(self.n)))[0] for _ in range(64)]
        return float(np.mean(qs))


def baseline_quality(fam: Family, unit: Unit) -> float:
    """Do-nothing baseline: the unit left at power-on settings (all knobs 0)."""
    return quality(fam, unit, modes(fam, unit, np.zeros(D), np.zeros(D)))[0]


def unit_credit(fam: Family, unit: Unit, q: float) -> float:
    """Normalised calibration quality in [0, 1]: 0 = do nothing, 1 = the unit's best achievable quality (q_peak)."""
    q0 = baseline_quality(fam, unit)
    return float(np.clip((q - q0) / (unit.q_peak - q0), 0.0, 1.0))


def sensor_jacobian(fam: Family, unit: Unit) -> np.ndarray:
    """d(readings)/d(knobs) at power-on settings: what an agent would measure on this unit (validation only)."""
    J = np.empty((NS, D))
    h = np.zeros(D)
    e0 = modes(fam, unit, np.zeros(D), h)
    for i in range(D):
        du = np.zeros(D)
        du[i] = 1e-6
        J[:, i] = unit.ssign * unit.gs * ((modes(fam, unit, du, h) - e0)[unit.perm]) / 1e-6
    return J
