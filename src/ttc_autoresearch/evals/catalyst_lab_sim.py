"""Host-only simulator for catalyst_lab: a seeded, undocumented continuous-flow catalytic reactor.

NEVER copied into a workspace. Everything here (the kinetic law, every planted constant, each lot's true poison load)
is generated from a secret seed and reaches the agent only as experiment outcomes through CatalystService.

The process (abstract, benign): feed A is converted over a fixed-bed catalyst into the target product B, which degrades
further into byproduct C; a thermal side reaction turns A into byproduct D. Product yield is B (in %), the byproduct
figure is C + D (ppm). Controls: temperature, pressure, flow (residence time), catalyst loading, solvent pH, preheat
ramp rate, agitation, quench delay, plus four controls with no effect (impeller, liner, purge, additive).

Planted structure (all constants perturbed by the seed; ranges in make_world):
  L0 (obvious)    a smooth hill in temperature / pressure / residence time / catalyst dose (consecutive A->B->C
                  kinetics, E2 > E1, plus a low-barrier pressure-promoted side reaction A->D, Langmuir catalyst
                  saturation). The standing recipe (SOP) sits 14-18 C hotter, 3-5 bar higher and 1-2 mL/min faster
                  than the nominal hill top; the historical logs (runs scattered around the SOP) map the hill well.
  L1 (cliff)      preheat ramps faster than R_crit(acid) = r0 - r1 * acid_index sinter the catalyst (rate x
                  (1 - sinter_loss), sinter_loss 0.60-0.70; r1 1.6-2.2 C/min per acid unit; the SOP ramp of 15 C/min
                  crosses the cliff for acid_index > 5-6). Visible as a 16-25 C early exotherm spike in the start-up
                  temperature trace. Slow ramps cost d0 / ramp of the feed (d0 0.25-0.35), so the best ramp sits just
                  under the cliff and depends on the lot.
  L2 (hidden var) a trace poison titrates the catalyst: c_eff = softplus(cat - kappa * S_true) (kappa 0.09-0.13 g/L per
                  ppm, S_true 0-30 ppm) and the bed only lights off above c_min (0.6-0.9 g/L). The QC sulfur assay is a
                  poor measurement (x exp(0.4 N), + 0.6 x acid_index interference, + 3 ppm noise); the QC assay curve
                  stays flat for an induction lag = lag_per_ppm * S_true (+-0.15 min), which pins S_true down.
  L3 (narrow)     B->C degradation is suppressed (depth 0.45-0.55, Lorentzian half-width 0.40-0.50 pH) inside a pH
                  window centred at 3.0-3.8 or 9.6-10.4 (seeded side) + alpha * acid_index (alpha 0.16-0.22), far from
                  the historical pH range 6.3-8.0, where the response is flat (a mild curvature around pH 7).
  L4 (regime)     mass transfer: k_obs = 1 / (1/k_rxn + 1/k_mt), k_mt ~ rpm / viscosity^(1.0-1.2): irrelevant for thin
                  feeds (1-6 cP), rate-limiting for viscous ones (15-60 cP) at the SOP agitation. Agitation above the
                  foaming onset f0 + f1 * viscosity (f0 640-760 rpm, f1 17-23 rpm/cP) throws 25-35 % of the material
                  out (yield loss, mass-balance error), so the best rpm scales with viscosity.
Dead ends: the four inert controls, quench delay (< 1 % effect), pH around 7, the sulfur assay taken at face value,
and the messy-log artefacts generated in make_history (leaky-seal runs, a pressure gauge reading 3.5 bar high,
operators with different ramp habits, missing values, duplicated rows).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

CONTROLS = ("temp_C", "pressure_bar", "flow_mL_min", "cat_g_L", "pH", "ramp_C_min", "rpm", "quench_s",
            "impeller", "liner", "purge_slpm", "additive_ppm")
BOUNDS: dict[str, tuple[float, float]] = {
    "temp_C": (120.0, 230.0), "pressure_bar": (1.0, 40.0), "flow_mL_min": (2.0, 15.0), "cat_g_L": (0.2, 10.0),
    "pH": (2.0, 12.0), "ramp_C_min": (1.0, 40.0), "rpm": (100.0, 2000.0), "quench_s": (5.0, 120.0),
    "impeller": (0.0, 2.0), "liner": (0.0, 2.0), "purge_slpm": (0.0, 5.0), "additive_ppm": (0.0, 200.0)}
INTEGER = ("impeller", "liner")
SOP = {"temp_C": 165.0, "pressure_bar": 12.0, "flow_mL_min": 3.0, "cat_g_L": 3.0, "pH": 7.0, "ramp_C_min": 15.0,
       "rpm": 450.0, "quench_s": 30.0, "impeller": 0.0, "liner": 0.0, "purge_slpm": 1.0, "additive_ppm": 0.0}
VOLUME_ML = 30.0
SOP_CAT = (1.5, 0.12)    # the SOP doses catalyst by the sulfur assay: cat = 1.5 + 0.12 * sulfur_ppm
CAT_COST = 3.0            # utility points per g/L of catalyst
OVERCAP_PTS = 2.0         # utility points lost per % of byproduct over the cap
ASSAY_T = np.arange(24) * 0.5          # standard assay: 24 samples, every 0.5 min
TRACE_N = 30
LOT_FIELDS = ("conc_M", "sulfur_ppm", "viscosity_cP", "acid_index")


def _seed_int(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "big")


def rng_for(*parts: Any) -> np.random.Generator:
    return np.random.default_rng(_seed_int(*parts))


@dataclass(frozen=True)
class World:
    seed: str
    A1: float          # A->B rate prefactor at 170 C, per min per (g/L) at saturation
    E1: float          # kJ/mol
    c_half: float      # Langmuir half-saturation of catalyst, g/L
    P_half: float      # bar
    A2: float          # B->C prefactor, per min
    E2: float
    AD: float          # A->D prefactor, per min at 10 bar
    ED: float
    kappa: float       # g/L of catalyst neutralised per ppm of poison
    lag_per_ppm: float  # assay induction lag, min per ppm
    r0: float          # sintering cliff: R_crit = r0 - r1 * acid
    r1: float
    sinter_loss: float
    c_min: float       # catalyst light-off threshold (effective g/L)
    d0: float          # preheat degradation: fraction d0 / ramp lost
    M0: float          # mass-transfer coefficient, per min at rpm 500, viscosity 5 cP
    mt_exp: float
    f0: float          # foaming onset rpm = f0 + f1 * viscosity
    f1: float
    foam_loss: float
    ph_center: float   # pH window centre at acid_index 0 (effective pH = pH - ph_alpha * acid)
    ph_width: float
    ph_depth: float
    ph_alpha: float
    ph_curv: float
    byp_scale: float   # ppm per unit fraction per M
    quench_eff: float
    sop_T: float = 165.0   # the plant's standing recipe (derived from the world in make_world)
    sop_P: float = 12.0
    sop_F: float = 3.0

    def r_crit(self, acid: float) -> float:
        return self.r0 - self.r1 * acid

    def foam_rpm(self, visc: float) -> float:
        return self.f0 + self.f1 * visc

    def ph_best(self, acid: float) -> float:
        return self.ph_center + self.ph_alpha * acid

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_world(seed: str) -> World:
    r = rng_for("world", seed)
    u = lambda a, b: float(r.uniform(a, b))  # noqa: E731
    side = r.random() < 0.5
    r1, a_c = u(1.6, 2.2), u(5.0, 6.0)      # the SOP ramp sinters lots with acid_index > a_c
    w = World(
        seed=seed,
        A1=u(0.8, 1.0), E1=u(55.0, 62.0), c_half=u(1.6, 2.4), P_half=u(4.0, 7.0),
        A2=u(0.035, 0.045), E2=u(100.0, 110.0), AD=u(0.010, 0.014), ED=u(15.0, 25.0),
        kappa=u(0.09, 0.13), lag_per_ppm=u(0.26, 0.34),
        r0=SOP["ramp_C_min"] + r1 * a_c, r1=r1, sinter_loss=u(0.60, 0.70), c_min=u(0.6, 0.9), d0=u(0.25, 0.35),
        M0=u(0.9, 1.2), mt_exp=u(1.0, 1.2), f0=u(640.0, 760.0), f1=u(17.0, 23.0), foam_loss=u(0.25, 0.35),
        ph_center=u(3.0, 3.8) if side else u(9.6, 10.4), ph_width=u(0.40, 0.50), ph_depth=u(0.45, 0.55),
        ph_alpha=u(0.16, 0.22), ph_curv=u(0.010, 0.020),
        byp_scale=u(900.0, 1100.0), quench_eff=u(0.002, 0.004),
    )
    # The standing recipe: a decent but stale point some way off the pH-7 hill top (hotter, higher pressure, shorter
    # residence), so re-tuning the obvious knobs is always worth a similar amount whatever the seed.
    T, P, F = _nominal_optimum(w)
    return replace(w, sop_T=round(T + u(14.0, 18.0)), sop_P=round(P + u(3.0, 5.0)),
                   sop_F=round(2.0 * (F + u(1.0, 2.0))) / 2.0)


def _nominal_optimum(w: World) -> tuple[float, float, float]:
    from scipy.optimize import minimize

    lot = Lot("nominal", 1.0, 10.0, 3.0, 3.0, 10.0, (), 0.0)
    base = dict(SOP, cat_g_L=w.kappa * 10.0 + 2.0, ramp_C_min=12.0)

    def f(z: np.ndarray) -> float:
        x = clip_controls(dict(base, temp_C=z[0], pressure_bar=z[1], flow_mL_min=z[2]))
        return -kinetics(w, lot, x)["yield"]
    best = min((minimize(f, np.array(z0), method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-3})
                for z0 in ((150.0, 10.0, 3.0), (175.0, 15.0, 6.0))), key=lambda r: r.fun)
    T, P, F = (float(v) for v in best.x)
    return (min(max(T, 120.0), 230.0), min(max(P, 1.0), 40.0), min(max(F, 2.0), 15.0))


@dataclass(frozen=True)
class Lot:
    name: str
    conc_M: float
    S_true: float
    viscosity_cP: float
    acid_index: float
    sulfur_ppm: float          # the (poor) assay reading
    assay_curve: tuple         # 24 floats
    cap_ppm: float = 0.0       # byproduct cap (graded lots only)

    def public(self) -> dict[str, Any]:
        """What the agent sees (never S_true)."""
        d = {"name": self.name, "conc_M": round(self.conc_M, 3), "sulfur_ppm": round(self.sulfur_ppm, 1),
             "viscosity_cP": round(self.viscosity_cP, 2), "acid_index": round(self.acid_index, 2),
             "assay_curve": [round(v, 4) for v in self.assay_curve]}
        if self.cap_ppm:
            d["byproduct_cap_ppm"] = round(self.cap_ppm, 1)
        return d


THIN, VISCOUS = (1.0, 6.0), (15.0, 60.0)


def make_lot(world: World, name: str, key: str, *, acid: tuple[float, float], p_viscous: float = 0.0,
             S: tuple[float, float] = (0.0, 30.0), conc: tuple[float, float] = (0.7, 1.3),
             cap: tuple[float, float] | None = None) -> Lot:
    r = rng_for("lot", world.seed, key)
    S_true = float(r.uniform(*S))
    visc = VISCOUS if r.random() < p_viscous else THIN
    v = float(math.exp(r.uniform(math.log(visc[0]), math.log(visc[1]))))
    a = float(r.uniform(*acid))
    c = float(r.uniform(*conc))
    s_meas = max(0.0, S_true * math.exp(0.4 * float(r.standard_normal())) + 0.6 * a + 3.0 * float(r.standard_normal()))
    lag = max(0.0, world.lag_per_ppm * S_true + 0.15 * float(r.standard_normal()))
    t = ASSAY_T
    curve = np.where(t > lag, 1.0 - np.exp(-(t - lag) / 1.1), 0.0) + 0.015 * r.standard_normal(t.size)
    capv = float(r.uniform(*cap)) if cap else 0.0
    # descriptors are stored exactly as published (the true poison load S_true is never published)
    return Lot(name, round(c, 3), S_true, round(v, 2), round(a, 2), round(s_meas, 1),
               tuple(round(float(x), 4) for x in curve), round(capv, 1))


def sop_recipe(world: World, sulfur_ppm: float) -> dict[str, float]:
    return dict(SOP, temp_C=world.sop_T, pressure_bar=world.sop_P, flow_mL_min=world.sop_F,
                cat_g_L=round(SOP_CAT[0] + SOP_CAT[1] * float(sulfur_ppm), 2))


def recipe_for(world: World, lot: Lot, x: dict[str, Any]) -> dict[str, float]:
    """The controls actually run: missing ones take the SOP value for this lot, everything is clipped."""
    return clip_controls({**sop_recipe(world, lot.sulfur_ppm), **x})


def clip_controls(x: dict[str, Any]) -> dict[str, float]:
    """Missing controls take their SOP value; values are clipped to BOUNDS. Raises ValueError on a non-number."""
    out = {}
    for k in CONTROLS:
        v = x.get(k, SOP[k])
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"control {k!r} must be a finite number")
        v = float(v)
        lo, hi = BOUNDS[k]
        v = min(hi, max(lo, v))
        if k in INTEGER:
            v = float(round(v))
        out[k] = v
    return out


def _sig(z: float) -> float:
    if z > 40:
        return 1.0
    if z < -40:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _softplus(z: float, s: float = 0.15) -> float:
    return s * math.log1p(math.exp(z / s)) if z / s < 40 else z


def _arr(E: float, T_C: float) -> float:
    return math.exp(-E / 8.314e-3 * (1.0 / (T_C + 273.15) - 1.0 / 443.15))


def kinetics(world: World, lot: Lot, x: dict[str, float]) -> dict[str, float]:
    """Noise-free process model. x must be clipped."""
    T, P, F = x["temp_C"], x["pressure_bar"], x["flow_mL_min"]
    tau = VOLUME_ML / F                                         # min
    sinter = _sig((x["ramp_C_min"] - world.r_crit(lot.acid_index)) / 0.4)
    c_eff = _softplus(x["cat_g_L"] - world.kappa * lot.S_true)
    act = (1.0 - world.sinter_loss * sinter) * _sig((c_eff - world.c_min) / 0.12)
    k_rxn = world.A1 * _arr(world.E1, T) * c_eff / (c_eff + world.c_half) * (P / (P + world.P_half)) * act
    k_mt = world.M0 * (x["rpm"] / 500.0) / (lot.viscosity_cP / 5.0) ** world.mt_exp
    k1 = 1.0 / (1.0 / max(k_rxn, 1e-12) + 1.0 / k_mt)
    pe = x["pH"] - world.ph_alpha * lot.acid_index
    dip = world.ph_depth / (1.0 + ((pe - world.ph_center) / world.ph_width) ** 2)
    phi = (1.0 + world.ph_curv * (x["pH"] - 7.0) ** 2) * (1.0 - dip)
    k2 = world.A2 * _arr(world.E2, T) * phi * (0.3 + 0.7 * c_eff / 2.5)
    kd = world.AD * _arr(world.ED, T) * (P / 10.0)
    ka = k1 + kd
    A = math.exp(-ka * tau)
    if abs(k2 - ka) < 1e-9:
        B = k1 * tau * math.exp(-ka * tau)
    else:
        B = k1 / (k2 - ka) * (math.exp(-ka * tau) - math.exp(-k2 * tau))
    D = kd / ka * (1.0 - A)
    C = max(0.0, 1.0 - A - B - D)
    pre = 1.0 - world.d0 / x["ramp_C_min"]
    foam = world.foam_loss * _sig((x["rpm"] - world.foam_rpm(lot.viscosity_cP)) / 40.0)
    q = 1.0 - world.quench_eff * abs(x["quench_s"] - 40.0) / 40.0
    keep = pre * (1.0 - foam) * q
    y = 100.0 * B * keep
    byp = world.byp_scale * lot.conc_M * (C + D) * keep
    return {"yield": y, "byproduct": byp, "A": A, "B": B, "C": C, "D": D, "tau": tau, "k1": k1, "k2": k2, "kd": kd,
            "c_eff": c_eff, "sinter": sinter, "foam": foam, "pre": pre}


def utility(world: World, lot: Lot, x: dict[str, Any]) -> float:
    xc = recipe_for(world, lot, x)
    k = kinetics(world, lot, xc)
    return utility_from(k["yield"], k["byproduct"], xc["cat_g_L"], lot.cap_ppm)


def utility_from(y: float, byp: float, cat: float, cap: float) -> float:
    u = y - CAT_COST * cat
    if cap > 0 and byp > cap:
        u -= min(y, OVERCAP_PTS * 100.0 * (byp / cap - 1.0))   # off-spec: reprocessing, at worst the batch
    return u


# ---- one experiment (what the lab returns) -----------------------------------------------------------------------------
def _b_at(k1: float, k2: float, ka: float, t: float) -> float:
    if abs(k2 - ka) < 1e-9:
        return k1 * t * math.exp(-ka * t)
    return k1 / (k2 - ka) * (math.exp(-ka * t) - math.exp(-k2 * t))


def experiment(world: World, lot: Lot, x: dict[str, Any], noise: np.random.Generator) -> dict[str, Any]:
    """Run the reactor once at controls x (clipped) on `lot`. `noise` is a generator dedicated to this run (the
    service derives it from the world seed and the run's index, so outcomes are reproducible)."""
    xc = recipe_for(world, lot, x)
    k = kinetics(world, lot, xc)
    n = noise
    y = max(0.0, k["yield"] * (1.0 + 0.01 * n.standard_normal()) + 0.7 * n.standard_normal())
    byp = max(0.0, k["byproduct"] * math.exp(0.04 * n.standard_normal()) + 2.0 * n.standard_normal())
    mb = 100.0 * k["foam"] * (1.0 + 0.1 * n.standard_normal()) + abs(0.4 * n.standard_normal())
    # start-up temperature: linear preheat ramp to the setpoint, a small light-off exotherm, and a large early
    # exotherm when the catalyst sinters
    T, R = xc["temp_C"], xc["ramp_C_min"]
    t_reach = (T - 25.0) / R
    ts = np.linspace(0.0, 1.5 * t_reach, TRACE_N)
    temp = np.minimum(25.0 + R * ts, T)
    lit = _sig((k["c_eff"] - world.c_min) / 0.12)
    w_b = max(0.5, 0.08 * t_reach)
    temp = temp + 2.5 * lit * np.exp(-0.5 * ((ts - 1.1 * t_reach) / (2 * w_b)) ** 2)
    temp = temp + k["sinter"] * (16.0 + 0.1 * (T - 150.0)) * np.exp(-0.5 * ((ts - 0.92 * t_reach) / w_b) ** 2)
    temp = temp + 0.35 * n.standard_normal(TRACE_N)
    # off-gas during the first 15 min: flat while the poison titrates the catalyst, then rises at a rate set by
    # the conversion kinetics; stays flat if the catalyst never lights off
    tg = np.arange(TRACE_N) * 0.5
    lag = world.lag_per_ppm * lot.S_true * 2.0 / max(xc["cat_g_L"], 0.3)
    gas = lit * np.where(tg > lag, 1.0 - np.exp(-(tg - lag) * (0.3 + 4.0 * k["k1"])), 0.0)
    gas = gas + 0.015 * n.standard_normal(TRACE_N)
    # product B sampled at 10 axial ports along the reactor (% of feed, before preheat/foam losses)
    ka = k["k1"] + k["kd"]
    axial = [100.0 * _b_at(k["k1"], k["k2"], ka, k["tau"] * (i + 1) / 10.0) for i in range(10)]
    axial = [max(0.0, v + 0.6 * n.standard_normal()) for v in axial]
    return {"yield_pct": round(y, 2), "byproduct_ppm": round(byp, 1), "mass_balance_err_pct": round(mb, 2),
            "temp_trace": {"t_min": [round(v, 2) for v in ts], "temp_C": [round(v, 2) for v in temp]},
            "offgas_trace": {"t_min": [round(v, 2) for v in tg], "signal": [round(v, 4) for v in gas]},
            "axial_B_pct": [round(v, 2) for v in axial]}


# ---- the historical logs (messy) ---------------------------------------------------------------------------------------
OPERATORS = {"AK": (8.0, 14.0), "BT": (11.0, 19.0), "CM": (15.0, 26.0), "DR": (9.0, 17.0)}
GAUGE_OFFSET = 3.5     # gauge "PG-2" reads this many bar high (the logged pressure is the gauge reading)


def make_history(world: World, lots: list[Lot], n_runs: int) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Unsystematic pilot campaigns around the standing recipe, with the artefacts of a real lab notebook."""
    r = rng_for("history", world.seed)
    rows: list[dict[str, Any]] = []
    temp_tr, gas_tr, ax_tr = [], [], []
    ops = list(OPERATORS)
    day = 0
    for i in range(n_runs):
        if i % 8 == 0:
            day += int(r.integers(1, 5))
        lot = lots[int(r.integers(len(lots)))]
        op = ops[int(r.integers(len(ops)))]
        gauge = "PG-2" if r.random() < 0.3 else "PG-1"
        x = {"temp_C": float(np.clip(world.sop_T + 9.0 * r.standard_normal(), 140.0, 205.0)),
             "pressure_bar": float(np.clip(world.sop_P + 3.0 * r.standard_normal(), 3.0, 25.0)),
             "flow_mL_min": float(np.clip(world.sop_F * math.exp(0.3 * r.standard_normal()), 2.0, 9.0)),
             "cat_g_L": float(np.clip(SOP_CAT[0] + SOP_CAT[1] * lot.sulfur_ppm + 0.6 * r.standard_normal(), 0.5, 8.0)),
             "pH": float(r.uniform(6.3, 8.0)), "ramp_C_min": float(r.uniform(*OPERATORS[op])),
             "rpm": float(r.uniform(350.0, 620.0)), "quench_s": float(r.uniform(18.0, 45.0)),
             "impeller": float(r.integers(0, 3)), "liner": float(r.integers(0, 3)),
             "purge_slpm": float(r.uniform(0.2, 3.0)), "additive_ppm": float(r.choice([0.0, 0.0, 25.0, 50.0, 100.0]))}
        x = {k: (round(v, 1) if k not in INTEGER else v) for k, v in x.items()}
        out = experiment(world, lot, x, rng_for("history-run", world.seed, i))
        leak = r.random() < 0.08
        if leak:   # a leaking seal: material lost before the outlet sample; the mass balance flags it
            f = float(r.uniform(0.7, 0.9))
            out["yield_pct"] = round(out["yield_pct"] * f, 2)
            out["byproduct_ppm"] = round(out["byproduct_ppm"] * f, 1)
            out["mass_balance_err_pct"] = round(out["mass_balance_err_pct"] + 100 * (1 - f) + float(r.uniform(-2, 2)), 2)
        row: dict[str, Any] = {"run_id": f"R{1000 + i}", "date": f"2026-{1 + day // 28:02d}-{1 + day % 28:02d}",
                               "operator": op, "lot": lot.name, "pressure_gauge": gauge}
        for k in CONTROLS:
            row[k] = x[k]
        row["pressure_bar"] = round(x["pressure_bar"] + (GAUGE_OFFSET if gauge == "PG-2" else 0.0)
                                    + 0.2 * float(r.standard_normal()), 1)
        if r.random() < 0.05:
            row["rpm"] = None          # not recorded
        if r.random() < 0.04:
            row["quench_s"] = None
        row.update(yield_pct=out["yield_pct"], byproduct_ppm=out["byproduct_ppm"],
                   mass_balance_err_pct=out["mass_balance_err_pct"])
        rows.append(row)
        temp_tr.append([out["temp_trace"]["t_min"], out["temp_trace"]["temp_C"]])
        gas_tr.append(out["offgas_trace"]["signal"])
        ax_tr.append(out["axial_B_pct"])
    # a few rows were entered twice
    for j in sorted(r.choice(len(rows), size=4, replace=False).tolist(), reverse=True):
        rows.insert(j + 1, dict(rows[j]))
        temp_tr.insert(j + 1, temp_tr[j])
        gas_tr.insert(j + 1, gas_tr[j])
        ax_tr.insert(j + 1, ax_tr[j])
    traces = {"run_id": np.array([row["run_id"] for row in rows]),
              "temp_t_min": np.array([t[0] for t in temp_tr], dtype=np.float32),
              "temp_C": np.array([t[1] for t in temp_tr], dtype=np.float32),
              "offgas_t_min": np.arange(TRACE_N, dtype=np.float32) * 0.5,
              "offgas": np.array(gas_tr, dtype=np.float32),
              "axial_B_pct": np.array(ax_tr, dtype=np.float32)}
    return rows, traces
