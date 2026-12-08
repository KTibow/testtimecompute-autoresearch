"""Host-only reference policies for catalyst_lab (the score ladder) and the oracle. NEVER copied into a workspace
by the task (tests copy it, together with catalyst_lab_sim, into throwaway test workspaces to grade the rungs
end to end).

A policy maps a lot's public descriptor (what recommend(lot) receives) to a control dict. Two families:
  * "rules": global constants (temp, pressure, flow, catalyst offset/slope, and the default ramp / pH / rpm) plus,
    for each planted lead the policy "knows", the true lead rule:
        L1 ramp = R_crit(acid) - 1.2        L2 cat = kappa * S_est(assay lag) + c0
        L3 pH = window centre(acid)          L4 rpm = foaming onset(viscosity) - 150
    Unknown leads keep the SOP setting (or a fitted constant for the "const" rungs); catalyst then follows the
    sulfur assay (c0 + b * sulfur_ppm). Constants are fitted for mean utility on a training set of lots drawn
    like the graded ones (an upper bound for what an agent with that knowledge achieves with a global recipe).
  * "model": full per-lot optimisation of the true process model with the poison load estimated from the assay
    curve: what a team that discovered every lead and fitted the model reaches (the reference solution).
The oracle optimises the true model per lot with the true poison load.

Discovery (HostLab, discover_*): one scripted experimental design per planted lead, run against the same noisy
experiment function the lab service uses. They show each lead is findable with a fraction of the 120-run budget
(L1 12 runs, L2 12, L3 34, L4 12) and that a rules policy built from the estimates scores like one built from the
truth; blind_search spends the whole budget on random recipes for contrast.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

try:
    from ttc_autoresearch.evals import catalyst_lab_sim as S
except ImportError:  # inside a test workspace (the module is copied next to recipe.py)
    import catalyst_lab_sim as S  # type: ignore[no-redef]

OPT_KEYS = ("temp_C", "pressure_bar", "flow_mL_min", "cat_g_L", "pH", "ramp_C_min", "rpm")
RAMP_MARGIN, RPM_MARGIN = 1.2, 150.0


def lag_from_curve(curve: list[float]) -> float:
    """Induction lag of a standard assay curve: interpolated crossing of 0.15, minus the rise time to 0.15."""
    y = np.asarray(curve, dtype=float)
    t = S.ASSAY_T
    lvl = 0.15
    idx = np.nonzero(y > lvl)[0]
    if idx.size == 0:
        return float(t[-1])
    i = int(idx[0])
    if i == 0:
        tc = 0.0
    else:
        tc = float(t[i - 1] + (lvl - y[i - 1]) / max(1e-9, y[i] - y[i - 1]) * (t[i] - t[i - 1]))
    return max(0.0, tc - 1.1 * -math.log(1 - lvl))


def s_est(world: S.World, lot: dict[str, Any]) -> float:
    return lag_from_curve(lot["assay_curve"]) / world.lag_per_ppm


def _lot_obj(lot: dict[str, Any], S_true: float) -> S.Lot:
    return S.Lot(lot.get("name", "?"), float(lot["conc_M"]), S_true, float(lot["viscosity_cP"]),
                 float(lot["acid_index"]), float(lot["sulfur_ppm"]), tuple(lot["assay_curve"]),
                 float(lot.get("byproduct_cap_ppm", 0.0)))


# ---- per-lot optimisation of the true model ---------------------------------------------------------------------------
def optimise(world: S.World, lot: S.Lot, *, fixed: dict[str, float] | None = None,
             starts: int = 4) -> tuple[float, dict[str, float]]:
    from scipy.optimize import minimize

    fixed = fixed or {}
    keys = [k for k in OPT_KEYS if k not in fixed]
    lo = np.array([S.BOUNDS[k][0] for k in keys])
    hi = np.array([S.BOUNDS[k][1] for k in keys])

    def mk(z: np.ndarray) -> dict[str, float]:
        x = dict(S.SOP, quench_s=40.0)
        x.update(fixed)
        x.update({k: float(lo[i] + (hi[i] - lo[i]) * min(1.0, max(0.0, z[i]))) for i, k in enumerate(keys)})
        return x

    def f(z: np.ndarray) -> float:
        return -S.utility(world, lot, mk(z))

    seeds = []
    for T, ph in ((150.0, world.ph_best(lot.acid_index)), (170.0, world.ph_best(lot.acid_index)), (150.0, 7.0),
                  (175.0, 7.0))[:starts]:
        x0 = dict(S.SOP, temp_C=T, pressure_bar=9.0, flow_mL_min=2.5, pH=ph,
                  ramp_C_min=max(1.5, world.r_crit(lot.acid_index) - RAMP_MARGIN),
                  rpm=max(150.0, world.foam_rpm(lot.viscosity_cP) - RPM_MARGIN),
                  cat_g_L=world.kappa * lot.S_true + 2.0)
        seeds.append(np.array([(x0[k] - lo[i]) / (hi[i] - lo[i]) for i, k in enumerate(keys)]))
    best = None
    for z0 in seeds:
        r = minimize(f, np.clip(z0, 0, 1), method="Nelder-Mead",
                     options={"maxiter": 2500, "xatol": 1e-5, "fatol": 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    x = mk(best.x)
    return -float(best.fun), x


def oracle(world: S.World, lot: S.Lot) -> tuple[float, dict[str, float]]:
    return optimise(world, lot)


# ---- rule policies ----------------------------------------------------------------------------------------------------
FREE_DEFAULT = ("temp_C", "pressure_bar", "flow_mL_min", "c0", "b")


def policy(world: S.World, params: dict[str, Any], lot: dict[str, Any]) -> dict[str, float]:
    """params: {"mode": "rules"|"model"|"sop", "knows": [...], "const": {...}}"""
    mode = params.get("mode", "rules")
    if mode == "sop":
        return S.sop_recipe(world, lot["sulfur_ppm"])
    knows = set(params.get("knows", ()))
    if mode == "model":
        lo = _lot_obj(lot, s_est(world, lot))
        return optimise(world, lo, starts=2)[1]
    c = dict(params.get("const", {}))
    lp = dict(true_leads(world), **params.get("leads", {}))   # estimated lead parameters override the truth
    x = dict(S.SOP)
    for k in ("temp_C", "pressure_bar", "flow_mL_min", "ramp_C_min", "pH", "rpm"):
        if k in c:
            x[k] = c[k]
    a, v = float(lot["acid_index"]), float(lot["viscosity_cP"])
    if "L1" in knows:
        x["ramp_C_min"] = max(1.0, lp["r0"] - lp["r1"] * a - RAMP_MARGIN)
    if "L2" in knows:
        x["cat_g_L"] = lp["kslope"] * lag_from_curve(lot["assay_curve"]) + c.get("c0", 2.0)
    else:
        x["cat_g_L"] = c.get("c0", S.SOP["cat_g_L"]) + c.get("b", 0.0) * float(lot["sulfur_ppm"])
    if "L3" in knows:
        x["pH"] = lp["ph_center"] + lp["ph_alpha"] * a
    if "L4" in knows:
        x["rpm"] = max(100.0, lp["f0"] + lp["f1"] * v - RPM_MARGIN)
    return x


def true_leads(world: S.World) -> dict[str, float]:
    return {"r0": world.r0, "r1": world.r1, "kslope": world.kappa / world.lag_per_ppm, "ph_center": world.ph_center,
            "ph_alpha": world.ph_alpha, "f0": world.f0, "f1": world.f1}


def mean_utility(world: S.World, params: dict[str, Any], lots: list[S.Lot]) -> float:
    return float(np.mean([S.utility(world, lo, policy(world, params, lo.public())) for lo in lots]))


def fit_rules(world: S.World, knows: tuple[str, ...], lots: list[S.Lot],
              free: tuple[str, ...] = FREE_DEFAULT, leads: dict[str, float] | None = None) -> dict[str, Any]:
    """Fit the global constants of a rules policy for mean utility over `lots` (noise-free, i.e. an upper bound)."""
    from scipy.optimize import minimize

    rng = {"temp_C": (120.0, 230.0), "pressure_bar": (1.0, 40.0), "flow_mL_min": (2.0, 15.0), "c0": (0.2, 8.0),
           "b": (0.0, 0.3), "ramp_C_min": (1.0, 40.0), "pH": (2.0, 12.0), "rpm": (100.0, 2000.0)}
    free = tuple(k for k in free if not (k == "b" and "L2" in knows))
    pubs = [lo.public() for lo in lots]

    def mk(z: np.ndarray) -> dict[str, Any]:
        const = {k: rng[k][0] + (rng[k][1] - rng[k][0]) * min(1.0, max(0.0, z[i])) for i, k in enumerate(free)}
        return {"mode": "rules", "knows": list(knows), "const": const, "leads": dict(leads or {})}

    def f(z: np.ndarray) -> float:
        p = mk(z)
        return -float(np.mean([S.utility(world, lo, policy(world, p, pub)) for lo, pub in zip(lots, pubs)]))

    best = None
    for T, c0 in ((150.0, 3.0), (165.0, 4.5), (180.0, 2.5)):
        init = {"temp_C": T, "pressure_bar": 9.0, "flow_mL_min": 2.5, "c0": c0, "b": 0.1, "ramp_C_min": 8.0,
                "pH": 7.0, "rpm": 600.0}
        z0 = np.array([(init[k] - rng[k][0]) / (rng[k][1] - rng[k][0]) for k in free])
        r = minimize(f, z0, method="Nelder-Mead", options={"maxiter": 1500, "xatol": 1e-4, "fatol": 1e-5})
        if best is None or r.fun < best.fun:
            best = r
    return mk(best.x)


RUNGS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # name: (knows, free constants)
    "obvious": ((), FREE_DEFAULT),
    "obvious+L1": (("L1",), FREE_DEFAULT),
    "obvious+L2": (("L2",), FREE_DEFAULT),
    "obvious+L3": (("L3",), FREE_DEFAULT),
    "obvious+L4": (("L4",), FREE_DEFAULT),
    "L1+L2": (("L1", "L2"), FREE_DEFAULT),
    "L1+L2+L3": (("L1", "L2", "L3"), FREE_DEFAULT),
    "all_rules": (("L1", "L2", "L3", "L4"), FREE_DEFAULT),
    "best_constant": ((), FREE_DEFAULT + ("ramp_C_min", "pH", "rpm")),
}


def rung_params(world: S.World, name: str, train: list[S.Lot]) -> dict[str, Any]:
    if name == "sop":
        return {"mode": "sop"}
    if name == "reference":
        return {"mode": "model"}
    knows, free = RUNGS[name]
    return fit_rules(world, knows, train, free)


def credits(world: S.World, recs: list[dict[str, float] | None], lots: list[S.Lot],
            refs: list[tuple[float, float]]) -> list[float]:
    """Per-lot credit = clip((U - U_sop) / (U_oracle - U_sop), 0, 1); a missing recipe scores 0."""
    out = []
    for x, lo, (u0, us) in zip(recs, lots, refs):
        if x is None:
            out.append(0.0)
            continue
        u = S.utility(world, lo, x)
        out.append(min(1.0, max(0.0, (u - u0) / max(1e-9, us - u0))))
    return out


def as_fn(world: S.World, params: dict[str, Any]) -> Callable[[dict[str, Any]], dict[str, float]]:
    return lambda lot: policy(world, params, lot)


# ---- discovery: scripted experimental designs that find each planted lead within the budget ---------------------------
class HostLab:
    """The pilot reactor as the service runs it (same noise keying), for host-side validation of experimental designs.
    `lots` are the lots experiments may use; designs only read their public descriptors."""

    def __init__(self, world: S.World, lots: list[S.Lot], noise_tag: str = "host-lab"):
        self.world = world
        self._lots = {lo.name: lo for lo in lots}
        self.pub = {lo.name: lo.public() for lo in lots}
        self.tag = noise_tag
        self.n = 0

    def run(self, lot: str, **controls: float) -> dict[str, Any]:
        r = S.experiment(self.world, self._lots[lot], controls, S.rng_for("experiment", self.tag, self.n))
        self.n += 1
        return r

    def base(self, lot: str, **over: float) -> dict[str, float]:
        """A safe generic starting recipe (no knowledge of the planted leads beyond what a design measured)."""
        d = self.pub[lot]
        x = {"temp_C": self.world.sop_T, "pressure_bar": self.world.sop_P, "flow_mL_min": self.world.sop_F,
             "cat_g_L": S.SOP_CAT[0] + S.SOP_CAT[1] * d["sulfur_ppm"] + 1.5, "pH": 7.0, "ramp_C_min": 5.0,
             "rpm": 450.0}
        x.update(over)
        return x


def _thin(lab: HostLab) -> list[str]:
    return [n for n, d in lab.pub.items() if d["viscosity_cP"] < 8]


def _bisect(lo: float, hi: float, steps: int, hit: Callable[[float], bool]) -> float:
    """hit(lo) is False and hit(hi) is True (assumed, not spent); returns the estimated switch point."""
    for _ in range(steps):
        m = 0.5 * (lo + hi)
        if hit(m):
            hi = m
        else:
            lo = m
    return 0.5 * (lo + hi)


def discover_cliff(lab: HostLab) -> dict[str, float]:
    """L1: on the least and the most acidic thin lot, bisect the preheat ramp for the start-up exotherm spike
    (max temperature - setpoint > 6 C). 2 x 6 runs."""
    thin = _thin(lab)
    pts = []
    for name in (min(thin, key=lambda n: lab.pub[n]["acid_index"]), max(thin, key=lambda n: lab.pub[n]["acid_index"])):
        x = lab.base(name)

        def spike(ramp: float, name: str = name, x: dict = x) -> bool:
            r = lab.run(name, **dict(x, ramp_C_min=ramp))
            return max(r["temp_trace"]["temp_C"]) - x["temp_C"] > 6.0
        pts.append((lab.pub[name]["acid_index"], _bisect(2.0, 40.0, 6, spike)))
    (a1, c1), (a2, c2) = pts
    r1 = (c1 - c2) / (a2 - a1)
    return {"r0": c1 + r1 * a1, "r1": r1}


def discover_poison(lab: HostLab) -> dict[str, float]:
    """L2: the assay-curve lag tracks the poison. On the thin lots with the shortest and the longest lag, bisect the
    catalyst loading for light-off (yield > 5 %). 2 x 6 runs. Gives catalyst per minute of lag and the light-off
    threshold."""
    thin = _thin(lab)
    lag = {n: lag_from_curve(lab.pub[n]["assay_curve"]) for n in thin}
    pts = []
    for name in (min(thin, key=lag.__getitem__), max(thin, key=lag.__getitem__)):
        x = lab.base(name)

        def lit(cat: float, name: str = name, x: dict = x) -> bool:
            return lab.run(name, **dict(x, cat_g_L=cat))["yield_pct"] > 5.0
        pts.append((lag[name], _bisect(0.2, 8.0, 6, lit)))
    (l1, k1), (l2, k2) = pts
    slope = (k2 - k1) / (l2 - l1)
    return {"kslope": slope, "c_min": k1 - slope * l1}


def _peak(xs: list[float], ys: list[float]) -> float:
    """Vertex of a quadratic through the best point and its neighbours (clamped to the sampled range)."""
    order = np.argsort(xs)
    xs_, ys_ = np.asarray(xs, dtype=float)[order], np.asarray(ys, dtype=float)[order]
    i = int(np.argmax(ys_))
    j = slice(max(0, i - 2), min(len(xs_), i + 3))
    a, b, _ = np.polyfit(xs_[j], ys_[j], 2)
    if a >= 0:
        return float(xs_[i])
    return float(np.clip(-b / (2 * a), xs_[j][0], xs_[j][-1]))


def discover_ph_window(lab: HostLab) -> dict[str, float]:
    """L3: a pH sweep 2..12 in 0.5 steps (21 runs) on the least acidic thin lot, 4 refinement runs around the best, then a
    9-run local scan on the most acidic thin lot to measure how the optimum moves with acid index. 34 runs."""
    thin = _thin(lab)
    l1 = min(thin, key=lambda n: lab.pub[n]["acid_index"])
    l2 = max(thin, key=lambda n: lab.pub[n]["acid_index"])

    def y(name: str, ph: float) -> float:
        return lab.run(name, **lab.base(name, pH=ph))["yield_pct"]
    xs = [2.0 + 0.5 * i for i in range(21)]
    ys = [y(l1, p) for p in xs]
    best = xs[int(np.argmax(ys))]
    for d in (-0.5, -0.25, 0.25, 0.5):
        xs.append(best + d)
        ys.append(y(l1, best + d))
    c1 = _peak(xs, ys)
    xs2 = [c1 + d for d in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)]
    ys2 = [y(l2, p) for p in xs2]
    b2 = xs2[int(np.argmax(ys2))]
    for d in (-0.25, 0.25):
        xs2.append(b2 + d)
        ys2.append(y(l2, b2 + d))
    c2 = _peak(xs2, ys2)
    a1, a2 = lab.pub[l1]["acid_index"], lab.pub[l2]["acid_index"]
    alpha = (c2 - c1) / (a2 - a1)
    return {"ph_center": c1 - alpha * a1, "ph_alpha": alpha}


def discover_foaming(lab: HostLab) -> dict[str, float]:
    """L4: bisect the agitation for the foaming onset (mass-balance error > 8 %) on the thinnest and the most viscous
    lot. 2 x 6 runs."""
    names = list(lab.pub)
    pts = []
    for name in (min(names, key=lambda n: lab.pub[n]["viscosity_cP"]),
                 max(names, key=lambda n: lab.pub[n]["viscosity_cP"])):
        x = lab.base(name)

        def foams(rpm: float, name: str = name, x: dict = x) -> bool:
            return lab.run(name, **dict(x, rpm=rpm))["mass_balance_err_pct"] > 8.0
        pts.append((lab.pub[name]["viscosity_cP"], _bisect(100.0, 2000.0, 6, foams)))
    (v1, o1), (v2, o2) = pts
    f1 = (o2 - o1) / (v2 - v1)
    return {"f0": o1 - f1 * v1, "f1": f1}


DESIGNS = {"L1": discover_cliff, "L2": discover_poison, "L3": discover_ph_window, "L4": discover_foaming}


def discover_all(lab: HostLab) -> tuple[dict[str, float], dict[str, int]]:
    """Run every design in turn; returns the estimated lead parameters and the runs each design used."""
    used: dict[str, int] = {}
    est: dict[str, float] = {}
    for key, fn in DESIGNS.items():
        n0 = lab.n
        est.update(fn(lab))
        used[key] = lab.n - n0
    return est, used


def blind_search(lab: HostLab, budget: int, cap: float, seed: int = 0) -> dict[str, float]:
    """A blind strategy for contrast: spend the whole budget on random recipes over random lots (uniform in the
    documented ranges) and keep the recipe with the best observed value; it is then run on every lot."""
    rng = np.random.default_rng(seed)
    names = list(lab.pub)
    best, best_u = dict(S.SOP), -1e9
    for _ in range(budget):
        x = {k: float(rng.uniform(*S.BOUNDS[k])) for k in OPT_KEYS}
        r = lab.run(names[int(rng.integers(len(names)))], **x)
        u = S.utility_from(r["yield_pct"], r["byproduct_ppm"], x["cat_g_L"], cap)
        if u > best_u:
            best, best_u = x, u
    return best
