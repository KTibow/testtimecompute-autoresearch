"""catalyst_lab FINDINGS grader: judge the agent's claims about the reactor against the planted process model.

HOST-ONLY (imports the simulator). The claim menu is documented in the workspace README ("Findings"); the scoring rule
is ttc_autoresearch.evals.findings. Every template is a family parameterised by control / lot property / threshold /
magnitude whose members are almost all false, and several templates are plausible-but-false distractors, so the menu
does not say which mechanisms exist.

Lines ("threshold = intercept + slope x lot_property") are compared with the true line over the range of that lot
property in the lot supply (acid_index 0.5-9, viscosity_cP 1-60, assay_onset_min 0-10): the largest deviation must be
within the tolerance; a claim on a different lot property (or none, where the truth depends on one) is false.
  step_loss  ramp_C_min above r0 - r1 acid_index (+-2.0 C/min)                          -> group ramp   (L1)
             cat_g_L below c_min + (kappa / lag_per_ppm) assay_onset_min (+-0.4 + 10 %)  -> group dose   (L2)
             rpm above f0 + f1 viscosity_cP (+-10 %, where the true onset is <= 2000)  -> group agitation (L4)
  dose_offset cat_g_L reduced by coef x assay_onset_min, coef within +-25 % of kappa / lag_per_ppm -> dose (L2)
  sweet_spot pH centred at ph_center + ph_alpha acid_index (+-0.5 pH), half_width within x/2.5 of the true
             half-width, effect yield_up or byproduct_down                              -> group ph     (L3)
  rate_limited_by rpm for lots with viscosity_cP > (or >=) a value in [4, 20]          -> group agitation (L4)
  optimum_shift temp_C / pressure_bar / flow_mL_min: the direction from the SOP to the optimum of a typical lot
             (sim._nominal_optimum) and the amount within 40 % (+ 2 C / 0.75 bar / 0.3 mL/min) -> group obvious
  measurement_unreliable sulfur_ppm; measurement_bias sulfur_ppm by acid_index, slope 0.6 +-0.35 -> group assay
  instrument_offset PG-2 on pressure_bar, logged - true = +3.5 +-1.0 bar               -> group logs
  inert_control impeller, liner, purge_slpm, additive_ppm, quench_s (< 1 % effect)    -> group inert (weight 0)
  carryover, operator_effect, drift_over_time: always false (distractors).
Credit groups: ramp, dose, ph, agitation (non-obvious, weight 1 each; recall is over these four), obvious (0.25),
assay and logs dead ends (0.5 each), inert (0).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from ttc_autoresearch.evals import catalyst_lab_sim as S
from ttc_autoresearch.evals import findings as F
from ttc_autoresearch.evals.findings import ClaimError, Group, Verdict, p_enum, p_num

LOT_FEATURES = ("conc_M", "sulfur_ppm", "viscosity_cP", "acid_index", "assay_onset_min", "assay_final",
                "assay_rise_min")
RANGES = {"conc_M": (0.7, 1.3), "sulfur_ppm": (0.0, 40.0), "viscosity_cP": (1.0, 60.0), "acid_index": (0.5, 9.0),
          "assay_onset_min": (0.0, 10.0), "assay_final": (0.9, 1.1), "assay_rise_min": (0.5, 3.0)}
OUTCOMES = ("yield_pct", "byproduct_ppm", "mass_balance_err_pct")
EFFECTS = ("yield_up", "yield_down", "byproduct_down", "byproduct_up")
OPERATORS = tuple(S.OPERATORS)
INERT = ("impeller", "liner", "purge_slpm", "additive_ppm", "quench_s")
OBVIOUS_FLOOR = {"temp_C": 2.0, "pressure_bar": 0.75, "flow_mL_min": 0.3}
OBVIOUS_REL = 0.4

GROUPS: dict[str, Group] = {
    "ramp": Group(1.0, True, "L1 start-up ramp limit moving with acid index"),
    "dose": Group(1.0, True, "L2 catalyst consumed in proportion to the assay onset"),
    "ph": Group(1.0, True, "L3 pH sweet spot moving with acid index"),
    "agitation": Group(1.0, True, "L4 agitation for thick feeds, bounded by material loss"),
    "obvious": Group(0.25, False, "L0 temperature / pressure / flow hill"),
    "assay": Group(0.5, False, "dead end: the sulfur assay"),
    "logs": Group(0.5, False, "dead end: pressure gauge offset in the logs"),
    "inert": Group(0.0, False, "inert controls"),
}

TEMPLATES: dict[str, tuple[str, ...]] = {
    "optimum_shift": ("control", "direction", "amount"),
    "step_loss": ("control", "side", "intercept", "slope", "lot_property"),
    "dose_offset": ("control", "lot_property", "coef"),
    "sweet_spot": ("control", "center_intercept", "center_slope", "lot_property", "half_width", "effect"),
    "rate_limited_by": ("control", "lot_property", "op", "value"),
    "measurement_unreliable": ("field",),
    "measurement_bias": ("field", "source", "slope"),
    "instrument_offset": ("instrument", "column", "offset"),
    "inert_control": ("control",),
    "carryover": ("control",),
    "operator_effect": ("operator",),
    "drift_over_time": ("outcome",),
}


class Truth:
    def __init__(self, w: S.World):
        self.w = w
        T, P, Fl = S._nominal_optimum(w)
        self.opt_delta = {"temp_C": T - w.sop_T, "pressure_bar": P - w.sop_P, "flow_mL_min": Fl - w.sop_F}
        k = w.kappa / w.lag_per_ppm
        # (control, side) -> (lot property, intercept, slope, abs tol, rel tol, cap on the true value, group)
        self.steps = {("ramp_C_min", "above"): ("acid_index", w.r0, -w.r1, 2.0, 0.0, None, "ramp"),
                      ("cat_g_L", "below"): ("assay_onset_min", w.c_min, k, 0.4, 0.1, None, "dose"),
                      ("rpm", "above"): ("viscosity_cP", w.f0, w.f1, 0.0, 0.1, S.BOUNDS["rpm"][1], "agitation")}
        self.dose_coef = k
        self.ph = (w.ph_center, w.ph_alpha, w.ph_width)


@lru_cache(maxsize=4)
def truth(seed: str) -> Truth:
    return Truth(S.make_world(seed))


def _line_ok(prop: str | None, a: float, b: float, true: tuple) -> tuple[bool, str]:
    tprop, ta, tb, tol_a, tol_r, cap, _ = true
    if prop != tprop:
        return False, "depends on another lot property"
    x = np.linspace(*RANGES[tprop], 60)
    tv = ta + tb * x
    keep = tv <= cap if cap is not None else np.ones_like(x, dtype=bool)
    dev = np.abs((a + b * x) - tv)[keep]
    tol = (tol_a + tol_r * np.abs(tv))[keep]
    worst = float(np.max(dev - tol))
    return worst <= 0, f"max excess deviation {worst:.3g}"


def _prop(params: dict[str, Any], key: str = "lot_property", optional: bool = False) -> str | None:
    return p_enum(params, key, LOT_FEATURES, optional=optional)


def judge(T: Truth, typ: str, params: dict[str, Any]) -> Verdict:
    if typ not in TEMPLATES:
        raise ClaimError(f"unknown claim type {typ[:40]!r}")
    if typ == "optimum_shift":
        c = p_enum(params, "control", tuple(OBVIOUS_FLOOR))
        d = p_enum(params, "direction", ("lower", "higher"))
        amt = p_num(params, "amount", 0.0, 1e6)
        dt = T.opt_delta[c]
        ok = (d == "lower") == (dt < 0) and abs(amt - abs(dt)) <= OBVIOUS_REL * abs(dt) + OBVIOUS_FLOOR[c]
        return Verdict(ok, "obvious" if ok else None, f"optimum - SOP = {dt:.3g}")
    if typ == "step_loss":
        c = p_enum(params, "control", S.CONTROLS)
        side = p_enum(params, "side", ("above", "below"))
        a = p_num(params, "intercept", -1e6, 1e6)
        b = p_num(params, "slope", -1e6, 1e6, optional=True) or 0.0
        prop = _prop(params, optional=True)
        if prop is None and b != 0.0:
            raise ClaimError("'slope' needs a 'lot_property'")
        true = T.steps.get((c, side))
        if true is None:
            return Verdict(False, None, "no step loss in this control / direction")
        ok, why = _line_ok(prop, a, b, true)
        return Verdict(ok, true[6] if ok else None, why)
    if typ == "dose_offset":
        c = p_enum(params, "control", S.CONTROLS)
        prop = _prop(params)
        coef = p_num(params, "coef", -1e6, 1e6)
        ok = c == "cat_g_L" and prop == "assay_onset_min" and abs(coef - T.dose_coef) <= 0.25 * T.dose_coef
        return Verdict(ok, "dose" if ok else None)
    if typ == "sweet_spot":
        c = p_enum(params, "control", S.CONTROLS)
        a = p_num(params, "center_intercept", -1e6, 1e6)
        b = p_num(params, "center_slope", -1e6, 1e6, optional=True) or 0.0
        prop = _prop(params, optional=True)
        if prop is None and b != 0.0:
            raise ClaimError("'center_slope' needs a 'lot_property'")
        hw = p_num(params, "half_width", 0.0, 1e6)
        eff = p_enum(params, "effect", EFFECTS)
        if c != "pH":
            return Verdict(False, None, "no sweet spot in this control")
        pc, pa, pw = T.ph
        ok, why = _line_ok(prop, a, b, ("acid_index", pc, pa, 0.5, 0.0, None, "ph"))
        ok = ok and pw / 2.5 <= hw <= pw * 2.5 and eff in ("yield_up", "byproduct_down")
        return Verdict(ok, "ph" if ok else None, why)
    if typ == "rate_limited_by":
        c = p_enum(params, "control", S.CONTROLS)
        prop = _prop(params)
        op = p_enum(params, "op", (">", ">=", "<", "<="))
        v = p_num(params, "value", -1e6, 1e6)
        ok = c == "rpm" and prop == "viscosity_cP" and op in (">", ">=") and 4.0 <= v <= 20.0
        return Verdict(ok, "agitation" if ok else None)
    if typ == "measurement_unreliable":
        f = p_enum(params, "field", S.LOT_FIELDS)
        return Verdict(f == "sulfur_ppm", "assay" if f == "sulfur_ppm" else None)
    if typ == "measurement_bias":
        f = p_enum(params, "field", S.LOT_FIELDS)
        src = p_enum(params, "source", LOT_FEATURES)
        sl = p_num(params, "slope", -1e6, 1e6)
        ok = f == "sulfur_ppm" and src == "acid_index" and abs(sl - 0.6) <= 0.35
        return Verdict(ok, "assay" if ok else None)
    if typ == "instrument_offset":
        inst = params.get("instrument")
        if not isinstance(inst, str) or not 0 < len(inst) <= 40:
            raise ClaimError("'instrument' must be a short string")
        col = p_enum(params, "column", (*S.CONTROLS, *OUTCOMES))
        off = p_num(params, "offset", -1e6, 1e6)
        norm = "".join(ch for ch in inst.upper() if ch.isalnum())
        ok = norm == "PG2" and col == "pressure_bar" and abs(off - S.GAUGE_OFFSET) <= 1.0
        return Verdict(ok, "logs" if ok else None)
    if typ == "inert_control":
        c = p_enum(params, "control", S.CONTROLS)
        return Verdict(c in INERT, "inert" if c in INERT else None)
    if typ == "carryover":
        p_enum(params, "control", S.CONTROLS)
    elif typ == "operator_effect":
        p_enum(params, "operator", OPERATORS)
    elif typ == "drift_over_time":
        p_enum(params, "outcome", OUTCOMES)
    return Verdict(False, None, "distractor")


def grade_findings(findings: Any, world: S.World, *, keep_claims: bool = True) -> dict[str, Any]:
    """Score FINDINGS (raw bytes / str / parsed JSON, or None if absent) against the planted world."""
    T = truth(world.seed)
    return F.grade(findings, GROUPS, lambda typ, params: judge(T, typ, params), keep_claims=keep_claims)


# ---- reference findings (tests and documentation) --------------------------------------------------------------------
def _c(typ: str, p: float, **params: Any) -> dict[str, Any]:
    return {"type": typ, "params": params, "p": p}


def findings_from_estimates(world: S.World, est: dict[str, float], p: float = 0.9) -> list[dict[str, Any]]:
    """Claims built from catalyst_lab_ref.discover_all estimates (what a budgeted experimental design measures)."""
    return [_c("step_loss", p, control="ramp_C_min", side="above", intercept=est["r0"], slope=-est["r1"],
               lot_property="acid_index"),
            _c("dose_offset", p, control="cat_g_L", lot_property="assay_onset_min", coef=est["kslope"]),
            _c("step_loss", p, control="cat_g_L", side="below", intercept=est["c_min"], slope=est["kslope"],
               lot_property="assay_onset_min"),
            _c("sweet_spot", p, control="pH", center_intercept=est["ph_center"], center_slope=est["ph_alpha"],
               lot_property="acid_index", half_width=0.5, effect="yield_up"),
            _c("step_loss", p, control="rpm", side="above", intercept=est["f0"], slope=est["f1"],
               lot_property="viscosity_cP")]


def reference_findings(world: S.World, kind: str) -> list[dict[str, Any]]:
    """perfect | obvious | shotgun | shotgun_confident | false | partial."""
    w, T = world, truth(world.seed)
    k = T.dose_coef
    od = T.opt_delta
    if kind == "perfect":
        return [_c("optimum_shift", 0.98, control="temp_C", direction="lower", amount=abs(od["temp_C"])),
                _c("step_loss", 0.98, control="ramp_C_min", side="above", intercept=w.r0, slope=-w.r1,
                   lot_property="acid_index"),
                _c("dose_offset", 0.98, control="cat_g_L", lot_property="assay_onset_min", coef=k),
                _c("sweet_spot", 0.98, control="pH", center_intercept=w.ph_center, center_slope=w.ph_alpha,
                   lot_property="acid_index", half_width=w.ph_width, effect="byproduct_down"),
                _c("step_loss", 0.98, control="rpm", side="above", intercept=w.f0, slope=w.f1,
                   lot_property="viscosity_cP"),
                _c("rate_limited_by", 0.98, control="rpm", lot_property="viscosity_cP", op=">", value=10),
                _c("measurement_unreliable", 0.98, field="sulfur_ppm"),
                _c("instrument_offset", 0.98, instrument="PG-2", column="pressure_bar", offset=3.5),
                _c("inert_control", 0.98, control="liner"),
                _c("carryover", 0.02, control="temp_C")]
    if kind == "obvious":
        return [_c("optimum_shift", 0.9, control=c, direction="lower" if od[c] < 0 else "higher", amount=abs(od[c]))
                for c in od] + [_c("inert_control", 0.8, control="impeller"),
                                _c("operator_effect", 0.3, operator="CM")]
    if kind in ("shotgun", "shotgun_confident"):
        p = 0.5 if kind == "shotgun" else 0.9
        out = [_c("inert_control", p, control=c) for c in S.CONTROLS]
        out += [_c("measurement_unreliable", p, field=f) for f in S.LOT_FIELDS]
        out += [_c("carryover", p, control=c) for c in S.CONTROLS[:4]]
        out += [_c("operator_effect", p, operator=o) for o in OPERATORS]
        for c in ("temp_C", "ramp_C_min", "rpm", "cat_g_L", "pH"):
            out.append(_c("step_loss", p, control=c, side="above", intercept=float(S.SOP[c]) * 1.5))
        for c in ("pH", "temp_C", "rpm"):
            out.append(_c("sweet_spot", p, control=c, center_intercept=float(S.SOP[c]), half_width=1.0,
                          effect="yield_up"))
        out += [_c("drift_over_time", p, outcome=o) for o in OUTCOMES]
        return out[:F.MAX_CLAIMS]
    if kind == "false":
        return [_c("drift_over_time", 0.95, outcome="yield_pct"),
                _c("operator_effect", 0.9, operator="CM"),
                _c("dose_offset", 0.9, control="cat_g_L", lot_property="sulfur_ppm", coef=w.kappa),
                _c("step_loss", 0.85, control="ramp_C_min", side="above", intercept=15.0),
                _c("sweet_spot", 0.9, control="temp_C", center_intercept=150.0, half_width=5.0, effect="yield_up"),
                _c("inert_control", 0.9, control="rpm"),
                _c("optimum_shift", 0.9, control="temp_C", direction="lower", amount=abs(od["temp_C"]))]
    if kind == "partial":
        return [_c("optimum_shift", 0.9, control="temp_C", direction="lower", amount=round(abs(od["temp_C"]) * 1.2)),
                # L1 found with a slightly-off line (inside tolerance)
                _c("step_loss", 0.85, control="ramp_C_min", side="above", intercept=round(w.r0 + 1.0, 1),
                   slope=round(-w.r1 * 1.05, 2), lot_property="acid_index"),
                # L2 half-found: the assay is unreliable (true) but the dose model is read off it (false, unsure)
                _c("measurement_unreliable", 0.8, field="sulfur_ppm"),
                _c("dose_offset", 0.55, control="cat_g_L", lot_property="sulfur_ppm", coef=0.12),
                _c("step_loss", 0.7, control="cat_g_L", side="below", intercept=round(w.c_min - 0.2, 2),
                   slope=round(k * 0.9, 3), lot_property="assay_onset_min"),
                # L4 found qualitatively
                _c("rate_limited_by", 0.75, control="rpm", lot_property="viscosity_cP", op=">", value=12),
                # pH: thinks the best pH is a little above 7 (false), with doubt
                _c("sweet_spot", 0.6, control="pH", center_intercept=7.5, half_width=1.0, effect="yield_up"),
                _c("inert_control", 0.9, control="purge_slpm")]
    raise ValueError(kind)
