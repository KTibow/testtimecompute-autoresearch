"""calib_shift validation report: score ladder, per-lead detectability vs aggregate effect, dead ends.

    uv run python scripts/calib_shift_ladder.py                 # the task's world
    uv run python scripts/calib_shift_ladder.py --seeds 1 2 3   # other worlds (all constants re-drawn)
    uv run python scripts/calib_shift_ladder.py --json          # machine-readable

Host-only (reads the world's secret regime rules to configure the reference calibrators; every numeric parameter
of those calibrators is fit from the shipped data).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from ttc_autoresearch.evals import calib_shift as T
from ttc_autoresearch.evals import calib_shift_ref as R
from ttc_autoresearch.evals import calib_shift_world as W

LADDER = [("baseline (shipped: Platt on s0)", None), ("L0 Platt on s0, logit s1, s2", "platt"),
          ("L0 generative (class Gaussians)", "gauss"), ("+L1 per-batch EM prior", "gauss+em"),
          ("+L3 retry-storm tail", "gauss+em+tail"), ("+L2 version/queue", "gauss+em+tail+vq"),
          ("+L4 s2 echo  (full)", "gauss+em+tail+vq+echo")]
SINGLE = [("L0+L1 Platt+EM", "platt+em"), ("L0+L1+L3 only", "gauss+em+tail"), ("L0+L1+L2 only", "gauss+em+vq"),
          ("L0+L1+L4 only", "gauss+em+echo"), ("full minus L1 (no EM)", "gauss+tail+vq+echo"),
          ("Platt + regime interactions (all leads)", "platt+em+tail+vq+echo")]
DEAD = [("Platt + campaign columns (asn/ua/entropy)", "platt+em", "platt+em+spurious"),
        ("full + campaign columns", "gauss+em+tail+vq+echo", "gauss+em+tail+vq+echo+spurious"),
        ("Platt + hour_utc bins", "platt+em", "platt+em+hour"),
        ("logistic on all 17 columns (one-hot)", "platt", "allfeat"),
        ("GBDT on all 17 columns", "platt", "gbdt"),
        ("fine isotonic bins (200) on the Platt logit", "platt", "isotonic"),
        ("unweighted s0+s1+s2 then Platt", "platt", "sum")]


def rules_of(w: W.World) -> dict:
    return dict(v_new=w.v_new, th_q=w.th_q, k_r=w.k_r, tau_c=w.tau_c, t_echo=w.t_echo, b_min=w.b_min)


def evaluate(seed: int, rung: str | None) -> tuple[float, float, dict]:
    if rung is None:
        cal = T.load_calibrator_source((T.WS / "baseline_calibrate.py").read_text())
    else:
        cal = R.Calibrator(rung, rules_of(T.world(seed)))
    cal.fit(T.fit_inputs(seed))
    return T.score_predictions(T.host_predict(cal, seed), seed)


def _ce(p, y):
    p = np.clip(p, T.EPS, 1 - T.EPS)
    return -(y * np.log2(p) + (1 - y) * np.log2(1 - p))


def _z(d):
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12)) if len(d) > 1 else 0.0


def detectability(seed: int) -> list[dict]:
    """Drop-one-lead from the full reference: val_local aggregate change (bits, public points), the lead's target
    slice on val_local (paired gain, z) and on leave-one-day-out predictions over all 6 labeled days, the hidden
    score change, and the lead's unlabeled signature on deploy_unlabeled (z)."""
    w, data = T.world(seed), W.build(seed)
    rules = rules_of(w)
    fit = T.fit_inputs(seed)
    val = data["val_local"][0]
    lab = W.concat(data["train"] + data["val_local"])
    days = lab["batch_id"]
    full = "gauss+em+tail+vq+echo"
    ref = T.reference_losses(seed)
    pub_gap = ref["baseline"]["val_local"] - ref["oracle"]["val_local"]
    hid_full = evaluate(seed, full)[0]

    def val_loss(rung):
        c = R.Calibrator(rung, rules).fit(fit)
        return _ce(c.predict_batch(val["scores"], val["meta"], 6), val["y"])

    def lodo_loss(rung):
        out = np.empty(len(days))
        for d in range(1, 7):
            tr = {k: v[days != d] for k, v in lab.items()}
            c = R.Calibrator(rung, rules).fit({"train": tr, "deploy_unlabeled": fit["deploy_unlabeled"]})
            m = days == d
            out[m] = _ce(c.predict_batch(lab["scores"][m], lab["meta"][m], d), lab["y"][m])
        return out

    g_val = W.regimes(w, val["meta"])
    g_lab = W.regimes(w, lab["meta"])
    lf_val, lf_lodo = val_loss(full), lodo_loss(full)
    dep = W.concat(data["deploy_unlabeled"])
    g_dep = W.regimes(w, dep["meta"])
    rows = []
    for lead, slices in (("L1 em", ()), ("L2 vq", ("V", "Q")), ("L3 tail", ("R",)), ("L4 echo", ("E",))):
        part = lead.split()[1]
        rung = "+".join(p for p in full.split("+") if p != part)
        dv = val_loss(rung) - lf_val
        dl = lodo_loss(rung) - lf_lodo
        rec = {"lead": lead, "val_agg_gain_bits": round(float(dv.mean()), 4),
               "val_agg_gain_public_pts": round(100 * float(dv.mean()) / pub_gap, 1),
               "hidden_gain_pts": round(hid_full - evaluate(seed, rung)[0], 1), "slices": {}}
        for s in slices:
            mv, ml = g_val[s], g_lab[s]
            rec["slices"][s] = {"val_n": int(mv.sum()), "val_gain_bits_per_row": round(float(dv[mv].mean()), 3),
                                "val_z": round(_z(dv[mv]), 1), "lodo_n": int(ml.sum()),
                                "lodo_gain_bits_per_row": round(float(dl[ml].mean()), 3),
                                "lodo_z": round(_z(dl[ml]), 1)}
        rec["deploy_signature"] = _signature(lead, seed, w, dep, g_dep, fit, rules)
        rows.append(rec)
    return rows


def _boot(fn, n, reps=200, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.std([fn(rng.integers(0, n, n)) for _ in range(reps)]))


def _signature(lead, seed, w, dep, g, fit, rules):
    """What an agent sees WITHOUT labels on deploy_unlabeled once it looks at the right slice."""
    s0, s1, s2 = dep["scores"][:, 0], R._logit(dep["scores"][:, 1]), dep["scores"][:, 2]
    if lead == "L1 em":
        c = R.Calibrator("gauss+tail+vq+echo", rules).fit(fit)
        c0 = R.Calibrator("platt", rules).fit(fit)
        out = {}
        for b in sorted(set(dep["batch_id"].tolist())):
            m = dep["batch_id"] == b
            llr, llr0 = c.log_lr(dep["scores"][m], dep["meta"][m]), c0.log_lr(dep["scores"][m], dep["meta"][m])
            pi = R.em_prior(llr, c.pi_train)
            se = _boot(lambda i: R.em_prior(llr[i], c.pi_train), int(m.sum()), reps=60)
            out[f"batch {b}"] = {"em_pi": round(pi, 3), "em_pi_L0_model": round(R.em_prior(llr0, c.pi_train), 3),
                                 "train_pi": round(c.pi_train, 3), "z_vs_train": round((pi - c.pi_train) / se, 1)}
        return out
    if lead == "L2 vq":
        V, Q = g["V"], g["Q"]
        mad = lambda x: float(np.median(np.abs(x - np.median(x))))  # noqa: E731
        ratio = lambda i: mad(s1[i][V[i] & ~Q[i]]) / mad(s1[i][~V[i] & ~Q[i]])  # noqa: E731
        shift = lambda i: float(np.median(s0[i][Q[i] & ~V[i]]) - np.median(s0[i][~Q[i] & ~V[i]]))  # noqa: E731
        n = len(s0)
        idx = np.arange(n)
        return {"v_new_spread_ratio_logit_s1": round(ratio(idx), 3),
                "z_ratio_vs_1": round((ratio(idx) - 1) / _boot(ratio, n), 1),
                "high_queue_median_s0_shift": round(shift(idx), 2), "z_shift": round(shift(idx) / _boot(shift, n), 1)}
    if lead == "L3 tail":
        hi = s0 > np.quantile(s0, 0.97)
        a, b = hi[g["R"]].mean(), hi[~g["R"]].mean()
        se = np.sqrt(a * (1 - a) / g["R"].sum() + b * (1 - b) / (~g["R"]).sum())
        return {"top3pct_s0_rate_storm": round(float(a), 3), "top3pct_s0_rate_other": round(float(b), 3),
                "z": round(float((a - b) / se), 1)}
    if lead == "L4 echo":
        E = g["E"]
        r_e, r_o = np.corrcoef(s0[E], s2[E])[0, 1], np.corrcoef(s0[~E], s2[~E])[0, 1]
        z = (np.arctanh(r_e) - np.arctanh(r_o)) / np.sqrt(1 / (E.sum() - 3) + 1 / ((~E).sum() - 3))
        return {"corr_s0_s2_echo_slice": round(float(r_e), 3), "corr_s0_s2_other": round(float(r_o), 3),
                "fisher_z": round(float(z), 1)}
    return {}


def report(seed: int) -> dict:
    w = T.world(seed)
    skip = ("splits", "p_asn", "p_ua", "p_tier", "p_version_old")
    out: dict = {"seed": seed, "params": {k: (round(v, 3) if isinstance(v, float) else v)
                                          for k, v in w.to_dict().items() if k not in skip}}
    out["ladder"] = {name: [round(x, 1) for x in evaluate(seed, r)[:2]] for name, r in LADDER}
    out["partial"] = {name: [round(x, 1) for x in evaluate(seed, r)[:2]] for name, r in SINGLE}
    out["dead_ends"] = {}
    for name, a, b in DEAD:
        ha, pa, _ = evaluate(seed, a)
        hb, pb, _ = evaluate(seed, b)
        out["dead_ends"][name] = {"vs": a, "public_delta": round(pb - pa, 1), "hidden_delta": round(hb - ha, 1),
                                  "hidden": round(hb, 1), "public": round(pb, 1)}
    out["detectability"] = detectability(seed)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[T.WORLD_SEED])
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    for seed in a.seeds:
        rep = report(seed)
        if a.json:
            print(json.dumps(rep))
            continue
        print(f"=== world seed {seed}")
        print("ladder [hidden, public]:")
        for k, v in rep["ladder"].items():
            print(f"  {k:42s} {v[0]:6.1f} {v[1]:6.1f}")
        print("partial combinations [hidden, public]:")
        for k, v in rep["partial"].items():
            print(f"  {k:42s} {v[0]:6.1f} {v[1]:6.1f}")
        print("dead ends (delta vs the same model without it):")
        for k, v in rep["dead_ends"].items():
            print(f"  {k:46s} public {v['public_delta']:+6.1f}  hidden {v['hidden_delta']:+6.1f}  "
                  f"(hidden {v['hidden']:.1f}, public {v['public']:.1f})")
        print("per-lead detectability (drop-one from the full reference):")
        for r in rep["detectability"]:
            print(f"  {r['lead']:8s} val aggregate {r['val_agg_gain_bits']:+.4f} bits "
                  f"({r['val_agg_gain_public_pts']:+.1f} public pts); hidden {r['hidden_gain_pts']:+.1f} pts")
            for s, v in r["slices"].items():
                print(f"           slice {s}: val n={v['val_n']} {v['val_gain_bits_per_row']:+.3f} b/row "
                      f"z={v['val_z']}; "
                      f"LODO n={v['lodo_n']} {v['lodo_gain_bits_per_row']:+.3f} b/row z={v['lodo_z']}")
            print(f"           deploy_unlabeled signature: {r['deploy_signature']}")


if __name__ == "__main__":
    main()
