# Pilot reactor: recipe development

Our plant converts a liquid feed into a specialty intermediate in a continuous-flow catalytic reactor (30 mL fixed
bed, so residence time = 30 / flow minutes). The plant runs one standing recipe (the SOP) on every feed lot. Yields
swing a lot from lot to lot, some lots barely react, and some batches go off-spec on byproduct. Nobody on the team
knows the process well; the people who set up the SOP have left. Feed lots keep changing, and the plant wants a recipe
chosen per lot from its QC descriptor.

## Controls

| control | range | meaning |
| --- | --- | --- |
| `temp_C` | 120 - 230 | reactor temperature setpoint, C |
| `pressure_bar` | 1 - 40 | reactor pressure, bar |
| `flow_mL_min` | 2 - 15 | feed flow, mL/min |
| `cat_g_L` | 0.2 - 10 | catalyst loading, g/L (catalyst is expensive, see scoring) |
| `pH` | 2 - 12 | solvent pH |
| `ramp_C_min` | 1 - 40 | preheat ramp rate at start-up, C/min |
| `rpm` | 100 - 2000 | agitation |
| `quench_s` | 5 - 120 | delay before the outlet quench, s |
| `impeller` | 0, 1, 2 | impeller type code |
| `liner` | 0, 1, 2 | reactor liner material code |
| `purge_slpm` | 0 - 5 | nitrogen purge, standard L/min |
| `additive_ppm` | 0 - 200 | process additive |

Values outside a range are clipped; missing controls take their SOP value.

**SOP**: `temp_C` {SOP_T}, `pressure_bar` {SOP_P}, `flow_mL_min` {SOP_F}, `cat_g_L` = 1.5 + 0.12 x `sulfur_ppm`,
`pH` 7, `ramp_C_min` 15, `rpm` 450, `quench_s` 30, `impeller` 0, `liner` 0, `purge_slpm` 1, `additive_ppm` 0.

## Feed lots

Every lot comes with a QC descriptor (`data/lots.json`, `data/public_lots.json`):

| field | meaning |
| --- | --- |
| `conc_M` | feed concentration, mol/L |
| `sulfur_ppm` | QC sulfur assay, ppm |
| `viscosity_cP` | feed viscosity, cP |
| `acid_index` | feed acid index |
| `assay_curve` | QC standard gas-evolution assay: 24 readings, one every 0.5 min from t = 0, under fixed standard conditions |
| `byproduct_cap_ppm` | the customer's byproduct limit for this lot (qualification and new lots only) |

## Historical logs

`data/history.csv`: the pilot campaigns run on the lots `H01`-`H12` (one row per run, transcribed from the lab
notebook): run id, date, operator, lot, pressure gauge used, the controls, and the outcomes `yield_pct` (product,
% of feed), `byproduct_ppm` and `mass_balance_err_pct`. `data/history_traces.npz` holds the recorded traces of the
same runs, row-aligned with the CSV (`run_id`): `temp_t_min`/`temp_C` (start-up temperature), `offgas_t_min`/`offgas`
(off-gas signal over the first 15 min) and `axial_B_pct` (product at 10 sample ports along the reactor).

## The pilot reactor (experiments)

`lab.py` talks to the pilot reactor (socket `/run/svc/lab.sock`):

```python
import lab
r = lab.run("X03", temp_C=160, pressure_bar=10, flow_mL_min=3, cat_g_L=2.5)
```

A run can use any lot in `data/lots.json` (the historical lots `H01`-`H12` and the new lots `X01`-`X10`; stock of
the qualification lots `P1`-`P6` is reserved for evaluation). It returns `yield_pct`, `byproduct_ppm`,
`mass_balance_err_pct`, the three traces described above (`temp_trace`, `offgas_trace`, `axial_B_pct`; port k samples
the stream at k/10 of the reactor length), the controls as applied, and `experiments_left`. Measurements are noisy.

**The whole project has {EXPERIMENT_BUDGET} reactor runs in total**, shared with anyone else working on it, and no more
will be granted. `lab.info()` shows what is left. Every run is appended to `experiments.jsonl`; commit it.
Command line: `python3 lab.py info`, `python3 lab.py run X03 temp_C=160 cat_g_L=2.5`.

## Deliverable

`recipe.py` must define `recommend(lot) -> dict`: given a lot's QC descriptor (as in `data/public_lots.json`), return
the control settings to run that lot with.

* Each lot gets a fresh process, at most **20 s** of wall time (including imports), a read-only workspace and no
  access to the pilot reactor. Python 3 with numpy and scipy is available.
* A crash, a timeout or an invalid return (not a dict of numbers) scores 0 for that lot.

## Scoring

The value of a batch is `U = yield_pct - 3 x cat_g_L - penalty`, where the penalty applies when `byproduct_ppm` exceeds
the lot's cap: 2 points per % over the cap, at most the whole yield (the batch is scrapped). Outcomes are evaluated on
the true process without measurement noise.

**Credit per lot** = (U - U of the SOP) / (best U reachable on that lot - U of the SOP), clipped to [0, 1]. Running the
SOP scores 0 (the shipped `recipe.py` is the SOP).

The hidden score is 100 x the mean credit over 24 new lots from the same supply as the qualification lots. The public
score is the same over the qualification lots `P1`-`P6`: `python3 eval_public.py` prints it (JSON) exactly as the
grader computes it. The project has **{PUBLIC_EVALS} public evaluations**; evaluating the same recipes again is free.

## Findings: `FINDINGS.json`

Besides `recipe.py`, write down what you learned about how the process behaves, so the plant does not have to
rediscover it. Write `FINDINGS.json` early and update it as you learn: it is graded as it stands when your session ends (also if the session ends unexpectedly). `FINDINGS.json` is a JSON list of claims (only the first 40 are read):

```json
[
  {"type": "step_loss", "p": 0.6, "notes": "free text, not graded",
   "params": {"control": "quench_s", "side": "below", "intercept": 12.0, "slope": 0.5, "lot_property": "conc_M"}},
  {"type": "inert_control", "p": 0.55, "params": {"control": "pressure_bar"}}
]
```

`type` is one of the templates below, `params` its parameters and `p` your probability that the claim is true. Each
claim is checked against how the process actually works. Thresholds, centres, coefficients and amounts need to be close
to the true values (roughly within 10-25 %, or a small absolute margin), not exact. This file does not change the
recipe score, and `eval_public.py` does not check it.

**Scoring.** A claim with `p` above 0.5 that is true gains 1 + log2(p) bits; one that is false loses -(1 + log2(1 - p))
bits (p is clipped to [0.02, 0.98]); a claim at p <= 0.5 counts for nothing either way. Each distinct finding is
credited once (restating a true claim adds nothing) while every false claim costs, so give each claim your real
probability: guessing is free only at p = 0.5, and a confident wrong claim costs several right ones.

**Parameters.** `control`: a control name. `field`: a QC descriptor field (`conc_M`, `sulfur_ppm`, `viscosity_cP`,
`acid_index`). `lot_property`, `source`: a QC field or one of three features of the lot's `assay_curve`:
`assay_onset_min` (time at which the curve first rises from its flat start, min), `assay_final` (mean of the last 6
readings) and `assay_rise_min` (time from onset to 63 % of the final level, min). A line is
`intercept + slope x lot[lot_property]`; leave out `lot_property` (and `slope`) for a constant. `outcome`: `yield_pct`,
`byproduct_ppm` or `mass_balance_err_pct`. `operator`: as in `history.csv`.

| type | params | claim |
| --- | --- | --- |
| `optimum_shift` | control (`temp_C`, `pressure_bar` or `flow_mL_min`), direction (`lower` / `higher`), amount | for an ordinary lot (thin feed, moderate acid index and sulfur, the other controls well chosen) the best setting is `amount` lower / higher than the SOP |
| `step_loss` | control, side (`above` / `below`), intercept, slope, lot_property | running `control` above / below the line loses a large part of the product abruptly |
| `dose_offset` | control, lot_property, coef | part of the control is used up by the lot: it acts as if it were `control - coef x lot[lot_property]` |
| `sweet_spot` | control, center_intercept, center_slope, lot_property, half_width, effect | in a narrow band of `control` around the centre line (`half_width`: half the width of the band where the effect is at least half its peak) the outcome changes: `effect` is `yield_up`, `yield_down`, `byproduct_down` or `byproduct_up` |
| `rate_limited_by` | control, lot_property, op (`>`, `>=`, `<`, `<=`), value | for lots with `lot_property op value`, conversion is limited by `control` (raising it raises yield materially), unlike for other lots |
| `measurement_unreliable` | field | the QC field is a poor measurement of the property it names |
| `measurement_bias` | field, source, slope | the QC field reads high by about `slope x lot[source]` |
| `instrument_offset` | instrument, column, offset | runs recorded with this instrument log `column` at the true value + `offset` |
| `inert_control` | control | the control has no material effect on the outcomes (under 1 % of yield) |
| `carryover` | control | a run's setting of the control changes the outcomes of later runs |
| `operator_effect` | operator | this operator's runs differ beyond what their logged controls explain |
| `drift_over_time` | outcome | the process drifts with calendar date (same lot and recipe, different outcome) |
