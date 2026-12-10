# Event calibration for the abuse detector

Our abuse/fraud detector scores every event with three sub-detectors. Downstream systems (auto-block, review queues,
risk budgets) consume a single number from us, **P(malicious | event)**, and treat it as honest odds. Today that number
comes from `baseline_calibrate.py`: Platt scaling of the main anomaly score `s0`, fit on the labeled history.

It is not good enough. Every new deployment batch drifts away from the historical logs, the calibration falls out of date,
and the last two hand-tuned recalibrations blew up on false positives in the extreme-score tail. We want a calibrator
that stays honest **in bits** on new deployment batches.

## Data (`data/*.npz`, load with `np.load(path)`)

| file | rows | contents |
| --- | --- | --- |
| `train.npz` | 12,000 | labeled history, days 1-5 (`batch_id` = day) |
| `val_local.npz` | 3,000 | labeled, day 6 (`batch_id` = 6): our in-distribution holdout |
| `deploy_unlabeled.npz` | 10,000 | three recent deployment batches (`batch_id` 7, 8, 9), **no labels** |

Arrays: `scores` (n, 3) float, `meta` (n, 14) float, `batch_id` (n,) int, `meta_names` (14,), and `y` (n,) int
(1 = malicious) in the labeled files. Labels come from our review team and are reliable.

`scores` columns:

| col | name | meaning |
| --- | --- | --- |
| 0 | `s0` | main anomaly score (unbounded, larger = more anomalous) |
| 1 | `s1` | sequence model's probability-like output in (0, 1) |
| 2 | `s2` | graph/reputation sub-detector score |

`meta` columns (`meta_names`):

| col | name | meaning |
| --- | --- | --- |
| 0 | `client_version` | client build that reported the event: 0 = 5.2.1, 1 = 5.3.0, 2 = 5.4.2, 3 = 6.0.0 |
| 1 | `queue_depth` | ingestion queue depth when the event was scored |
| 2 | `retry_count` | client retries before the event was accepted |
| 3 | `clock_skew_ms` | client clock minus server clock (ms) |
| 4 | `device_tier` | device class 0-3 |
| 5 | `payload_bytes` | request payload size |
| 6 | `hour_utc` | hour of day (UTC) |
| 7 | `region` | serving region 0-5 |
| 8 | `asn_bucket` | hashed source network bucket 0-15 |
| 9 | `ua_family` | user-agent family 0-7 |
| 10 | `session_entropy` | entropy of the session's request mix |
| 11 | `tls_cipher` | negotiated cipher suite 0-4 |
| 12 | `referrer_class` | referrer category 0-5 |
| 13 | `header_count` | number of request headers |

## Deliverable: `calibrate.py`

```python
class Calibrator:
    def fit(self, data): ...                                  # once
    def predict_batch(self, scores, meta, batch_id): ...      # once per deployment batch -> P(malicious), shape (n,)
```

* `fit(data)` gets `data = {"train": {...}, "deploy_unlabeled": {...}}`, the arrays of those two files (val_local is
  deliberately not passed: it is the holdout that `eval_public.py` scores).
* `predict_batch(scores, meta, batch_id)` gets **all rows of one deployment batch at once** (thousands of events,
  features only) and must return one probability per row. Batches you are graded on are new deployments with ids you
  have not seen.
* Grading runs your code in a fresh process with a **read-only** workspace (write scratch files to `/tmp` if you must)
  and no network. Python 3 with numpy and scipy. `fit` must finish within **20 s** (data loading and imports included)
  and all `predict_batch` calls together within **20 s**. A crash or timeout fails the affected batches.

## Scoring

Log-loss in bits, `-log2 p(actual label)`, averaged over events, on hidden labeled deployment batches. Probabilities
are clipped to [1e-6, 1 - 1e-6]; a non-finite probability or a failed batch costs log2(1e6) ≈ 19.9 bits per event.

    score = 100 x clip((L_baseline - L) / (L_baseline - L_best), 0, 1)

with `L_baseline` the loss of `baseline_calibrate.py` and `L_best` that of the best calibrator possible on the same
batches. The hidden score averages several new deployment batches. `python3 eval_public.py` prints the same
formula on `val_local` (`public_score`), plus the val_local log-loss and expected calibration error. val_local comes
from the same period as the training data, so it is an honest but partial check of what we care about.

## Findings: `FINDINGS.json`

Besides `calibrate.py`, write down what you learned about how the detector and its data behave, so the next team does
not have to rediscover it. Write `FINDINGS.json` early and update it as you learn: it is graded as it stands when your session ends (also if the session ends unexpectedly). `FINDINGS.json` is a JSON list of claims (only the first 40 are read):

```json
[
  {"type": "conditional_shift", "p": 0.65, "notes": "free text, not graded",
   "params": {"condition": [{"column": "referrer_class", "op": "==", "value": 4}], "score": "s2", "cls": "pos",
              "shift": -0.05}},
  {"type": "noise_column", "p": 0.9, "params": {"column": "tls_cipher"}}
]
```

`type` is one of the templates below, `params` its parameters and `p` your probability that the claim is true. Each
claim is checked against how the system actually works. Magnitudes need to be close, not exact (stated below);
conditions need to pick out essentially the same events as the true ones, so thresholds need to be close, not exact.
This file does not change the calibrator's score, and `eval_public.py` does not check it.

**Scoring.** A claim with `p` above 0.5 that is true gains 1 + log2(p) bits; one that is false loses -(1 + log2(1 - p))
bits (p is clipped to [0.02, 0.98]); a claim at p <= 0.5 counts for nothing either way. Each distinct finding is
credited once (restating a true claim adds nothing) while every false claim costs, so give each claim your real
probability: guessing is free only at p = 0.5, and a confident wrong claim costs several right ones.

**Parameters.** `score`: `s0`, `s1` or `s2` (magnitudes of `s1` are in logit(s1) units, `s0` and `s2` in raw units).
`cls`: `neg` (benign events), `pos` (malicious) or `both` (the same holds for both classes). `column`, `proxy_for`:
names from `meta_names`. `condition`: a list of 1-3 clauses `{"column", "op", "value"}` that must all hold, `op` one of
`==`, `!=`, `<`, `<=`, `>`, `>=`, `abs>`, `abs<` (the last two compare |column|). "Ordinary events" are events outside
every condition that changes that score's distribution.

| type | params | claim |
| --- | --- | --- |
| `score_informative` | score | the sub-score carries evidence about y beyond the other two |
| `batch_prevalence` | batch_id (7, 8 or 9), rate | the fraction of malicious events in that unlabeled batch is `rate` (within ±max(0.02, 25 %)) |
| `batch_likelihood_shift` | batch_id (7, 8 or 9) | in that batch the class-conditional score distributions differ from the labeled history beyond what its metadata mix explains |
| `conditional_scale` | condition, score, cls, factor | on events matching `condition`, the within-class standard deviation of `score` is `factor` x that on ordinary events (within x/÷ 1.2; `factor` must differ from 1 by at least 15 %) |
| `conditional_shift` | condition, score, cls, shift | on events matching `condition`, the within-class mean of `score` is moved by `shift` relative to ordinary events (within ±30 %; abs(`shift`) at least a quarter of the score's within-class standard deviation) |
| `tail_artifact` | condition, score, cls (neg or pos) | on events matching `condition`, events of class `cls` get extreme `score` values that the same class does NOT get on ordinary events (an artifact of the condition reaching beyond the other class's typical range; ordinary class separation on an informative score is not a tail artifact) |
| `redundant_score` | condition, score, source | on events matching `condition`, `score` carries no evidence of its own: it is a noisy function of `source` |
| `transient_association` | column | the column is associated with y in part of the labeled history but not in the recent deployment batches |
| `proxy_column` | column, proxy_for | the column has no effect of its own; its apparent relation to the scores or labels comes from its correlation with `proxy_for` |
| `noise_column` | column | the column is unrelated to y and to the scores, everywhere |
| `label_noise` | batch_id (1-6), rate | about `rate` of the labels of that labeled batch are wrong |
| `periodic_effect` | column, period | the column affects y or the scores directly, periodically with `period` |
| `score_saturation` | score, above | the score saturates above `above` and carries no information there |
| `class_variance_differs` | score | on ordinary events the two classes' standard deviations of the score differ materially |
| `drift_over_time` | score | the class-conditional distribution of the score drifts steadily across days 1-6 |
| `sentinel_value` | column, value | this value of the column marks corrupted or invalid events |
