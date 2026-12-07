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
