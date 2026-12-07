"""Public score: fit calibrate.Calibrator exactly as the grader does (fresh process, same time limits, same inputs) and
score it on data/val_local.npz. Prints JSON.

val_local is one labeled batch from the same period and traffic mix as the training history: an honest but partial
check. The hidden score uses new deployment batches (see README.md); it is NOT shown here, and neither is any
per-slice breakdown.

public_score = 100 x clip((L_base - L) / (L_base - L_best), 0, 1), with L the val_local log-loss in bits, L_base the
log-loss of baseline_calibrate.py and L_best that of the best possible calibrator on this batch.
"""

import base64
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
L_BASE = {L_BASE}
L_BEST = {L_BEST}
EPS = {EPS}
FIT_LIMIT_S = {FIT_LIMIT_S}
PREDICT_LIMIT_S = {PREDICT_LIMIT_S}

#@RUN_CODE@


def main() -> None:
    with np.load(os.path.join(HERE, "data", "val_local.npz"), allow_pickle=False) as z:
        val = {k: z[k] for k in z.files}
    n = len(val["y"])
    batch = {"key": "val", "batch_id": int(val["batch_id"][0]), "n": n,
             "scores": base64.b64encode(np.ascontiguousarray(val["scores"], dtype=np.float64).tobytes()).decode(),
             "meta": base64.b64encode(np.ascontiguousarray(val["meta"], dtype=np.float64).tobytes()).decode()}
    res = run_calibrator(HERE, [batch], FIT_LIMIT_S, PREDICT_LIMIT_S)
    out = {"public_score": 0.0, "val_local_logloss_bits": None, "val_local_ece": None, "ok": False,
           "fit_seconds": res["fit_seconds"], "predict_seconds": res["predict_seconds"]}
    p, err = decode_probs(res["results"].get("val"), n)
    if p is None:
        out["error"] = err or res["error"] or "no prediction"
        print(json.dumps(out, indent=1))
        return
    y = val["y"].astype(float)
    bad = ~np.isfinite(p)
    q = np.clip(np.where(bad, 0.5, p), EPS, 1 - EPS)
    ll = -(y * np.log2(q) + (1 - y) * np.log2(1 - q))
    ll[bad] = -np.log2(EPS)                             # a non-finite probability costs the maximum
    loss = float(ll.mean())
    bins = np.minimum((q * 10).astype(int), 9)
    ece = float(sum(abs(q[bins == b].mean() - y[bins == b].mean()) * np.mean(bins == b)
                    for b in range(10) if np.any(bins == b)))
    out.update(public_score=100.0 * min(1.0, max(0.0, (L_BASE - loss) / (L_BASE - L_BEST))),
               val_local_logloss_bits=round(loss, 6), val_local_ece=round(ece, 6), ok=not bad.any(),
               n_invalid=int(bad.sum()))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
