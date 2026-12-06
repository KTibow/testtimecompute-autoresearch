"""Calibrate the accel_kernels task: run the naive / quick / strong reference solutions on every public and hidden
case with the pristine simulator and write src/ttc_autoresearch/evals/data/accel_kernels/calibration.json.

  uv run python scripts/accel_kernels_refs.py     # regenerate refs/quick and refs/strong
  uv run python scripts/build_accel_kernels.py    # calibrate (fails loudly if any reference is wrong)
"""

from __future__ import annotations

import json
import math
import sys

from ttc_autoresearch.evals import accel_kernels as T


def main() -> None:
    K = T.kestrel().kernels
    refs = {w: {k: (T.DATA / "refs" / w / f"{k}.s").read_text() for k in T.KERNEL_NAMES}
            for w in ("naive", "quick", "strong")}
    cal: dict[str, dict[str, int]] = {}
    bad = 0
    for k, p, s in T.PUBLIC_CASES + T.hidden_cases():
        case = K.make_case(k, p, s)
        row = {}
        for w in ("naive", "quick", "strong"):
            r = K.run_case(refs[w][k], case, 50_000_000)
            if not r["ok"]:
                print("REFERENCE FAILED", w, k, p, r["error"], file=sys.stderr)
                bad += 1
            row[w] = r["cycles"]
        row["target"] = int(T.TARGET_FACTOR * row["strong"])
        u = math.log(row["naive"] / row["quick"]) / math.log(row["naive"] / row["target"])
        print(f"{k:10s} {json.dumps(p):45s} naive={row['naive']:7d} quick={row['quick']:6d} "
              f"strong={row['strong']:6d} u_quick={u:.2f}")
        cal[T.case_id(k, p, s)] = row
    if bad:
        sys.exit(1)
    T.CALIBRATION.write_text(json.dumps(cal, indent=1, sort_keys=True) + "\n")
    print("wrote", T.CALIBRATION, len(cal), "cases")


if __name__ == "__main__":
    main()
