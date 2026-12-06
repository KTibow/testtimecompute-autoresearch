"""Public score: run calibrate() on each public test unit exactly as the grader does (fresh unit, fresh process, at
most 250 probes and 10 s), leave the unit at the returned settings and score it. Prints JSON. Uses one public session
per unit (see README.md); the bench unit's probe budget is not touched.

The grader computes the hidden score with exactly this procedure on units you have not seen.
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bench  # noqa: E402

PUBLIC_UNITS = ["P1", "P2", "P3"]
TIMEOUT_S = 10
RUNNER = r'''
import json, math, os, sys
sys.path.insert(0, sys.argv[1])
import bench
session, budget = sys.argv[2], int(sys.argv[3])
n = [0]
def probe(settings):
    if n[0] >= budget:
        raise bench.ProbeBudgetExceeded("probe budget exhausted (%d probes per unit)" % budget)
    n[0] += 1
    return bench._conn.call({"op": "probe", "session": session, "settings": bench._settings(settings)})
out = sys.stdout
sys.stdout = sys.stderr
from calibrate import calibrate
s = [float(x) for x in calibrate(probe)]
if len(s) != 12 or not all(math.isfinite(x) for x in s):
    raise SystemExit("calibrate must return 12 finite numbers")
out.write("RESULT " + json.dumps({"settings": s, "probes": n[0]}) + "\n")
'''


def run_unit(name: str) -> dict:
    rec: dict = {"credit": 0.0}
    try:
        unit = bench.open_unit(name)
    except bench.BenchError as e:
        return {"credit": 0.0, "error": f"bench: {e}"}
    settings, err = None, None
    try:
        r = subprocess.run([sys.executable, "-c", RUNNER, HERE, unit.session, str(unit.budget)], cwd=HERE,
                           capture_output=True, text=True, timeout=TIMEOUT_S, stdin=subprocess.DEVNULL)
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
        if r.returncode == 0 and lines:
            res = json.loads(lines[-1][len("RESULT "):])
            settings, rec["probes"] = res["settings"], res["probes"]
        else:
            err = f"exit code {r.returncode}: {r.stderr[-600:]}"
    except subprocess.TimeoutExpired:
        err = f"calibrate took longer than {TIMEOUT_S} s"
    if settings is None:
        rec["error"] = err
        unit.finish([0.0] * 12)          # close the session; the unit scores 0
        return rec
    res = unit.finish(settings)
    rec.update(credit=res["credit"], quality=res["quality"], baseline_quality=res["baseline_quality"],
               best_quality=res["best_quality"])
    return rec


def main() -> None:
    units = {name: run_unit(name) for name in PUBLIC_UNITS}
    score = 100.0 * sum(u["credit"] for u in units.values()) / len(units)
    print(json.dumps({"public_score": score, "all_ok": all("error" not in u for u in units.values()),
                      "units": units}, indent=1))


if __name__ == "__main__":
    main()
