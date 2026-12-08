"""Public score: run recommend() on each qualification lot P1-P6 exactly as the grader does (fresh process per lot,
at most 20 s, lot descriptor from data/public_lots.json), then ask the lab to evaluate the recipes. Prints JSON.

Each evaluation of a new set of recipes uses one of the project's public evaluations (see README.md); evaluating the
same recipes again is free. The grader computes the hidden score with exactly this procedure on lots you have not
seen. No reactor runs are used.
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lab  # noqa: E402

TIMEOUT_S = 20
RUNNER = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
lot = json.loads(sys.stdin.read())
out = sys.stdout
sys.stdout = sys.stderr
from recipe import recommend
r = recommend(lot)
r = {str(k): (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in dict(r).items()}
out.write("RECIPE " + json.dumps(r) + "\n")
'''


def run_lot(lot: dict) -> tuple[dict | None, str]:
    try:
        r = subprocess.run([sys.executable, "-c", RUNNER, HERE], input=json.dumps(lot), cwd=HERE,
                           capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return None, f"recommend took longer than {TIMEOUT_S} s"
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("RECIPE ")]
    if r.returncode != 0 or not lines:
        return None, f"exit code {r.returncode}: {r.stderr[-600:]}"
    return json.loads(lines[-1][len("RECIPE "):]), ""


def main() -> None:
    with open(os.path.join(HERE, "data", "public_lots.json")) as f:
        lots = json.load(f)
    recipes, errors = {}, {}
    for lot in lots:
        rec, err = run_lot(lot)
        recipes[lot["name"]] = rec
        if err:
            errors[lot["name"]] = err
    try:
        res = lab.evaluate(recipes)
    except lab.LabError as e:
        print(json.dumps({"public_score": -1.0, "all_ok": False, "error": str(e), "errors": errors}, indent=1))
        return
    print(json.dumps({"public_score": res["public_score"], "all_ok": not errors, "lots": res["lots"],
                      "public_evals_left": res["public_evals_left"], "errors": errors, "recipes": recipes},
                     indent=1))


if __name__ == "__main__":
    main()
