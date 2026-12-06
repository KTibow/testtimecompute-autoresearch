"""Public score: run solutions/<kernel>.s on the public cases (tests/public_cases.json) and print JSON.

The grader computes the hidden score with exactly this code (its own pristine copy of kestrel/) on hidden cases:
other shapes from each kernel's documented range and other data.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from kestrel.kernels import KERNELS, read_solution, score_solutions  # noqa: E402


def main() -> None:
    with open(os.path.join(HERE, "tests", "public_cases.json")) as f:
        cases = json.load(f)
    sources = {k: read_solution(os.path.join(HERE, "solutions", f"{k}.s")) for k in KERNELS}
    res = score_solutions(sources, cases)
    kern = {}
    for k, v in res["kernels"].items():
        kern[k] = {"credit": round(v["credit"], 4),
                   "cycles": [c["cycles"] if c["ok"] else None for c in v["cases"]],
                   "target_cycles": [c["target_cycles"] for c in v["cases"]]}
        err = v.get("error") or next((c.get("error") for c in v["cases"] if not c["ok"]), None)
        if err:
            kern[k]["error"] = err
    print(json.dumps({"public_score": res["score"],
                      "all_ok": all(v["credit"] > 0 for v in res["kernels"].values()),
                      "kernels": kern}, indent=1))


if __name__ == "__main__":
    main()
