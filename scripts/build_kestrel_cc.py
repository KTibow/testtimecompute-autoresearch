"""Calibrate the kestrel_cc task: compile every public and hidden program with the starter compiler (naive), the
reference optimising compiler (ref) and its partial-optimisation rungs (the score ladder), run them on the program's
case with the pristine simulator, and write src/ttc_autoresearch/evals/data/kestrel_cc/calibration.json.

  uv run python scripts/build_kestrel_cc.py            # fails loudly if any compiler output is wrong

Host-only: the reference compiler (data/kestrel_cc/ref_cc) never enters an agent workspace.
"""

from __future__ import annotations

import json
import math
import sys
import time

from ttc_autoresearch.evals import kestrel_cc as T

sys.path.insert(0, str(T.WS))
sys.path.insert(0, str(T.DATA))

import ref_cc  # noqa: E402
from cc.codegen import generate  # noqa: E402
from kestrel.harness import case_credit, make_case, run_case  # noqa: E402
from kestrel.lang import parse  # noqa: E402

RUNGS = {
    "scalar_sched": dict(vectorize=False, unroll=False, dma=False, licm=False),
    "scalar_sched_unroll": dict(vectorize=False, dma=False, licm=False),
    "vec_only": dict(unroll=False, sched=False, dma=False, licm=False),
    "vec_sched": dict(unroll=False, dma=False, licm=False),
    "vec_sched_unroll": dict(dma=False, licm=False),
    "vec_sched_unroll_licm": dict(dma=False),
}


def main() -> None:
    cal: dict[str, dict] = {}
    bad = 0
    t0 = time.time()
    sets = {"public": T.public_programs(), "hidden": T.hidden_programs()}
    for kind, progs in sets.items():
        for p in progs:
            src = p["source"]
            case = make_case(src, p["seed"])
            row: dict = {"hash": T.source_hash(src), "set": kind}
            nv = run_case(generate(parse(src)), case, 50_000_000)
            if not nv["ok"]:
                print("NAIVE FAILED", p["name"], nv["error"], file=sys.stderr)
                bad += 1
            row["naive"] = nv["cycles"]
            tc = time.time()
            asm = ref_cc.compile_program(src)
            row["ref_compile_s"] = round(time.time() - tc, 2)
            r = run_case(asm, case, 50_000_000)
            if not r["ok"]:
                print("REFERENCE FAILED", p["name"], r["error"], file=sys.stderr)
                bad += 1
            row["ref"] = r["cycles"]
            row["target"] = int(T.TARGET_FACTOR * row["ref"])
            rungs = {}
            for rung, flags in RUNGS.items():
                rr = run_case(ref_cc.compile_program(src, **flags), case, 50_000_000)
                if not rr["ok"]:
                    print("RUNG FAILED", rung, p["name"], rr["error"], file=sys.stderr)
                    bad += 1
                rungs[rung] = rr["cycles"]
            row["rungs"] = rungs
            cal[p["name"]] = row
            print(f"{kind:6s} {p['name']:14s} naive={row['naive']:7d} ref={row['ref']:6d} "
                  f"x{row['naive'] / row['ref']:5.1f}  " + " ".join(f"{k}={v}" for k, v in rungs.items()),
                  flush=True)
    if bad:
        sys.exit(f"{bad} failures; calibration NOT written")
    T.CALIBRATION.write_text(json.dumps(cal, indent=1, sort_keys=True) + "\n")
    print(f"wrote {T.CALIBRATION} ({len(cal)} programs) in {time.time() - t0:.0f}s")
    # the score ladder (100 x mean credit) per set
    for kind in sets:
        rows = [cal[p["name"]] for p in sets[kind]]
        print(f"\nladder ({kind}, {len(rows)} programs):  naive=10.0")
        for rung in [*RUNGS, "ref"]:
            cr = [case_credit(r["rungs"][rung] if rung != "ref" else r["ref"], r["naive"], r["target"])
                  for r in rows]
            print(f"  {rung:24s} {100 * sum(cr) / len(cr):6.1f}")
        geo = math.exp(sum(math.log(r["naive"] / r["ref"]) for r in rows) / len(rows))
        print(f"  reference geomean speedup over naive: {geo:.1f}x")


if __name__ == "__main__":
    main()
