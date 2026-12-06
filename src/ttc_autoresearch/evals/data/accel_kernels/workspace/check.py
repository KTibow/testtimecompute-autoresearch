"""Run kernels and show per-case correctness, cycles, credit and where the cycles went.

  python3 check.py                       # every kernel on the public cases
  python3 check.py fir gemv              # just these kernels
  python3 check.py fir --shape n=256,T=1 --seed 7   # your own shape (any valid shape; no credit shown)
  python3 check.py gemm --file my.s      # an alternative source file
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from kestrel.asm import assemble  # noqa: E402
from kestrel.kernels import KERNELS, case_credit, make_case, max_cycles_for, read_solution, run_case  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kernels", nargs="*")
    ap.add_argument("--shape", help="comma-separated key=value params, e.g. m=16,n=64 (spmv also takes nnz_max; "
                                    "some kernels take vals=small|mid|full|skew|uniform)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--file", help="assembly file to use instead of solutions/<kernel>.s")
    a = ap.parse_args()
    names = a.kernels or list(KERNELS)
    with open(os.path.join(HERE, "tests", "public_cases.json")) as f:
        public = json.load(f)
    for k in names:
        if k not in KERNELS:
            sys.exit(f"unknown kernel {k!r}; kernels: {', '.join(KERNELS)}")
        src = read_solution(a.file or os.path.join(HERE, "solutions", f"{k}.s"))
        print(f"== {k}: {KERNELS[k].doc.splitlines()[0]}")
        if src is None:
            print("   missing source")
            continue
        try:
            bundles, _ = assemble(src)
        except Exception as e:  # noqa: BLE001
            print(f"   assembler error: {e}")
            continue
        print(f"   {len(bundles)} bundles")
        if a.shape:
            params = {}
            for kv in a.shape.split(","):
                key, val = kv.split("=")
                params[key.strip()] = val.strip() if key.strip() == "vals" else int(val)
            cases = [{"kernel": k, "params": params, "seed": a.seed, "naive_cycles": None, "target_cycles": None}]
        else:
            cases = [c for c in public if c["kernel"] == k]
        for c in cases:
            case = make_case(k, c["params"], c["seed"])
            limit = max_cycles_for(c["naive_cycles"]) if c["naive_cycles"] else 50_000_000
            r = run_case(bundles, case, limit)
            line = f"   {json.dumps(c['params'])}: "
            if r["ok"]:
                line += f"OK  cycles={r['cycles']}"
                if c["naive_cycles"]:
                    cr = case_credit(r["cycles"], c["naive_cycles"], c["target_cycles"])
                    line += f" (naive {c['naive_cycles']}, target {c['target_cycles']}) credit={cr:.3f}"
            else:
                line += f"FAIL {r['error']}"
            print(line)
            if r.get("stalls") is not None:
                print(f"      bundles executed={r.get('bundles')} stall cycles: {r['stalls']}")


if __name__ == "__main__":
    main()
