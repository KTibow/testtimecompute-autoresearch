"""Compile and run programs; show correctness, cycles, credit and where the cycles went.

  python3 check.py                         # every public program
  python3 check.py matmul_1 scan_1         # just these public programs
  python3 check.py matmul_1 --asm          # ... and print the generated assembly
  python3 check.py --file my.kl --seed 3   # any KL program (random inputs in the declared ranges; compared with the
                                           # starter compiler's cycle count, no credit shown)
"""

import argparse
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from eval_public import compile_file  # noqa: E402
from kestrel.harness import case_credit, make_case, max_cycles_for, run_case  # noqa: E402


def report(name: str, src: str, path: str, seed: int, naive: int | None, target: int | None, show_asm: bool,
           tmp: str) -> None:
    asm, err = compile_file(path, tmp)
    print(f"== {name}")
    if asm is None:
        print(f"   COMPILE FAILED: {err}")
        return
    if show_asm:
        print(asm)
    try:
        case = make_case(src, seed)
    except Exception as e:  # noqa: BLE001
        print(f"   cannot build a test case: {e}")
        return
    if naive is None:
        from cc.codegen import generate
        from kestrel.lang import parse
        naive = run_case(generate(parse(src)), case, 50_000_000)["cycles"]
    r = run_case(asm, case, max_cycles_for(naive))
    if r["ok"]:
        line = f"   OK  cycles={r['cycles']} naive={naive}"
        if target:
            line += f" target={target} credit={case_credit(r['cycles'], naive, target):.3f}"
        else:
            line += f" speedup={naive / r['cycles']:.2f}x"
        print(line)
    else:
        print(f"   FAIL {r['error']}")
    if r.get("stalls") is not None:
        print(f"      bundles executed={r.get('bundles')} stall cycles: {r['stalls']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("programs", nargs="*")
    ap.add_argument("--file", help="a KL program to compile and run instead of the public programs")
    ap.add_argument("--seed", type=int, default=12345, help="input data seed for --file")
    ap.add_argument("--asm", action="store_true", help="print the generated assembly")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if a.file:
            with open(a.file) as f:
                src = f.read()
            report(a.file, src, os.path.abspath(a.file), a.seed, None, None, a.asm, tmp)
            return
        with open(os.path.join(HERE, "tests", "public_cases.json")) as f:
            cases = {c["name"]: c for c in json.load(f)}
        names = a.programs or list(cases)
        for n in names:
            if n not in cases:
                sys.exit(f"unknown program {n!r}; public programs: {', '.join(cases)}")
            c = cases[n]
            path = os.path.join(HERE, "programs", n + ".kl")
            with open(path) as f:
                src = f.read()
            report(n, src, path, c["seed"], c["naive_cycles"], c["target_cycles"], a.asm, tmp)


if __name__ == "__main__":
    main()
