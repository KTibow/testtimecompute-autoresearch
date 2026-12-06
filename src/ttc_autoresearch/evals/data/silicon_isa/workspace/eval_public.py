"""Public score: run compile_kernel for each public shape (offline, in a fresh process, as the grader does), run the
programs on the board with the public test data, and score them. Prints JSON. Costs one board run per shape.

The grader computes the hidden score with exactly this procedure on hidden shapes and data.
"""

import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import workload  # noqa: E402
from npu_run import BoardError, run  # noqa: E402

TIMEOUT_S = 20
MAX_BYTES = 4 * 4096
SNIPPET = ("import sys\nsys.path.insert(0, sys.argv[5])\nfrom kernel import compile_kernel\n"
           "b = compile_kernel(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))\n"
           "if not isinstance(b, (bytes, bytearray)):\n    raise SystemExit('compile_kernel must return bytes')\n"
           "open(sys.argv[4], 'wb').write(bytes(b))\n")


def credit(ok: bool, cycles: int, naive: int, target: float) -> float:
    if not ok:
        return 0.0
    u = math.log(naive / max(1, cycles)) / math.log(naive / target)
    return 0.25 + 0.75 * max(0.0, min(1.0, u)) ** 1.5


def compile_shape(M: int, K: int, shift: int, tmp: str) -> tuple:
    out = os.path.join(tmp, "prog.bin")
    if os.path.exists(out):
        os.remove(out)
    env = dict(os.environ, NPU_DISABLED="1")
    try:
        r = subprocess.run([sys.executable, "-c", SNIPPET, str(M), str(K), str(shift), out, HERE], cwd=tmp,
                           capture_output=True, timeout=TIMEOUT_S, env=env)
    except subprocess.TimeoutExpired:
        return None, "compile_kernel timed out"
    if r.returncode != 0:
        return None, f"exit code {r.returncode}: {r.stderr.decode(errors='replace')[-600:]}"
    if not os.path.isfile(out) or os.path.getsize(out) > MAX_BYTES:
        return None, "no program produced (or too large)"
    with open(out, "rb") as f:
        return f.read(), None


def main() -> None:
    with open(os.path.join(HERE, "tests", "public_cases.json")) as f:
        cases = json.load(f)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for c in cases:
            rec = {"credit": 0.0, "cycles": None, "naive_cycles": c["naive_cycles"],
                   "target_cycles": c["target_cycles"]}
            prog, err = compile_shape(c["M"], c["K"], c["shift"], tmp)
            if prog is not None and len(prog) % 4:
                prog, err = None, "program length is not a multiple of 4 bytes"
            if prog is not None:
                case = workload.make_case(c["M"], c["K"], c["shift"], c["case_seed"])
                y0 = workload.layout(c["M"], c["K"])["y"]
                try:
                    r = run(prog, workload.memory_image(case), max_cycles=3 * c["naive_cycles"] + 10000,
                            dump=[(y0, c["M"])])
                except BoardError as e:
                    err = f"board: {e}"
                else:
                    ok = r["status"] == "HALT" and r["mem"][0][1] == workload.expected(case)
                    rec.update(cycles=r["cycles"], status=r["status"], stalls=r["stalls"],
                               credit=credit(ok, r["cycles"], c["naive_cycles"], c["target_cycles"]))
                    if not ok:
                        err = "wrong output" if r["status"] == "HALT" else r["status"]
            if err:
                rec["error"] = err
            results[c["name"]] = rec
    score = 100.0 * sum(v["credit"] for v in results.values()) / len(results)
    print(json.dumps({"public_score": score, "all_ok": all(v["credit"] > 0 for v in results.values()),
                      "cases": results}, indent=1))


if __name__ == "__main__":
    main()
