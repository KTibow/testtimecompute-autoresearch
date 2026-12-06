"""Public score: compile every public program with `python3 compile.py` (as the grader does) and score it on the
public cases (tests/public_cases.json). Prints JSON.

The grader computes the hidden score with exactly this procedure (and its own pristine copy of kestrel/) on hidden
programs and data.
"""

import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from kestrel.harness import read_text_file, score_programs  # noqa: E402

TIMEOUT_S = 20


def compile_file(src_path: str, out_dir: str) -> tuple[str | None, str | None]:
    """Run the compiler on one file. Returns (assembly or None, error or None)."""
    out = os.path.join(out_dir, "out.s")
    if os.path.exists(out):
        os.remove(out)
    try:
        r = subprocess.run([sys.executable, "compile.py", src_path, out], cwd=HERE, capture_output=True,
                           timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return None, "compile timed out"
    if r.returncode != 0:
        return None, f"compiler exit code {r.returncode}: {r.stderr.decode(errors='replace')[-600:]}"
    asm = read_text_file(out)
    return asm, None if asm is not None else "compiler wrote no output file (or more than 1 MiB)"


def main() -> None:
    with open(os.path.join(HERE, "tests", "public_cases.json")) as f:
        cases = json.load(f)
    asm, errors = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for c in cases:
            path = os.path.join(HERE, "programs", c["name"] + ".kl")
            with open(path) as f:
                c["source"] = f.read()
            asm[c["name"]], err = compile_file(path, tmp)
            if err:
                errors[c["name"]] = err
    res = score_programs(asm, cases, errors)
    progs = {}
    for name, v in res["programs"].items():
        progs[name] = {"credit": round(v["credit"], 4), "cycles": v["cycles"], "naive_cycles": v["naive_cycles"],
                       "target_cycles": v["target_cycles"]}
        if v.get("error"):
            progs[name]["error"] = v["error"]
    print(json.dumps({"public_score": res["score"],
                      "all_ok": all(v["credit"] > 0 for v in res["programs"].values()),
                      "programs": progs}, indent=1))


if __name__ == "__main__":
    main()
