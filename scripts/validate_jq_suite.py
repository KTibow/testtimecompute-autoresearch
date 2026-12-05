"""Validate the jq_port case set against a real jq release and record which cases it passes.

Only cases that a released jq passes through our own comparator are graded, so every graded case is known to be
achievable and the comparator is known to accept real jq output. Writes src/ttc_autoresearch/evals/data/jq/
reference_pass.json. Usage: uv run python scripts/validate_jq_suite.py /path/to/jq-1.8.1
"""

from __future__ import annotations

import json
import subprocess
import sys

from ttc_autoresearch.evals.jq_port import COMPARE_PY, DATA, case_key, load_cases


def main() -> None:
    jq = sys.argv[1]
    version = subprocess.run([jq, "--version"], capture_output=True, text=True).stdout.strip()
    ns: dict = {}
    exec(COMPARE_PY, ns)
    eq = ns["jq_equal"]
    keep, drop = [], []
    for c in load_cases(filter_reference=False):
        try:
            p = subprocess.run([jq, "-c", c["program"]], input=c["input"], capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            drop.append(c)
            continue
        if c["kind"] == "fail":
            (keep if p.returncode != 0 else drop).append(c)
            continue
        try:
            outs = [json.loads(line) for line in p.stdout.splitlines() if line.strip()] if p.returncode == 0 else None
        except (json.JSONDecodeError, RecursionError):
            outs = None
        exp = c["expected_values"]
        ok = outs is not None and len(outs) == len(exp) and all(eq(a, b) for a, b in zip(outs, exp))
        (keep if ok else drop).append(c)
    out = {"reference": version, "kept": [case_key(c) for c in keep], "n_dropped": len(drop)}
    (DATA / "reference_pass.json").write_text(json.dumps(out, indent=0))
    print(f"{version}: kept {len(keep)} / {len(keep) + len(drop)} cases")


if __name__ == "__main__":
    main()
