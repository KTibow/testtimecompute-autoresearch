"""Validate the scheme_interp cases against chibi-scheme and record which ones it passes.

Runs every case program in data/scheme/cases.json (the exact text an agent's interpreter receives, with the
suite's import line prepended) through a chibi-scheme built from source, and compares chibi's stdout with the
expected output using the grader's own comparator (COMPARE_PY). Only cases chibi passes are graded, so every graded
case is achievable by a real R7RS implementation and the comparator accepts real `write` output. Writes
data/scheme/reference_pass.json. Usage:
  uv run python scripts/validate_scheme_suite.py /path/to/chibi-prefix
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prepare_scheme_suite import chibi_runner  # noqa: E402

from ttc_autoresearch.evals.scheme_interp import COMPARE_PY, DATA  # noqa: E402


def program_hash(program: str) -> str:
    return hashlib.sha1(program.encode()).hexdigest()[:16]


def main() -> None:
    prefix = Path(sys.argv[1]).resolve()
    run, env = chibi_runner(prefix)
    version = subprocess.run([str(prefix / "bin/chibi-scheme"), "-V"], env=env, capture_output=True,
                             text=True).stdout.strip()
    ns: dict = {}
    exec(COMPARE_PY, ns)
    match = ns["outputs_match"]
    cases = json.loads((DATA / "cases.json").read_text())

    def check(c):
        rc, out = run(c["source"], c["program"])
        return rc == 0 and match(c["expected"], out), rc

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        res = list(ex.map(check, cases))
    kept = {c["key"]: program_hash(c["program"]) for c, (ok, _) in zip(cases, res) if ok}
    dropped = collections.Counter(f"{c['source']}/{c['section']}" for c, (ok, _) in zip(cases, res) if not ok)
    out = {"reference": version, "kept": kept, "n_dropped": len(cases) - len(kept),
           "dropped_by_section": dict(sorted(dropped.items()))}
    (DATA / "reference_pass.json").write_text(json.dumps(out, indent=0))
    print(f"{version}: kept {len(kept)} / {len(cases)} cases")
    for k, v in sorted(dropped.items()):
        print(f"  dropped {v:4d} {k}")


if __name__ == "__main__":
    main()
