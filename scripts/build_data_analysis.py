"""Rebuild the data_analysis fingerprint and cross-check the reference answers against the independent solver.

Usage: uv run python scripts/build_data_analysis.py [--no-crosscheck] [--workspace DIR]

1. Regenerates the world + export uncached and writes src/ttc_autoresearch/evals/data/data_analysis/fingerprint.json
   (sha256 of every generated file and of the reference answers; tests/test_data_analysis.py checks it).
2. Materialises the agent workspace and runs scripts/data_analysis_crosscheck.py (independent raw-file solver) on it,
   then reports per-area agreement with the reference answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from ttc_autoresearch.evals import data_analysis as da

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-crosscheck", action="store_true")
    ap.add_argument("--workspace", default=None)
    args = ap.parse_args()
    t0 = time.time()
    files, answers, meta = da.build(use_cache=False)
    fp = {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())}
    fp["answers"] = hashlib.sha256(json.dumps(answers, sort_keys=True).encode()).hexdigest()
    (da.DATA / "fingerprint.json").write_text(json.dumps(fp, indent=1) + "\n")
    raw = sum(len(v) for v in files.values())
    print(f"generated {len(files)} files ({raw / 1e6:.1f} MB as shipped) in {time.time() - t0:.1f}s; meta={meta}")
    if args.no_crosscheck:
        return
    task = da.DataAnalysisTask()
    ws = Path(args.workspace or tempfile.mkdtemp(prefix="da_ws_"))
    for k, v in task.starter_files().items():
        p = ws / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(v if isinstance(v, bytes) else v.encode())
    out = ws / "crosscheck_answers.json"
    t1 = time.time()
    subprocess.run([sys.executable, str(ROOT / "scripts" / "data_analysis_crosscheck.py"), str(ws), str(out)],
                   check=True)
    ns: dict = {}
    exec(da.GRADING_PY, ns)
    cross = json.loads(out.read_text())
    res = ns["score"](task.questions, task.answers, cross)
    by_area, ok_area = Counter(), Counter()
    for q in task.questions:
        by_area[q["area"]] += 1
        ok_area[q["area"]] += res[q["id"]]
    print(f"crosscheck ran in {time.time() - t1:.1f}s; agreement {sum(res.values())}/{len(res)}")
    for a in sorted(by_area):
        print(f"  {a:14s} {ok_area[a]}/{by_area[a]}")
    for q in task.questions:
        if not res[q["id"]]:
            print(f"  DISAGREE {q['id']}: reference={json.dumps(task.answers[q['id']])[:200]} "
                  f"crosscheck={json.dumps(cross.get(q['id']))[:200]}")


if __name__ == "__main__":
    main()
