"""Task 6c: superopt v3 -- superopt_v2 kernels/scoring plus the standard `eval_public.py` the harness expects.

Why v3 (2026-12-05): the harness hard-wires `python3 eval_public.py` (system prompt, subagent reports, board
artifact verification, restarts). v2 lacked it, so swarm artifacts would verify as 0.0. Kernels, tests and
credit are identical to v2.
"""

from __future__ import annotations

from ttc_autoresearch.evals.superopt_v2 import SuperoptV2Task

EVAL_PUBLIC_SO_PY = r'''"""Public evaluator: correctness on public tests + credit per kernel. Prints JSON (same formula as check.py)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check import check
from spec import KERNELS


def main():
    rows = {}
    for name in KERNELS:
        c, line = check(name)
        rows[name] = {"credit": round(c, 4), "status": line.split()[1] if len(line.split()) > 1 else "?"}
    print(json.dumps({
        "public_score": round(100 * sum(r["credit"] for r in rows.values()) / len(rows), 2),
        "all_ok": all(r["status"] == "ok" for r in rows.values()),
        "kernels": rows,
    }))


if __name__ == "__main__":
    main()
'''


class SuperoptV3Task(SuperoptV2Task):
    name = "superopt_v3"
    description = "Shortest correct branch-free sequences for 16 open-ended arithmetic kernels; standard eval_public.py."

    def work_items(self) -> list[tuple[str, str]]:
        """16 independent kernels, one file each (prereg addendum 5, 2026-12-07: third coverage task for itemloop)."""
        names = sorted(p[len("kernels/"):-len(".s")] for p in self.starter_files()
                       if p.startswith("kernels/") and p.endswith(".s"))
        return [(k, f"kernel `{k}`: `kernels/{k}.s` (spec in `spec.py`; `python3 check.py` shows its credit)")
                for k in names]

    def starter_files(self) -> dict[str, str | bytes]:
        files = super().starter_files()
        files["eval_public.py"] = EVAL_PUBLIC_SO_PY
        files["README.md"] = files["README.md"].replace(
            "- `python3 check.py` (or `python3 check.py udiv7 isqrt16`) runs the public tests and prints credits.",
            "- `python3 check.py` (or `python3 check.py udiv7 isqrt16`) runs the public tests and prints credits;\n"
            "  `python3 eval_public.py` prints the public score as JSON.",
        )
        return files
