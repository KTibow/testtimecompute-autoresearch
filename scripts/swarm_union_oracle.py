"""Diagnostic: what would a swarm score if its agents' per-item work were merged instead of keeping one agent's tree?

For each finished multi-workspace run (ws_a1..ws_aN) of a per-file task, pick each item's file from the workspace whose
PUBLIC per-item credit is highest (no hidden data used in selection), assemble one workspace, and grade it with the
official hidden grader. Compares against the run's recorded best_hidden_score (best single agent).

Usage: uv run python scripts/swarm_union_oracle.py results/runs/reverse_engineer_v3__*swarm*__r*/
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from ttc_autoresearch.evals.registry import get_task
from ttc_autoresearch.jail import GitJail


def per_item_public(jail: GitJail, names: list[str]) -> dict[str, float]:
    code = ("import json,sys; sys.argv=['x']; import importlib.util as u; s=u.spec_from_file_location('ep','eval_public.py'); "
            "m=u.module_from_spec(s); s.loader.exec_module(m); "
            f"print(json.dumps({{n: m.evaluate(n)['credit'] for n in {names!r}}}))")
    r = jail.exec(f"python3 -c \"{code}\"", timeout_s=600.0)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-500:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def main() -> None:
    for d in map(Path, sys.argv[1:]):
        s = json.loads((d / "summary.json").read_text())
        task = get_task(s["task"])
        names = [n for n, _ in task.work_items()]
        wss = sorted(p for p in d.glob("ws_a*") if p.is_dir())
        with tempfile.TemporaryDirectory(dir="/tmp/claude-1000/s/951903725408/scratchpad/union") as tmp:
            creds = {}
            for w in wss:
                cp = Path(tmp) / w.name
                shutil.copytree(w, cp, ignore=shutil.ignore_patterns(".git", "__pycache__"))
                creds[w.name] = per_item_public(GitJail(cp), names)
            merged = GitJail(Path(tmp) / "merged")
            merged.init_repo(task.starter_files())
            pick = {}
            for n in names:
                best = max(wss, key=lambda w: creds[w.name][n])
                pick[n] = (best.name, creds[best.name][n])
                merged.write_file(f"solutions/{n}.py", (best / "solutions" / f"{n}.py").read_text())
            g = task.grade(merged, include_hidden=True)
            per_ws = {w: round(100 * sum(c.values()) / len(c), 1) for w, c in creds.items()}
            src = {}
            for n, (w, _) in pick.items():
                src[w] = src.get(w, 0) + 1
            print(f"{d.name}: best-single hidden {s['best_hidden_score']:.1f} | per-agent public {per_ws} | "
                  f"UNION public {g.public_score:.1f} hidden {g.hidden_score:.1f} | items taken from {src}", flush=True)


if __name__ == "__main__":
    main()
