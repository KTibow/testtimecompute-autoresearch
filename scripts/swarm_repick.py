"""Submission rule for swarms without a final pick (board, notalk), prereg addendum 20.

The run submits the agent whose LAST checkpoint has the highest harness public score (no hidden information); that
checkpoint's hidden score and FINDINGS.json grade are the run's submitted scores. Usage:
    uv run python scripts/swarm_repick.py results/runs/<run_dir> [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def repick(d: Path) -> dict | None:
    s = json.loads((d / "summary.json").read_text())
    last: dict[str, dict] = {}
    for p in s.get("curve") or []:
        aid = p.get("agent_id") or ""
        if aid in ("", "init", "root"):
            continue
        if aid not in last or p["seq"] > last[aid]["seq"]:
            last[aid] = p
    if not last:
        return None
    pick = max(last.values(), key=lambda p: (p["public_score"], -p["seq"]))
    findings = None
    gp = d / "grades.jsonl"
    if gp.exists():
        for line in gp.read_text().splitlines():
            g = json.loads(line)
            if g.get("seq") == pick["seq"]:
                findings = (g.get("details") or {}).get("findings")
                break
    out = {"run": d.name, "agent": pick["agent_id"], "seq": pick["seq"], "public": pick["public_score"],
           "hidden": pick["hidden_score"], "n_agents": len(last),
           "recorded_final_hidden": s.get("final_hidden_score")}
    if findings is not None:
        out["findings_present"] = bool(findings.get("present"))
        out["net"] = float(findings.get("net") or 0.0) if findings.get("present") else 0.0
        out["findings"] = float(findings.get("findings_score") or 0.0) if findings.get("present") else 0.0
    return out


if __name__ == "__main__":
    for a in sys.argv[1:]:
        print(json.dumps(repick(Path(a))))
