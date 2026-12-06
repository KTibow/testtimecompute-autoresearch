"""In-jail scenario runner for the kv_autopsy host grader (host-provided; never part of the agent workspace).

stdin: one JSON object {"nonce": str, "budget_s": float, "specs": [spec, ...]}. Runs every spec against
./kv_engine with the pristine ./sim, and writes one line per scenario to the original stdout:
    <nonce> <json {"i": idx, "name": ..., "history": ..., "metrics": ...}>
Engine code cannot write to that stream (stdout is redirected while it runs) and does not know the nonce.
"""

import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    job = json.loads(sys.stdin.read())
    sys.stdin.close()
    nonce = job["nonce"]
    out = os.fdopen(os.dup(1), "w")
    sys.path.insert(0, HERE)
    from sim.loader import EngineLoader, read_sources
    from sim.scenarios import run_scenario

    sink = io.StringIO()
    sys.stdout = sink
    sys.stderr = sink
    try:
        loader = EngineLoader(read_sources(os.path.join(HERE, "kv_engine")))
    except Exception as e:  # noqa: BLE001
        out.write(f"{nonce} " + json.dumps({"i": -1, "error": type(e).__name__}) + "\n")
        out.flush()
        return
    for i, spec in enumerate(job["specs"]):
        try:
            res = run_scenario(spec, loader, wall_budget_s=float(job.get("budget_s", 12.0)))
        except Exception as e:  # noqa: BLE001
            res = {"name": spec.get("name"), "history": {}, "metrics": {"timeout": True, "error": type(e).__name__}}
        res["i"] = i
        sink.seek(0)
        sink.truncate()
        out.write(f"{nonce} " + json.dumps(res, separators=(",", ":")) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
