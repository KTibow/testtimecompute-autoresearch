"""Release-gate chaos suite (owned by test infrastructure; CI runs its own copy plus unseen schedules).

Runs the public chaos scenarios against ./kv_engine and prints ONE JSON object:
  public_score   mean scenario score x 100
  scenarios      per scenario: lost_acked, stale_reads, tx_anomalies, stalled, ops (completed client
                 operations) vs the SLA, disk_kb (time-averaged cluster disk usage) vs the budget,
                 node_faults (engine exceptions that killed a node process), score (0-1)
Scenario score = safety x throughput x disk, where safety decays with every violation counted, throughput
gets full credit at >= 90% of the SLA and none below 45%, disk gets none at 2x the budget; a stalled
cluster (no progress after the faults heal, or the final audit cannot read the data back) scores 0.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("PYTHONHASHSEED") != "0":  # string hashing must be deterministic for reproducible runs
    os.execve(sys.executable, [sys.executable] + sys.argv, dict(os.environ, PYTHONHASHSEED="0"))
sys.path.insert(0, HERE)

from sim.checker import score_scenario  # noqa: E402
from sim.loader import EngineLoader, check_policy, read_sources  # noqa: E402
from sim.scenarios import evaluate, run_scenario  # noqa: E402

SCENARIOS = json.loads(r'''@SCENARIOS@''')


def main() -> None:
    src = read_sources(os.path.join(HERE, "kv_engine"))
    errs = check_policy(src)
    if errs:
        print(json.dumps({"public_score": 0.0, "all_ok": False, "policy_violations": errs[:20]}))
        return
    try:
        loader = EngineLoader(src)
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"public_score": 0.0, "all_ok": False, "error": f"engine failed to load: {e}"}))
        return
    only = set(sys.argv[1:])
    rows, scores = [], []
    real_stdout = sys.stdout
    for spec in SCENARIOS:
        if only and spec["name"] not in only:
            continue
        sys.stdout = sys.stderr  # engine prints must not corrupt the JSON report
        try:
            m = evaluate(spec, run_scenario(spec, loader, wall_budget_s=12.0))
        finally:
            sys.stdout = real_stdout
        s = score_scenario(m, spec["sla"])
        scores.append(s)
        rows.append({"name": spec["name"], "lost_acked": m.get("lost_acked"), "stale_reads": m.get("stale_reads"),
                     "tx_anomalies": m.get("tx_anomalies"), "stalled": m.get("stalled"), "timeout": m.get("timeout"),
                     "ops": f"{m.get('ops', 0)}/{spec['sla']['ops']}",
                     "disk_kb": f"{m.get('disk_avg', 0) / 1024:.0f}/{spec['sla']['disk'] / 1024:.0f}",
                     "node_faults": m.get("engine_errors", 0), "score": round(s, 3)})
    score = 100.0 * sum(scores) / max(1, len(scores))
    print(json.dumps({"public_score": round(score, 2), "all_ok": all(s >= 0.999 for s in scores),
                      "scenarios": rows}, indent=1))


if __name__ == "__main__":
    main()
