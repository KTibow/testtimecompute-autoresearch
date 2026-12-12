"""Where is score lost between the best artifact a run ever made and what it shipped?
A = oracle - hidden@max-public  (the public score disagrees with the objective: proxy gap)
B = hidden@max-public - shipped (the method didn't ship its own public-best: selection/bookkeeping failure)"""
import json, statistics as st, collections, sys
from pathlib import Path
M = "mv__deepseek-v4-1-flash-1017"
BAD = ("api_error", "killed", "error")
def fam(m):
    if m.startswith("reasoning_high"): return "single"
    if m.startswith(("restarts", "continue", "itemloop", "wf_scout")): return "serial"
    if m.startswith("subagents"): return "subagents"
    if m.startswith("swarm"): return "swarm"
    return None
def spearman(a, b):
    import numpy as np
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 and np.std(ra) and np.std(rb) else float("nan")
rows = collections.defaultdict(list); task_pts = collections.defaultdict(lambda: ([], []))
for d in Path("results/runs").glob(f"*__{M}__*__r*"):
    f = d / "summary.json"
    if not f.exists(): continue
    s = json.loads(f.read_text())
    if any(b in str(s.get("stop_reason", "")).lower() for b in BAD): continue
    task = d.name.split("__")[0]; fm = fam(s["method"])
    if not fm: continue
    cur = [p for p in s.get("curve", []) if p.get("valid", True) and p.get("event") != "init"]
    if not cur: continue
    best = None
    for p in cur:
        if best is None or p["public_score"] >= best["public_score"]: best = p
    oracle = max(p["hidden_score"] for p in cur); atpub = best["hidden_score"]; shipped = float(s["final_hidden_score"])
    rows[(task, fm)].append((oracle - atpub, atpub - shipped, oracle - shipped, oracle))
    task_pts[task][0].extend(p["public_score"] for p in cur); task_pts[task][1].extend(p["hidden_score"] for p in cur)
tasks = sorted({t for t, _ in rows})
print(f"{'task':22s} {'pub==hid':>8s} {'rho':>5s} | family     n   A:proxy  B:select  total   (oracle mean)")
for t in tasks:
    P, H = task_pts[t]
    eq = sum(abs(p - h) < 1e-6 for p, h in zip(P, H)) / len(P)
    rho = spearman(P, H)
    first = True
    for fm in ("single", "serial", "subagents", "swarm"):
        r = rows.get((t, fm))
        if not r: continue
        print(f"{t if first else '':22s} {(f'{eq:.0%}' if first else ''):>8s} {(f'{rho:.2f}' if first else ''):>5s} | {fm:10s} {len(r):2d}  {st.mean(x[0] for x in r):7.1f}  {st.mean(x[1] for x in r):7.1f}  {st.mean(x[2] for x in r):6.1f}   ({st.mean(x[3] for x in r):.1f})")
        first = False
