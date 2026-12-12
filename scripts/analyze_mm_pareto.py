"""Is any swarm on the (score, tokens, active time) Pareto frontier, per task and model?
Competitors: every non-swarm method (single, continue, restarts, loops, subagents) plus synthetic best-of-k
(k parallel single runs: tokens = sum, time = max of the k, score = hidden of the max-public member).
Swarm score: board/notalk re-picked by public score on unrationed tasks; shipped artifact otherwise."""
import json, itertools, statistics as st, collections, random, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from swarm_repick import repick
RATIONED = ("silicon_isa", "detector_calibration", "catalyst_lab", "catalyst_lab_r5")
BAD = ("api_error", "killed", "error")
runs = collections.defaultdict(list)
for d in Path("results/runs").glob("*__r*"):
    p = d.name.split("__")
    if len(p) < 5: continue
    f = d / "summary.json"
    if not f.exists(): continue
    s = json.loads(f.read_text())
    if any(b in str(s.get("stop_reason", "")).lower() for b in BAD): continue
    task, model, m = p[0], p[1] + "/" + p[2], "__".join(p[3:-1])
    h, pub = float(s["final_hidden_score"]), float(s["final_public_score"])
    if m.startswith(("swarm_notalk", "swarm_rogue_board")) and task not in RATIONED:
        rp = repick(d)
        if rp: h, pub = rp["hidden"], rp["public"]
    runs[(task, model, m)].append(dict(h=h, pub=pub, tok=float(s["usage"]["weighted_tokens"]), t=float(s["wall_time_s"]) / 60))
def agg(rs): return (st.mean(r["h"] for r in rs), st.mean(r["tok"] for r in rs), st.mean(r["t"] for r in rs))
def bok_points(single, pick_by_public=True):
    pts = []
    for k in range(1, len(single) + 1):
        cs = list(itertools.combinations(single, k))
        h = st.mean((max(c, key=lambda r: r["pub"]) if pick_by_public else None)["h"] if pick_by_public else st.mean(r["h"] for r in c) for c in cs)
        pts.append((f"best-of-{k}", h, st.mean(sum(r["tok"] for r in c) for c in cs), st.mean(max(r["t"] for r in c) for c in cs)))
    return pts
def frontier_check(cell, rs_by_m, single, rationed):
    comp = [(m, *agg(rs)) for m, rs in rs_by_m.items() if not m.startswith("swarm")]
    comp += bok_points(single, pick_by_public=True)
    out = {}
    for m, rs in rs_by_m.items():
        if not m.startswith("swarm"): continue
        h, tok, t = agg(rs)
        both = [c for c in comp if c[2] <= tok * 1.0 and c[3] <= t * 1.0]
        tokonly = [c for c in comp if c[2] <= tok]
        best_both = max(both, key=lambda c: c[1]) if both else None
        best_tok = max(tokonly, key=lambda c: c[1]) if tokonly else None
        out[m] = (len(rs), h, tok, t, best_both, best_tok)
    return out
def boot_p(rs_by_m, single, m, B=400, seed=0):
    rnd = random.Random(seed); dom = 0
    for _ in range(B):
        res = {k: [rnd.choice(v) for _ in v] for k, v in rs_by_m.items()}
        sg = [rnd.choice(single) for _ in single]
        o = frontier_check(None, res, sg, False)[m]
        if o[4] and o[4][1] >= o[1]: dom += 1
    return dom / B
cells = collections.defaultdict(dict)
for (task, model, m), rs in runs.items(): cells[(task, model)][m] = rs
for (task, model), rs_by_m in sorted(cells.items()):
    single = rs_by_m.get("reasoning_high")
    if not single or len(single) < 2 or not any(m.startswith("swarm") for m in rs_by_m): continue
    res = frontier_check((task, model), rs_by_m, single, task in RATIONED)
    print(f"== {task} | {model.split('/')[1]} | singles n={len(single)}{'  [rationed eval]' if task in RATIONED else ''}")
    for m, (n, h, tok, t, bb, bt) in sorted(res.items()):
        tag = "DOMINATED" if bb and bb[1] >= h else "on frontier"
        pb = boot_p(rs_by_m, single, m)
        bbs = f"{bb[0]} {bb[1]:.1f} ({bb[2]/tok:.2f}x tok, {bb[3]/t:.2f}x time)" if bb else "nothing as cheap and fast"
        print(f"   {m[:30]:30s} n={n} score {h:6.1f} | best competitor <= tokens & time: {bbs:48s} -> {tag:11s} P(dom)={pb:.2f} | tokens-only best {bt[0] if bt else '-'} {bt[1] if bt else float('nan'):.1f}")
