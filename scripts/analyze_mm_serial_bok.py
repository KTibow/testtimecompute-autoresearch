import json, itertools, statistics as st, sys, collections
from pathlib import Path
M = "mv__deepseek-v4-1-flash-1017"
BAD = ("api_error", "killed", "error", "budget_exhausted_spend")
def load(task, method):
    out = []
    for d in sorted(Path("results/runs").glob(f"{task}__{M}__{method}__r*")):
        f = d / "summary.json"
        if not f.exists(): continue
        s = json.loads(f.read_text())
        sr = str(s.get("stop_reason", ""))
        if any(b in sr.lower() for b in BAD): continue
        try:
            out.append(dict(run=d.name.split("__")[-1], tok=float(s["usage"]["weighted_tokens"]),
                            pub=float(s["final_public_score"]), hid=float(s["final_hidden_score"]), sr=sr))
        except Exception as e:
            pass
    return out
def bok(pool, k):
    return st.mean(max(c, key=lambda r: r["pub"])["hid"] for c in itertools.combinations(pool, k))
tasks = collections.defaultdict(set)
for d in Path("results/runs").glob(f"*__{M}__*__r*"):
    p = d.name.split("__"); tasks[p[0]].add("__".join(p[3:-1]))
srs = collections.Counter()
for task in sorted(tasks):
    single = load(task, "reasoning_high")
    if len(single) < 2: continue
    meths = sorted(m for m in tasks[task] if m.startswith(("restarts", "continue", "itemloop", "wf_scout")))
    if not meths: continue
    t1 = st.mean(r["tok"] for r in single); h1 = st.mean(r["hid"] for r in single)
    print(f"== {task}: single n={len(single)} mean {h1:.1f} sd {st.pstdev([r['hid'] for r in single]):.1f}")
    for m in meths:
        rs = load(task, m)
        if not rs: continue
        for r in rs: srs[r["sr"][:40]] += 1
        ratio = st.mean(r["tok"] for r in rs) / t1
        kw = max(1, round(ratio)); k = min(kw, len(single))
        b = bok(single, k); h = st.mean(r["hid"] for r in rs)
        print(f"   {m:22s} n={len(rs)} {ratio:4.1f}x  best-of-{k}{'*' if k<kw else ' '} {b:6.1f} | method {h:6.1f} | {h-b:+6.1f}   runs {[round(r['hid'],1) for r in rs]}")
print(srs.most_common(12))
