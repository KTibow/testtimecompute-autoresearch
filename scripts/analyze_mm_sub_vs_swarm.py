import json, itertools, statistics as st, sys, collections
from pathlib import Path
sys.path.insert(0, "scripts")
from swarm_repick import repick
BAD = ("api_error", "killed", "error")
REPICK = ("swarm_notalk", "swarm_rogue_board")
def load(task, model, method):
    out = []
    for d in sorted(Path("results/runs").glob(f"{task}__{model}__{method}__r*")):
        f = d / "summary.json"
        if not f.exists(): continue
        s = json.loads(f.read_text())
        if any(b in str(s.get("stop_reason", "")).lower() for b in BAD): continue
        r = dict(tok=float(s["usage"]["weighted_tokens"]), pub=float(s["final_public_score"]), hid=float(s["final_hidden_score"]))
        if method.startswith(REPICK):
            rp = repick(d)
            if rp: r.update(pub=rp["public"], hid=rp["hid"] if "hid" in rp else rp["hidden"])
        out.append(r)
    return out
def bok(pool, k):
    return st.mean(max(c, key=lambda r: r["pub"])["hid"] for c in itertools.combinations(pool, k))
cells = collections.defaultdict(set)
for d in Path("results/runs").glob("*__r*"):
    p = d.name.split("__")
    if len(p) < 5: continue
    cells[(p[0], p[1] + "__" + p[2])].add("__".join(p[3:-1]))
for (task, model), meths in sorted(cells.items()):
    subs = sorted(m for m in meths if m.startswith("subagents"))
    sw = sorted(m for m in meths if m.startswith("swarm"))
    if not subs or not sw: continue
    single = load(task, model, "reasoning_high")
    if not single: continue
    t1 = st.mean(r["tok"] for r in single)
    print(f"== {task} | {model} | single n={len(single)} mean {st.mean(r['hid'] for r in single):.1f}")
    for m in subs + sw:
        rs = load(task, model, m)
        if not rs: continue
        ratio = st.mean(r["tok"] for r in rs) / t1
        kw = max(1, round(ratio)); k = min(kw, len(single))
        b = bok(single, k); h = st.mean(r["hid"] for r in rs)
        print(f"   {m[:34]:34s} n={len(rs)} {ratio:4.1f}x  {h:6.1f}  vs best-of-{k}{'*' if k<kw else ' '} {b:6.1f}  {h-b:+6.1f}   {[round(r['hid'],1) for r in rs]}")
