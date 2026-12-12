import json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from swarm_repick import repick
BAD = ("api_error", "killed", "error")
def load(task, model, method):
    out = []
    for d in sorted(Path("results/runs").glob(f"{task}__{model}__{method}__r*")):
        f = d / "summary.json"
        if not f.exists(): continue
        s = json.loads(f.read_text())
        if any(b in str(s.get("stop_reason", "")).lower() for b in BAD): continue
        h = float(s["final_hidden_score"])
        if method.startswith(("swarm_notalk", "swarm_rogue_board")):
            rp = repick(d); h = rp["hidden"] if rp else h
        out.append((h, float(s["usage"]["weighted_tokens"]), float(s["wall_time_s"]) / 60))
    return out
DS = "mv__deepseek-v4-1-flash-1017"; SO = "sub__claude-sonnet-5-5"
CELLS = [("reverse_engineer_v3", DS), ("superopt_v3", DS), ("superopt_v3", SO), ("accel_kernels", DS), ("riscv_emu_blind", DS),
         ("kestrel_cc", DS), ("silicon_isa", DS), ("catalyst_lab", DS), ("calib_shift", DS), ("calib_shift", SO), ("reverse_engineer_v3", SO)]
METHODS = ["reasoning_high", "continue_4", "restarts_4", "itemloop_all", "wf_scout_loop", "subagents_4", "swarm_notalk_4", "swarm_rogue_board_4", "swarm_ledger_4_*", "swarm_ledger_4"]
for task, model in CELLS:
    base = load(task, model, "reasoning_high")
    if not base: continue
    bt = st.mean(t for _, t, _ in base); bm = st.mean(m for _, _, m in base)
    print(f"== {task} | {model.split('__')[1]} | single: score {st.mean(h for h,_,_ in base):.1f}, {bm:.0f} min")
    for m in METHODS[1:]:
        rs = load(task, model, m)
        if not rs: continue
        mins = [x for _, _, x in rs]
        print(f"   {m:22s} n={len(rs)} score {st.mean(h for h,_,_ in rs):6.1f}  tokens {st.mean(t for _,t,_ in rs)/bt:4.1f}x  time {st.mean(mins)/bm:4.1f}x  ({st.mean(mins):4.0f} min, range {min(mins):.0f}-{max(mins):.0f})")
