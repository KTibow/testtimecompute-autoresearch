"""Live watcher for experiment sweeps. Every stdout line is meant to be read by a human/agent monitor.

Emits:
  [start] / [done] per run (score, active minutes, actual $, stop reason)
  [ALERT] grader errors / invalid grades, non-natural stops, stalled runs, Tracebacks in sweep logs, budget exceeded
  [beat] compact per-group summary every --beat-min minutes
Exits when no run_exp.py process is alive and every watched run has a summary.

Usage:
  uv run python scripts/watch_runs.py --tasks reverse_engineer_v2 superopt_v2 --logs /path/a.log /path/b.log \
      --budget-usd 2.0 --since-min 180
"""

from __future__ import annotations

import argparse
import hashlib
import collections
import json
import subprocess
import time
from pathlib import Path

RUNS = Path("results/runs")



def _selected(s: dict) -> float:
    """Hidden score of the checkpoint the method submits (max public score, latest on ties)."""
    best = None
    for p in s.get("curve") or []:
        if best is None or p.get("public_score", -1) >= best.get("public_score", -1):
            best = p
    return float(best["hidden_score"]) if best else float(s.get("best_hidden_score") or 0.0)

def sweep_alive() -> bool:
    r = subprocess.run(["pgrep", "-f", "scripts/run_exp.py"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def last_event(d: Path) -> dict | None:
    ev = d / "events.jsonl"
    if not ev.exists():
        return None
    lines = ev.read_text().strip().splitlines()
    return json.loads(lines[-1]) if lines else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True, help="task-name prefixes of run dirs to watch")
    ap.add_argument("--logs", nargs="*", default=[], help="sweep stdout logs to scan for Tracebacks")
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--beat-min", type=float, default=10.0)
    ap.add_argument("--stall-min", type=float, default=15.0)
    ap.add_argument("--budget-usd", type=float, default=2.0, help="alert when watched runs' actual spend exceeds this")
    ap.add_argument("--since-min", type=float, default=240.0, help="only watch run dirs modified in the last N minutes")
    ap.add_argument("--state", default=None, help="JSON file remembering reported runs/alerts across re-arms")
    args = ap.parse_args()

    seen_start: set[str] = set()
    seen_done: set[str] = set()
    alerted: set[str] = set()
    log_pos: dict[str, int] = {}
    last_beat = 0.0
    budget_alerted = False
    state_path = Path(args.state) if args.state else None
    if state_path and state_path.exists():
        st = json.loads(state_path.read_text())
        seen_start.update(st.get("start", []))
        seen_done.update(st.get("done", []))
        alerted.update(st.get("alerted", []))

    def emit(s: str) -> None:
        print(s, flush=True)

    def alert(key: str, s: str) -> None:
        if key not in alerted:
            alerted.add(key)
            emit(f"[ALERT] {s}")

    while True:
        now = time.time()
        def _last_touch(d: Path) -> float:
            # directory mtime only changes on file create/delete, so look at the files runs append to
            return max((p.stat().st_mtime for p in (d / "events.jsonl", d / "transcript.jsonl", d / "summary.json")
                        if p.exists()), default=d.stat().st_mtime)

        dirs = [d for d in RUNS.iterdir() if d.is_dir() and any(d.name.startswith(t + "__") for t in args.tasks)
                and (now - _last_touch(d)) < args.since_min * 60 + 3600]
        groups: dict[str, list[tuple]] = collections.defaultdict(list)
        total_cost = 0.0
        all_done = True
        for d in sorted(dirs):
            e = last_event(d)
            ev_path = d / "events.jsonl"
            tr_path = d / "transcript.jsonl"
            last_act = max((p.stat().st_mtime for p in (ev_path, tr_path) if p.exists()), default=0.0)
            if last_act and (now - last_act) > args.since_min * 60 and not (d / "summary.json").exists():
                continue  # stale leftovers from older sweeps (no checkpoint AND no LLM/tool activity)
            parts = d.name.split("__")
            group = f"{parts[0]}/{parts[-2]}"
            short = f"{parts[0]}/{parts[-2]}/{parts[-1]}"
            if e is None:
                all_done = False
                continue
            if d.name not in seen_start:
                seen_start.add(d.name)
                emit(f"[start] {short}")
            cost = e["usage"]["cost_actual_usd"]
            total_cost += cost
            if e.get("valid") is False or "grader_error" in e.get("summary", "") or "err=" in e.get("summary", ""):
                alert(f"invalid:{d.name}:{e['seq']}", f"{short} seq={e['seq']} invalid grade: {e['summary'][:160]}")
            summ = d / "summary.json"
            if summ.exists():
                s = json.loads(summ.read_text())
                if d.name not in seen_done:
                    seen_done.add(d.name)
                    emit(f"[done] {short} submitted={s["final_hidden_score"]:.2f} best_hid={s['best_hidden_score']:.2f} {s['wall_time_s']/60:.1f}min "
                         f"${s['usage']['cost_actual_usd']:.3f} stop={s['stop_reason']}")
                    if s["stop_reason"] not in ("natural", "natural_declined_continue"):
                        alert(f"stop:{d.name}", f"{short} stopped with {s['stop_reason']} (excluded from stats)")
                groups[group].append(("done", _selected(s), s["wall_time_s"] / 60))
            else:
                all_done = False
                # Stall = no transcript activity (LLM or tool calls). Long turns legitimately go many minutes
                # between checkpoints, so checkpoint gaps are not alerts.
                tr = d / "transcript.jsonl"
                act = tr.stat().st_mtime if tr.exists() else ev_path.stat().st_mtime
                idle = (now - act) / 60
                if idle > args.stall_min:
                    alert(f"stall:{d.name}:{int(idle // args.stall_min)}",
                          f"{short} no LLM/tool activity for {idle:.0f} min (hid so far {e['best_hidden_so_far']:.1f})")
                groups[group].append(("run", e["best_hidden_so_far"], e["wall_time_s"] / 60))

        for lp in args.logs:
            p = Path(lp)
            if not p.exists():
                continue
            text = p.read_text(errors="replace")
            new = text[log_pos.get(lp, 0):]
            log_pos[lp] = len(text)
            for line in new.splitlines():
                if any(k in line for k in ("Traceback", "Error", "FAILED", "Killed", "SpendLimit")):
                    alert(f"log:{lp}:{hashlib.sha1(line.encode()).hexdigest()[:16]}", f"{p.name}: {line.strip()[:200]}")

        try:
            mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
            avail_mb = mem["MemAvailable"] // 1024
            if avail_mb < 600:
                alert(f"mem:{int(now // 600)}", f"low memory: {avail_mb} MB available (jails may OOM; consider lower --parallel)")
        except (OSError, KeyError, ValueError):
            pass

        if total_cost > args.budget_usd and not budget_alerted:
            budget_alerted = True
            emit(f"[ALERT] watched runs' actual spend ${total_cost:.2f} exceeds budget ${args.budget_usd:.2f}")

        if now - last_beat > args.beat_min * 60 and groups:
            last_beat = now
            bits = []
            for g, rows in sorted(groups.items()):
                done = [r for r in rows if r[0] == "done"]
                scores = " ".join(f"{r[1]:.0f}{'' if r[0] == 'done' else '*'}" for r in rows)
                bits.append(f"{g}: {len(done)}/{len(rows)} done [{scores}] max {max(r[2] for r in rows):.0f}min")
            emit(f"[beat] ${total_cost:.2f} | " + " | ".join(bits) + "   (* = running, best so far)")

        if state_path:
            state_path.write_text(json.dumps({"start": sorted(seen_start), "done": sorted(seen_done),
                                              "alerted": sorted(alerted)}))

        if all_done and seen_done and not sweep_alive():
            emit(f"[finished] all watched runs done, total actual ${total_cost:.2f}")
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
