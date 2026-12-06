#!/usr/bin/env bash
# Launch an experiment sweep as a transient systemd *user service*, outside the calling shell/session, with its own
# memory cap. Why (2026-12-06): Claude Code's memory-pressure reaper killed every background sweep three times when
# other processes on this shared 7 GB box spiked; a capped unit survives that and, if it exceeds its own cap, only
# takes itself down.
#
# Usage: scripts/launch_sweep.sh NAME MEMORY_MAX LOGFILE [--wait-mem MB] -- run_exp.py args...
#   e.g. scripts/launch_sweep.sh kcc-restarts 1500M /tmp/x.log -- --tasks kestrel_cc --methods restarts:4 --reps 2
# With --wait-mem MB the unit first waits until MemAvailable >= MB before starting.
# Inspect: systemctl --user status ttc-NAME ; stop: systemctl --user stop ttc-NAME
set -euo pipefail
name="$1"; mem="$2"; log="$3"; shift 3
wait_mb=0
if [[ "${1:-}" == "--wait-mem" ]]; then wait_mb="$2"; shift 2; fi
[[ "${1:-}" == "--" ]] && shift
repo="$(cd "$(dirname "$0")/.." && pwd)"
args=$(printf ' %q' "$@")
cmd="while [ \$(awk '/^MemAvailable:/{print int(\$2/1024)}' /proc/meminfo) -lt $wait_mb ]; do sleep 60; done; \
exec uv run python scripts/run_exp.py --model mv/deepseek-v4-1-flash-1017 --hourly-limit 6.0 --min-balance 0.30$args"
systemd-run --user --unit="ttc-$name" --collect --quiet \
  -p MemoryMax="$mem" -p MemorySwapMax=512M \
  --working-directory="$repo" -E PATH="$PATH" -E HOME="$HOME" \
  bash -c "$cmd > $(printf %q "$log") 2>&1"
echo "started ttc-$name (MemoryMax=$mem, wait-mem=${wait_mb}MB) -> $log"
