#!/usr/bin/env bash
# Regenerate report data for the portfolio suite (and the shared summary), then print the SNR table.
set -euo pipefail
cd "$(dirname "$0")/.."
MPLCONFIGDIR=/tmp/mpl uv run python scripts/build_report.py >/dev/null
uv run python scripts/analyze_ttc_field.py --tasks reverse_engineer_v3 superopt_v3 --out docs/data/ttc_field_portfolio.json >/dev/null
uv run python scripts/analyze_task_snr.py | grep -A12 "^task\|_v3 " | grep -v "^circuit\|^spectral\|^vliw\|^reverse_engineer \|^superopt \|_v2" || true
