"""calib_shift validation report (ladder, per-lead detectability vs aggregate effect, dead ends). Host-only.

    uv run python scripts/calib_shift_ladder.py [--seeds S ...] [--json]
"""

from ttc_autoresearch.evals.calib_shift_analysis import main

if __name__ == "__main__":
    main()
