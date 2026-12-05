# Handoff (2026-12-05)

## State
- 280 Wave-2 runs (183 core-tensor natural DeepSeek runs), $92.35 actual / $1,134 list. InferHub balance ~$3.9 (key `ttc-autoresearch`, keep `--min-balance 0.50`). All background sweeps stopped; every runner is idempotent (skips finished runs, flock-locked), so rerunning is safe.
- Site: `docs/index.html` (single-line headline, Fig 1 uses pooled-residual 5th-95th CIs). Data in `docs/data/`, charts in `docs/charts/`.
- Pre-registered decision rules are frozen in `README.md` (commit 526814f). Do not edit thresholds.

## Claim status (pooled 3 tasks unless noted; moderated t-test)
- SUPPORTED: High->Max d=+3.05 +-1.73, p=0.0016, min_n=4 (Circuit +7.5, Spectral +1.7, VLIW ~0). Verdict card already promoted.
- Restart x4 vs Continue +4: d=+4.44 +-2.57, p=0.0035, but min_n=2 (needs n>=3/task before promoting beyond current card).
- TOO EARLY: Restart x4 vs Subagents x4 (d=-0.12, min_n=1); Board x4 vs Indep x4 (d=+0.43, min_n=1); Low+R2 vs High+R2 (d=-0.51, p=0.65, min_n=2, equivalence target +-2 pts).
- QUALIFIED: Board x2 vs Indep x2 on VLIW d=+3.18, p=0.088 (n=4/4).
- Heteroscedasticity: Circuit single-pass vs multi-attempt SD differs; split residual pool only once n_multi>=18 and Levene p<0.05.

## Pilots
- subagents_race:4 Spectral 105.4 hidden ($8.95 list), VLIW 98.7 in 32 min; Circuit run was in flight when cancelled.
- subagents_fork:4 done on 3 tasks (97.7/101.6/80.8), below fresh-clone subagents:4.
- cascade:2x2 and cascade_race:2x3 done on 3 tasks; 2-wave width does not substitute for Restart x4 depth.
- free_indep:8 (Circuit, 7/8 members clean), restarts:8 (Circuit, mid-run), subagents_delegate:4 (not yet run) are implemented and smoke-tested in `src/ttc_autoresearch/harness/`.
- Exact U-statistic best-of-N and VLIW found_swar Fisher tests live in `scripts/analyze_breakthroughs.py` (plain peers M=57/38/22).

## Standing rules
No turn caps. Official list prices only. Exclude api_error, spend_limit, witness runs and best_hidden<=40 from stats. Keep reasoning:none out of Fig 1 and out of the residual pool. Lock down High-plane significance before scaling Max+scaffolding. No internal CLI slugs in page prose. Keep prior-work links (Paradigm 3, Ord, Kong et al.).

## Resume commands
```
uv run python scripts/fill_tensor_gaps.py --parallel 4 --hourly-limit 6.0 --session-limit 3.0 --min-balance 0.50
uv run python scripts/run_exp.py --model mv/deepseek-v4-1-flash-1017 --tasks circuit_synth spectral_compress vliw_kernel --methods restarts:4 subagents:4 swarm_rogue_board:4 swarm_notalk:4 --reps 3 --parallel 2 --hourly-limit 6.00 --session-limit 3.00 --min-balance 0.50
uv run python scripts/run_exp.py --model mv/deepseek-v4-1-flash-1017 --tasks circuit_synth spectral_compress vliw_kernel --methods restarts:8 subagents_delegate:4 --reps 1 --parallel 1 --min-balance 0.50
MPLCONFIGDIR=/tmp/mpl uv run python scripts/build_report.py && uv run python scripts/analyze_ttc_field.py && uv run python scripts/analyze_breakthroughs.py && uv run python scripts/analyze_early_stop.py
```
Balance is nearly spent; check it before launching anything.
