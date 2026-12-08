# Task revision before any technique screen (2026-12-07)
catalyst_lab gate runs (low 49.1, high 46.8) used 85-101 of 120 experiments and 89-100 of 100 public evaluations in
under 20 minutes: per-lot public credit acted as a free, noise-free optimisation probe, so agents hill-climbed the
public score instead of running designed experiments. Fix (before any technique screen, applied to every method):
public evaluations cut to 15 per run and aggregate score only (no per-lot credit). Pre-fix gate runs moved to
results/aborted_task_revised and not used. calib_shift and catalyst_lab also gained a graded FINDINGS.json
deliverable (reported separately from the unchanged artifact score).
