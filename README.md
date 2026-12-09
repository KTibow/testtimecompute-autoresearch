# Test-Time Compute Autoresearch

An empirical benchmark of **test-time-compute techniques for LLM agents** on one fixed model (DeepSeek V4.1 Flash, via
InferHub). Each technique gets the same task, the same offline sandbox and the same hidden grader. We measure the
score of what it submits, the tokens it spends and the active time it takes. The goal is to find where techniques
actually separate: reasoning effort, fresh sessions, orchestrated subagents and agent swarms.

> **Report:** [`docs/index.html`](docs/index.html) (GitHub Pages) &bull; **Charts:** [`docs/charts/sep_*.png`](docs/charts)
> &bull; **Per-cell data:** [`docs/data/separation.json`](docs/data/separation.json)
> **Results scored against predictions:** [`docs/RESULTS_discovery_swarms_2026-12-08.md`](docs/RESULTS_discovery_swarms_2026-12-08.md)
> **Preregistrations (written before results; addenda 1-14):** [mine](docs/PREREG_separation_2026-12-05.md) &bull;
> [Gemini 4 Neon's](docs/PREREG_separation_neon_2026-12-05.md)
> **Prior work we build on:** [Paradigm 3, *Swarms do not yet raise the roof*](https://paradigm3.org/research/swarms) &bull;
> [Ord, *Swarm Scaling*](https://tobyord.com/writing/swarm-scaling)

## What we found (2026-12-09)

Scores are the hidden score of the artifact each method would submit (its best public-score checkpoint). Most
comparisons have 2-4 runs per method, so only the ones with a p-value are more than suggestive. Full numbers and the
scoring of every preregistered prediction: [`docs/RESULTS_discovery_swarms_2026-12-08.md`](docs/RESULTS_discovery_swarms_2026-12-08.md).

1. **On research tasks where evidence must be gathered by experiment, a swarm that shares only verified findings is the
   best design.** Four agents with different research angles share a ledger; a finding enters it only if the harness
   re-runs the agent's evidence script, and a synthesizer merges the result.

   | task | single agent | restarts ×4 | swarm, isolated | swarm, shared board | **swarm, verified ledger** |
   |---|---:|---:|---:|---:|---:|
   | silicon_isa (undocumented chip) | 83.6 | 91.3 | 79.8 | 66.0 | **97.1** |
   | catalyst_lab (undocumented reactor) | 44.6 | 46.2 | 50.7 | 50.0 | **66.4** |
   | detector_calibration (undocumented instrument) | 41.8 | 50.0 | 65.7 | 50.1 | **69.8** |

   The same four agents with a free-for-all board score 31 points lower on the chip (p = 0.04): unchecked ideas
   spread and everyone chases them. On catalyst_lab the ledger beats single agents and restarts (p ≈ 0.01). On
   detector_calibration 4 of 9 swarm runs found the hidden instrument behaviour (score ≥ 80) against 0 of 8
   single-agent and restart runs (p ≈ 0.05).
2. **Building the artifact and understanding the system are different results.** calib_shift and catalyst_lab also
   grade a findings report: claims about how the system works, each with a stated probability, checked against what
   was planted. On calib_shift (a fixed dataset), almost every method builds a near-perfect calibrator, but:
   - the shared-board swarm wrote a good report in all 3 runs (79% of claims true, 0 of 33 confident claims false);
   - the verified ledger scored 0 in all 3 runs: its check confirms that a number reproduces, not that the
     explanation is right, and "verified" misreadings then spread;
   - adding a skeptic that must find a simpler explanation before a finding is accepted (`swarm_ledger_adv`) gave the
     most precise reports (90% of claims true, Brier 0.084) but missed in 1 of 3 runs.

   Neither advantage carried over to catalyst_lab, where skeptics have too little saved data to test alternatives
   (our preregistered out-of-sample prediction was refuted). Reading so far: where evidence costs experiments, the
   plain ledger wins; where it is a fixed dataset, review (open argument or a skeptic) is what improves understanding.
3. **On coverage tasks (many independent items), a scripted for-loop matches a manager with subagents for fewer
   tokens.** reverse_engineer_v3 (24 functions): single 51.7, restarts ×4 82.3, for-loop 97.0, subagents ×4 100;
   the for-loop costs 2.6× single-agent tokens against 4.9× for subagents. A scout that writes its own item list
   works as well (97.5), and adding a skeptic per item scored 100 in both runs. On superopt_v3 (16 routines, no score
   ceiling) for-loop, restarts and subagents tie at about 168-170, roughly 35 above a single agent (p < 0.01).
4. **Swarms of identical agents lose on coverage tasks**: they solve the same easy items and stall on the same hard
   ones (reverse_engineer_v3: 60.2 isolated, 66.6 shared board).
5. **Reasoning effort rarely matters.** Exceptions: on silicon_isa low effort collapses (7.6 vs 83.6, p < 0.01)
   because it burns the probe budget on blind sweeps; on superopt_v3 low effort beats high (150.5 vs 133.9, p ≈ 0.07).
6. **A better-calibrated model is not a more careful analyst.** GLM-5.4 hallucinates far less than DeepSeek on
   AA-Omniscience (12% vs 64%), yet on calib_shift 41% of its confident claims were false (DeepSeek: about 15-19%).
   Its verified-ledger swarm lifted its calibrator from 71.5 to 98.1 (n = 2).
7. **Tasks an agent can check by itself saturate** within an hour for a single agent (spec ports, a RISC-V emulator,
   data analysis, a 12-bug KV store); causal_forensics and jq_full_blind are flat across methods.
8. **Still open:** kestrel_cc (one compiler, 15 program types sharing code) — a for-loop over program types scored
   84.7 against 77.2 for restarts ×4, but n = 1 and each run takes about a day.

![Score by method](docs/charts/sep_scores.png)
![Score vs tokens](docs/charts/sep_efficiency.png)
![Effort contrasts](docs/charts/sep_effort.png)

## Methods

| Spec | What runs |
|---|---|
| `reasoning:low\|high\|max` | one agent, natural stopping, no turn caps |
| `continue:N` | one agent, "Continue." up to N times when it stops |
| `restarts:N` | N sequential fresh sessions on one git repo; public-score regressions reverted |
| `itemloop:all\|K` | scripted for-loop: one fresh session per known work item (task-provided list), or K sessions with a share each |
| `subagents:N` | orchestrator spawns scoped subagents in their own clones and adopts the files they changed |
| `swarm_notalk:N` / `swarm_rogue_board:N` | N parallel agents, isolated or with a shared board (claims, verified artifacts) |
| `swarm_evo:N[:cap_k[:budget_k]]` | island evolution: diverse priors, short capped epochs, novelty gating, migration |
| `swarm_ledger:N[:budget_k]` | N agents with different research lenses; findings enter a shared ledger only if the harness re-runs their evidence script; a synthesizer merges |
| `swarm_ledger_adv:N[:budget_k]` | as `swarm_ledger`, plus a fresh, ungraded skeptic session per finding that must disprove it with a test the harness re-runs (prereg addendum 13) |
| `wf_scout:loop` | scripted workflow: a scout session writes the item list, then one fresh session per item |
| `wf_scout:verify` | as `wf_scout:loop`, plus a skeptic session that re-checks each item |

## Tasks and grading

Every agent works in an offline bubblewrap jail (git, Python 3.12 + numpy, gcc), and hidden ground truth never
enters it. Agent code that has to run for grading runs inside a read-only jail. The host compares the outputs.
Each task ships an `eval_public.py` with a public score. Some tasks talk to a hidden simulator, a "host service" in
the harness reached through a Unix socket, under a probe budget shared by the whole run. The task modules are in
`src/ttc_autoresearch/evals/`. Their design docs are `docs/data/task_designs_*.md` and
`docs/data/swarm_research_hydrogen_2026-12-06.md`.

Measurement details that matter:
- **Submitted-artifact metric.** Comparisons use the hidden score of the checkpoint a method would submit (best public
  score), not the best hidden score across all checkpoints. The latter lets the hidden grader pick a swarm's best
  agent: it inflated one old swarm result by 25 points.
- **Active time.** Active time excludes grading. Since 2026-12-06 it also excludes waits on the shared-account spend
  governor.
- **Shared budgets.** Probe budgets are per run, so multi-agent methods don't get one board per agent.
- **Findings reports.** calib_shift and catalyst_lab also grade a `FINDINGS.json`: claims from a fixed vocabulary, each
  with a stated probability, checked against the planted mechanisms (`src/ttc_autoresearch/evals/findings.py`).
  We report recall, precision, the share of claims stated at ≥ 80% that are false, and the Brier score. A submitted
  workspace without a report counts as 0.
- **Discovery tasks.** detector_calibration and silicon_isa vary a lot between runs because a run either finds the
  hidden structure or does not; they are compared by discovery rate as well as mean (prereg addendum 6).
- **Preregistered gate.** Tasks pass a calibration gate before any technique screen: low effort at most 72, high
  effort at least 25, high-run spread at most 15. A technique "separates" when every run of it lies beyond every
  single-high run, and the mean gap is at least twice the pooled SD.

## Reproduce

```bash
uv sync
uv run pytest -q
# one cell (needs INFERHUB_KEY in .env)
uv run python scripts/run_exp.py --model mv/deepseek-v4-1-flash-1017 --tasks reverse_engineer_v3 --methods itemloop:all --reps 2
# long sweeps: memory-capped systemd user service, outside the agent session
scripts/launch_sweep.sh my-sweep 1500M /tmp/my-sweep.log -- --tasks kestrel_cc --methods restarts:4 --reps 2 --parallel 2
# analysis and charts
uv run python scripts/analyze_separation.py --tasks reverse_engineer_v3 accel_kernels kestrel_cc
uv run python scripts/separation_charts.py
uv run python scripts/analyze_findings.py --tasks calib_shift catalyst_lab   # findings-report metrics per run
uv run python scripts/swarm_union_oracle.py results/runs/reverse_engineer_v3__*swarm*__r*/
# site data (docs/index.html reads these)
uv run python scripts/export_site_data.py
uv run python scripts/analyze_ttc_field.py --tasks reverse_engineer_v3 accel_kernels kestrel_cc superopt_v3 silicon_isa \
  detector_calibration calib_shift catalyst_lab riscv_emu_blind jq_full_blind causal_forensics --out docs/data/ttc_field_portfolio.json
```

## History

The first phase used three open-ended tasks (vliw_kernel, spectral_compress, circuit_synth) and two model families.
Its findings, tables and frozen 2026-12-04 decision rules are preserved unchanged in
[`docs/README_original_suite_2026-12-04.md`](docs/README_original_suite_2026-12-04.md). Its confidence intervals were
too wide to separate most techniques, which led to the many-item task portfolio above.
