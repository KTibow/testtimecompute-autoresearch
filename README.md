# Test-Time Compute Autoresearch

An empirical benchmark of **test-time-compute techniques for LLM agents** on one fixed model (DeepSeek V4.1 Flash, via
InferHub). Each technique gets the same task, the same offline sandbox and the same hidden grader. We measure the
score of what it submits, the tokens it spends and the active time it takes. The goal is to find where techniques
actually separate: reasoning effort, fresh sessions, orchestrated subagents and agent swarms.

> **Report:** [`docs/index.html`](docs/index.html) (GitHub Pages) &bull; **Charts:** [`docs/charts/sep_*.png`](docs/charts)
> &bull; **Per-cell data:** [`docs/data/separation.json`](docs/data/separation.json)
> **Results scored against predictions:** [`docs/RESULTS_discovery_swarms_2026-12-08.md`](docs/RESULTS_discovery_swarms_2026-12-08.md)
> **Preregistrations (written before results; addenda 1-21b):** [mine](docs/PREREG_separation_2026-12-05.md) &bull;
> [Gemini 4 Neon's](docs/PREREG_separation_neon_2026-12-05.md)
> **Prior work we build on:** [Paradigm 3, *Swarms do not yet raise the roof*](https://paradigm3.org/research/swarms) &bull;
> [Ord, *Swarm Scaling*](https://tobyord.com/writing/swarm-scaling)

## New (2026-12-10/11)

- **Mental model and negative results (post-hoc, not preregistered):**
  [`docs/RESULTS_mental_model_2026-12-11.md`](docs/RESULTS_mental_model_2026-12-11.md). Picking the output is free
  when checking is free and loses 8-34 points for multi-agent methods when checks are rationed. Per token, swarms are
  dominated in 5 of 14 task/model cells, tied in 7 and ahead in 2. They are never dominated per hour, and nothing is
  settled at n = 2-3. The doc ends with a frank account of what went wrong in how the agenda was driven.
- **Agent analytic-hallucination benchmark v2** (7 model/route entries, 2 research tasks, independently audited):
  [`docs/RESULTS_benchmark_v2_2026-12-11.md`](docs/RESULTS_benchmark_v2_2026-12-11.md). Mistral Large 4 overclaims by
  far the most; Gemini 4 Hydrogen ranks first; the same model (Claude Haiku 5.5) scores about as differently on two
  serving routes as different models do.
- **Swarms vs best-of-k at equal compute** (DeepSeek V4.1 Flash and Claude Sonnet 5.5):
  [`docs/RESULTS_discovery_swarms_2026-12-08.md`](docs/RESULTS_discovery_swarms_2026-12-08.md), sections from
  2026-12-10. On interpreting fixed data, swarms add nothing over independent runs. On superopt_v3 (many independent
  kernels) every multi-agent run beats every single run for Sonnet; for DeepSeek, isolated agents equal best-of-k, a
  shared board adds a little, and the large gains come from carrying work forward (restarts, subagents). Per the
  preregistered rule there is no general claim, because the two tasks disagree.

## What we found (2026-12-09)

> **Correction (2026-12-09, [prereg addendum 17](docs/PREREG_separation_2026-12-05.md)).** Until today we scored every
> run by its best checkpoint as rated by the harness's own public score, which is never rationed. Multi-agent methods
> and restarts have to pick their final output themselves with the task's public evaluator, and on the three research
> tasks where that evaluator is rationed per run (silicon_isa, detector_calibration, catalyst_lab) they had usually
> used it up, so every candidate read as 0 or -1 and the method shipped an arbitrary pick. The old metric credited
> them with a choice they could not make. **All scores now use what each method actually shipped.** Withdrawn: swarms
> beating single agents on the discovery tasks, the isolated swarm "finding hidden structure", and research-task
> lambda of about 1.1-1.2. Still standing: the calib_shift findings-report results and the serial-agent and
> coverage-task results.
>
> | task | method | runs | credited (old) | **shipped** |
> |---|---|---:|---:|---:|
> | silicon_isa | swarm ×4, isolated | 3 | 79.8 | **22.5** |
> | silicon_isa | swarm ×4, shared board | 3 | 66.0 | **27.1** |
> | silicon_isa | swarm ×4, verified ledger | 3 | 97.1 | **69.1** |
> | detector_calibration | swarm ×4, isolated | 3 | 65.7 | **33.8** |
> | detector_calibration | swarm ×4, verified ledger | 3 | 69.8 | **56.9** |
> | detector_calibration | restarts ×4 | 4 | 50.0 | **32.6** |
> | catalyst_lab | swarm ×4, isolated | 3 | 50.7 | **32.6** |
> | catalyst_lab | swarm ×4, verified ledger | 6 | 62.4 | **56.6** |
> | all three | single agent (high effort) | 6 / 5 / 8 | 80.5 / 49.5 / 44.3 | **80.5 / 52.0 / 44.4** |

Scores are the hidden score of the artifact each method shipped. Most comparisons have 2-8 runs per method; the
preregistered replication claims (addendum 16) are tracked by `scripts/replication_status.py`. Full numbers:
[`docs/RESULTS_discovery_swarms_2026-12-08.md`](docs/RESULTS_discovery_swarms_2026-12-08.md).

1. **To run one model serially, use many short fresh sessions, not one long one.** reverse_engineer_v3 (24
   functions): one session 51.7; the same session nudged to continue ×4, 59.9; four fresh sessions on the same repo
   (restarts ×4), 82.3; one fresh session per item (for-loop), 97.0. Restarts beat a single agent on every task except
   detector_calibration, whose rationed evaluator they used up (32.6 vs 52.0), and beat "continue" in 6 of 9 matched
   comparisons. The per-item loop needs separable items: on superopt_v3 it only ties restarts.
2. **On coverage tasks (many independent items), a scripted loop matches a manager with subagents for fewer
   tokens.** reverse_engineer_v3: for-loop 97.0 at 2.6× single-agent tokens vs subagents 100 at 4.9×; a scout that
   writes its own item list works as well (97.5), and a skeptic per item scored 100 in both runs. superopt_v3 (16
   routines, no ceiling): for-loop, restarts and subagents tie at 168-170, about 35 above a single agent.
3. **A team needs evaluation budget to choose its own output.** On tasks with a rationed public evaluator, the
   parallel teams spent it while working and could not tell their good candidates from their bad ones (table above).
   On the chip, one agent ships 80.5 and restarts 96.3; the isolated, shared-board and verified-ledger swarms ship 22.5,
   27.1 and 69.1 (only the skeptic-gated ledger, 95.5 at n = 2, held up). The verified-
   ledger swarm is the least affected and still leads on catalyst_lab (56.6 vs 44.4, n = 6 vs 8), but that gap is
   no longer significant: +12.2, 95% interval -3.1 to +27.6.
4. **On a fixed dataset, open argument beats verified-only sharing for understanding.** calib_shift also grades a
   findings report (claims about how the system works, each with a stated probability, checked against what was
   planted). The shared-board swarm wrote a good report in all 4 runs (report scores 57, 42, 52, 48; 0 of 45 confident
   claims false); the verified ledger scored 0 in all 3 (+49.9, interval +40 to +60, Holm p = 0.001). Its check
   confirms that a number reproduces, not that the explanation is right. Adding a skeptic that must find a simpler
   explanation before a finding is accepted (`swarm_ledger_adv`) raised the share of true claims from 58% to 90%
   (Holm p ≈ 0.09) but missed in 1 of 3 runs. A single agent writes a good report in 2 of 6 runs. Neither design's
   advantage carried over to catalyst_lab (preregistered prediction refuted).
5. **Swarms of identical agents lose on coverage tasks**: they solve the same easy items and stall on the same hard
   ones (reverse_engineer_v3: 52.3 isolated, 67.1 shared board, against 97.0 for the for-loop).
6. **Reasoning effort rarely matters.** Low effort collapses only on silicon_isa (7.5 vs 80.5; it burns the probe
   budget on blind sweeps) and beats high on superopt_v3 (150.5 vs 133.9).
7. **A better-calibrated model is not a more careful analyst.** GLM-5.4 hallucinates far less than DeepSeek on
   AA-Omniscience (12% vs 64%), yet on calib_shift 41% of its confident claims were false (DeepSeek: about 15-19%).
8. **Tasks an agent can check by itself saturate** within an hour for a single agent (spec ports, a RISC-V emulator,
   data analysis, a 12-bug KV store); causal_forensics and jq_full_blind are flat across methods.
9. **Still open:** replication blocks for silicon_isa and detector_calibration are running; kestrel_cc's for-loop over
   program types scored 84.7 against 77.2 for restarts ×4 (n = 1, about a day per run).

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
- **Submitted-artifact metric (prereg addendum 17).** Every run is scored by the hidden score of the artifact the
  method itself shipped: `final_hidden_score`, graded last, after the method's own final selection
  (`analyze_separation.submitted`). The previous metric, the hidden score of the checkpoint with the best *harness*
  public score across the whole run (`analyze_separation.credited`), is reported as "credited" only: the harness's
  public score is never rationed, so on tasks whose in-jail evaluator draws on a per-run budget it credited
  multi-agent methods and restarts with a final selection they could not make. The best hidden score across all
  checkpoints is a hidden-oracle selection and is used for diagnostics only.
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
