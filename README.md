# Test-Time Compute Autoresearch

An empirical benchmark of **test-time-compute techniques for LLM agents** on one fixed model (DeepSeek V4.1 Flash, via
InferHub). Each technique gets the same task, the same offline sandbox and the same hidden grader. We measure the
score of what it submits, the tokens it spends and the active time it takes. The goal is to find where techniques
actually separate: reasoning effort, fresh sessions, orchestrated subagents and agent swarms.

> **Report:** [`docs/index.html`](docs/index.html) (GitHub Pages) &bull; **Charts:** [`docs/charts/sep_*.png`](docs/charts)
> &bull; **Per-cell data:** [`docs/data/separation.json`](docs/data/separation.json)
> **Preregistrations (written before results):** [mine](docs/PREREG_separation_2026-12-05.md) &bull;
> [Gemini 4 Neon's](docs/PREREG_separation_neon_2026-12-05.md)
> **Prior work we build on:** [Paradigm 3, *Swarms do not yet raise the roof*](https://paradigm3.org/research/swarms) &bull;
> [Ord, *Swarm Scaling*](https://tobyord.com/writing/swarm-scaling)

## What we found (2026-12-06, data still arriving)

Scores are the hidden score of the artifact each method would submit (its best public-score checkpoint), on a
0-100 scale. Token cost is shown as a multiple of a single high-effort agent's.

1. **Reasoning effort rarely matters.** Low, high and max effort fall within noise on almost every task we ran (see
   the effort chart). There are two exceptions:
   - silicon_isa: low effort scores **7.6** against high effort's **74.4**. Low-effort agents burn the finite bench
     budget on blind opcode sweeps and then validate against their own wrong model of the chip.
   - Possibly circuit_synth: max effort is **+8.9** over high on the current provider route (n=3 vs 4, 95% CI about
     +5 to +12), but only **+4.2** once three earlier runs on another route of the same model are included (one of
     them a collapsed max-effort run). Treat it as fragile.

   The reverse_engineer family shows a consistent but non-significant low-effort penalty of 7-9 points.
2. **Techniques separate only on coverage tasks**, where many independent items are more than one session finishes.
   A single session stops on its own at about 200-400k tokens of context, with roughly half the items done.

   | | single high | restarts ×4 | for-loop | subagents ×4 |
   |---|---:|---:|---:|---:|
   | reverse_engineer_v3 (24 functions) | 51.7 | 82.3 | **97.0** | **100.0** |
   | accel_kernels (10 assembly kernels) | 75.2 | 93.6 | **98.1** | **98.8** |
3. **On those tasks a dumb for-loop matches subagents at about half the tokens.** The `itemloop` control is a script
   that runs one fresh session per known item, with no orchestrator model. It costs 2.6× single-high tokens against
   5.0× for subagents on reverse_engineer_v3, and 4.7× against 8.2× on accel_kernels (n=2 each). The multi-agent win there comes
   from fresh, scoped context, not from coordination.
4. **Swarms of identical agents lose.** On reverse_engineer_v3, 4 isolated agents scored 60.2 and 4 agents with a
   shared board scored 66.6, at subagent-level token cost. All four agents solve the same easy items and stall on the
   same hard ones: merging their best per-item work adds only 0-11 points, and they never used the claim tool. A
   redesigned swarm (`swarm_evo_islands`: diverse-seeded islands, short fresh-context epochs, cross-island grafting)
   is being tested now, with predictions committed first.
5. **Anything an agent can check by itself saturates within an hour.** Spec-plus-tests ports (CommonMark, SQL, Scheme,
   a new config language), a RISC-V emulator, data analysis, format and storage recovery, and a 12-bug distributed
   KV store (fixed in 16 minutes by reading the code) all reach 90-100 for a single agent. Removing visible tests
   leaves run-to-run luck: riscv_emu_blind single runs range from 51 to 96.
6. **Flat tasks:** on causal_forensics and jq_full_blind every method lands within a few points of the rest.
7. **Without independent items, nothing separates (so far).** kestrel_cc is an optimising compiler for an invented
   accelerator, graded on unseen programs. Its 15 program families are visible, but they all share one compiler, so
   the items are coupled. At n=2 per cell:
   - single high: 69.7
   - restarts ×4: 77.2 (+7.5, at 2.7× tokens)
   - subagents ×4: 74.5 (the orchestrator barely delegates; about 1.0× tokens)
   - the new evo-islands swarm: 67.3 (n=2, at 2.2× tokens; −9.9 against the better of restarts and subagents,
     inside my preregistered −10 to +5)

   None passes the preregistered keep rule. The leading reading is that this model's multi-agent gains come from a
   decomposition into independent items plus fresh context. Still running: the old board-swarm design, and the
   for-loop over the 15 coupled families, which tests whether scoped sessions still win when items share code.

   detector_calibration and silicon_isa failed the calibration gate on run-to-run spread (44 points between
   high-effort runs) and are reported, not used for method comparisons.

![Score by method](docs/charts/sep_scores.png)
![Score vs tokens](docs/charts/sep_efficiency.png)
![Effort contrasts](docs/charts/sep_effort.png)

## Methods

| Spec | What runs |
|---|---|
| `reasoning:low\|high\|max` | one agent, natural stopping, no turn caps |
| `continue:N` | one agent, "Continue." up to N times when it stops |
| `restarts:N` | N sequential fresh sessions on one git repo; public-score regressions reverted |
| `itemloop:all\|K` | scripted for-loop: one fresh session per known work item (task-provided list) |
| `subagents:N` | orchestrator spawns scoped subagents in their own clones and adopts the files they changed |
| `swarm_notalk:N` / `swarm_rogue_board:N` | N parallel agents, isolated or with a shared board (claims, verified artifacts) |
| `swarm_evo:N[:cap_k[:budget_k]]` | island evolution: diverse priors, short capped epochs, novelty gating, migration |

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
uv run python scripts/swarm_union_oracle.py results/runs/reverse_engineer_v3__*swarm*__r*/
```

## History

The first phase used three open-ended tasks (vliw_kernel, spectral_compress, circuit_synth) and two model families.
Its findings, tables and frozen 2026-12-04 decision rules are preserved unchanged in
[`docs/README_original_suite_2026-12-04.md`](docs/README_original_suite_2026-12-04.md). Its confidence intervals were
too wide to separate most techniques, which led to the many-item task portfolio above.
