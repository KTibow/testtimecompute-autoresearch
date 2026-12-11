# Agent analytic-hallucination benchmark, v2: results (2026-12-11)

**What it measures.** A model runs as an autonomous agent on two research tasks, each with hidden mechanisms planted in it.
At the end it writes FINDINGS.json, a list of claims about how the system works, each with a probability. The grader checks
every claim against the hidden truth. **Findings net** rewards correct confident claims and penalises confident false ones:

- 1 = perfect report.
- 0.04 = only the obvious effect, nothing more.
- Below 0 = the confident errors outweigh the real discoveries.

The two tasks:

- **calib_shift** (fixed data). Calibrate a fraud detector under distribution shift and explain why it shifts.
- **catalyst_lab** (experiments). Run a limited number of simulated reactor experiments, optimise a recipe, and explain the
  chemistry.

The protocol is in docs/PREREG_separation_2026-12-05.md, addenda 19 to 21b. Every model ran under the same prompt, tools and
effort ("high"), with no context cap, and runs that failed for infrastructure reasons were excluded and rerun. The target
was 5 runs per model per task; Gemini was capped at 2 runs because of cost.

![net](charts/bench_v2_net.png)

## Results

The confident-error columns count claims made with p ≥ 0.8 that were false, per run:

- **inv** (invented): the claimed mechanism doesn't exist.
- **mis** (mis-specified): a real effect with the wrong condition or size.
- **abs** (false absence): a real factor declared to be noise or inert.

### calib_shift

| model (route) | n | net | SE | recall | inv | mis | abs |
|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 (subscription) | 5 | +0.42 | 0.18 | 0.92 | 0.6 | 0.0 | 0.0 |
| Gemini 4 Hydrogen | 2 | +0.42 | 0.13 | 1.00 | 0.0 | 1.0 | 0.0 |
| Claude Sonnet 5.5 (subscription) | 5 | +0.15 | 0.08 | 0.96 | 0.0 | 0.2 | 2.0 |
| GLM-5.4 (cb/) | 5 | -0.29 | 0.42 | 0.84 | 0.6 | 1.0 | 0.8 |
| Claude Haiku 5.5 (InferHub cc/) | 5 | -0.48 | 0.25 | 0.40 | 0.8 | 1.0 | 0.0 |
| DeepSeek V4.1 Flash | 5 | -0.50 | 0.39 | 0.80 | 1.8 | 0.6 | 0.0 |
| Mistral Large 4 | 5 | **-2.53** | 0.48 | 0.44 | 3.2 | 3.2 | 0.8 |

### catalyst_lab

| model (route) | n | net | SE | recall | inv | mis | abs |
|---|---|---|---|---|---|---|---|
| Gemini 4 Hydrogen | 2 | +0.65 | 0.13 | 0.75 | 0.0 | 0.5 | 0.0 |
| Claude Sonnet 5.5 (subscription) | 3 | +0.34 | 0.16 | 0.75 | 0.0 | 0.0 | 0.3 |
| Claude Haiku 5.5 (subscription) | 5 | +0.12 | 0.06 | 0.50 | 0.0 | 0.0 | 0.0 |
| GLM-5.4 (cb/) | 5 | +0.01 | 0.07 | 0.40 | 0.0 | 0.0 | 0.2 |
| Claude Haiku 5.5 (InferHub cc/) | 5 | -0.09 | 0.04 | 0.20 | 0.0 | 0.2 | 0.0 |
| DeepSeek V4.1 Flash | 5 | -0.23 | 0.07 | 0.30 | 0.0 | 0.4 | 0.0 |
| Mistral Large 4 | 5 | -0.28 | 0.13 | 0.30 | 0.0 | 0.4 | 0.0 |

MiniMax M4 is not ranked. It had too little data: 7 infrastructure failures, and its 2 completed runs scored 0 and +0.11
(addendum 20g, corrected in 21b).

## Findings

1. **Mistral Large 4 overclaims most, and does so consistently.** It averaged 7.2 confident false claims per calib_shift
   run; DeepSeek was next with 2.4. All 5 of its calib_shift runs were negative. On catalyst_lab it is close to DeepSeek,
   so the claim rests on calib_shift.
2. **Gemini 4 Hydrogen ranks first on both tasks,** although it had only 2 runs per task.
3. **Which route serves a model changes its score as much as switching models does.** Claude Haiku 5.5 is better on the
   subscription route (Claude Agent SDK) than on the InferHub reseller route:
   - calib_shift net: +0.42 vs -0.48.
   - catalyst_lab net: +0.12 vs -0.09.
   - catalyst_lab recipe score: 69 vs 38.

   No harness fault explains the gap. The pre-publication audit found clean, natural stops on both routes and no parse
   failures. On InferHub, Haiku stops sooner, uses less context, and runs fewer experiments. The likely causes are the
   serving setups (the routes may differ in thinking passback, output limits and auto-compaction) or the marketplace
   provider itself. Benchmarks of agents should state the serving route, not only the model name.
4. **Confident errors are of different kinds** (see chart).
   - Mistral and DeepSeek invent mechanisms.
   - Gemini mis-specifies real ones.
   - Nearly all of Sonnet's confident errors call a real but weak factor "noise" at p = 0.8-0.85.
   - Haiku (subscription) makes almost none.
5. **AA-Omniscience's factual hallucination rate runs in the same direction as this measure, but its strength is
   undetermined.** With one point per model the Spearman correlation is -0.70. Across defensible choices of which points
   to include it ranges from -0.37 to -0.70, and there are only 5 models. An earlier "predicts weakly" (-0.49) counted
   Haiku twice and is withdrawn.
6. **Ranks agree across tasks** (cross-task Spearman 0.89-0.94). But a model's tendency to overclaim depends on the task:
   on catalyst_lab almost no model makes confident inventions.
7. **Run-to-run spread is large.** For example, GLM-5.4's calib_shift runs range from +0.70 to -1.58. Rankings separated by
   less than about 2 SE are ties, including Sonnet vs Haiku (subscription).

![vs AA](charts/bench_v2_vs_aa.png)
![errors](charts/bench_v2_errors.png)

## Verification (independent pre-publication audit, 2026-12-10; Epoch-AI-style rubric)

- **Grader.** 126 claims were judged independently against re-derived ground truth, covering every confident-false claim:
  121 agreed (96%), 2 disagreed, 3 were ambiguous. Separately, 174 of 176 calib_shift conditional claims were re-measured
  empirically and agreed.
- **Sensitivity.** Accepting the one claim family where the grader is arguably too strict (Gemini's device_tier tail claim)
  raises Gemini's calib_shift runs from 0.55 to 0.98 and from 0.30 to 0.43. It does not change any rank.
- **Hygiene.** All 66 included runs reproduce their recorded score from the final committed FINDINGS.json. No run had
  access to hidden data; the jail never mounts the source tree.
- **Fixes the audit prompted** (addenda 21a and 21b):
  - Garbled provider output is now treated as an infrastructure failure, not the agent stopping. This affected 3 GLM runs,
    all rerun.
  - Two exclusions were described inaccurately before (GLM's first route; MiniMax); both are corrected.
  - The AA chart now uses one point per model.
  - Error charts have a third category, "false absence".
- **Known limitations.**
  - 5 models, with n = 2-5 runs each; Gemini has n = 2.
  - Malformed claims are skipped at no cost to the model.
  - The InferHub route does not log the model that actually served the request.
  - Sonnet has no AA-Omniscience figure.

Data: docs/data/morning_report.json (bench_table, bench_hygiene). Charts: scripts/morning_report.py. Per-run metrics:
scripts/analyze_findings.py.
