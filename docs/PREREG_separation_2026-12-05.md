# Preregistration: what separates test-time-compute techniques (separation screen, 2026-12-05)

Written and committed before any result of the separation screen (`sep_screen`: low effort, restarts:4,
subagents:4, 2 runs each on causal_forensics, accel_kernels, riscv_emu_blind, jq_full_blind, reverse_engineer_v3)
was seen. Model: mv/deepseek-v4-1-flash-1017. Baseline = reasoning:high single agent.

## Data already seen when writing this (not predictions)
- reverse_engineer_v3: high r1 54.1, r2 52.0; restarts:4 r1 88.8; subagents:4 r1 99.9, r2 100; low r1 41.6, r2 54.1;
  max r1 46.1, r2 60.3; swarm_notalk:4 62.6, 57.8; swarm_rogue_board:4 58.9, 75.4; continue:2 55.3, 54.8;
  restarts:2 54.2, 60.8.
- accel_kernels: high r1 ~71 (still running), r2 ~9.
- causal_forensics: high 88.8, 85.5.
- riscv_emu_blind: high r1 61.2 (r2 running). jq_full_blind: high 77.0, ~76.
- jq_port: every method 90-94 (single high 91.4/92.8, low 90.1/93.4, swarm_rogue_board:4 94.2 once).

## Hypotheses
- **H1 Coverage.** Methods that add independent workers or fresh sessions beat a single agent mainly when the task
  has many independent units and a single agent stops before covering them. Persistence/coverage, not insight, is
  what restarts and subagents buy.
- **H2 Verification limit.** Where the agent cannot check its own work (riscv_emu_blind, jq_full_blind, the
  estimation part of causal_forensics), extra workers or sessions add little: the bottleneck is not knowing what is
  wrong, and a fresh session or subagent has the same blind spot.
- **H3 Effort.** Reasoning effort separates little on these tasks (|high - low| < 5) except where per-item
  difficulty is high and unverifiable (accel_kernels optimisation).
- **H4 Lumpy gates.** On accel_kernels the per-kernel correctness gate makes variance large enough that n=2 rarely
  separates anything, regardless of the true effect.

## Predictions (mean of 2 runs, hidden score, vs single high)
| Task | low - high | restarts:4 - high | subagents:4 - high |
|---|---|---|---|
| reverse_engineer_v3 | -5 to +5 (seen) | +25 to +40 | +35 to +50 (r1/r2 seen) |
| accel_kernels | -20 to 0 | +5 to +25 | +10 to +30 |
| causal_forensics | -8 to 0 | -3 to +5 | -5 to +5 |
| riscv_emu_blind | -15 to 0 | 0 to +10 | -5 to +10 |
| jq_full_blind | -10 to 0 | 0 to +8 | -5 to +8 |

Any cell landing outside its range counts against the hypothesis that motivated it (H1 for the restarts/subagents
columns on reverse_engineer_v3 and accel_kernels; H2 for causal_forensics, riscv_emu_blind, jq_full_blind; H3 for
the low column).

## Decision rule for keeping a task in the benchmark
A (task, technique) pair counts as separated if, with n = 2 per cell, both runs of the technique lie on the same side
of both runs of single-high AND the mean gap is at least 2x the pooled within-cell SD of the two cells. A task is
kept if at least one technique separates, or if low vs high separates. Tasks with no separated pair are dropped
from the method grid (kept only as saturation/verification diagnostics). This rule is a screen, not a significance
test; kept tasks then get n >= 4 per cell under the existing frozen rules in README.md.

## Addendum (before any screen result): baseline n raised, max effort added
After reading Neon's critique (shared single-high baseline too small; max effort missing as the effort-vs-topology
control), single-high is raised to n=4 per task and reasoning:max added at n=4. Deltas above are re-read against the
n=4 single-high mean. Predictions for **max - high** (mean of 4 vs mean of 4):

| Task | max - high |
|---|---|
| reverse_engineer_v3 | -5 to +10 |
| accel_kernels | -10 to +20 |
| causal_forensics | 0 to +5 |
| riscv_emu_blind | 0 to +10 |
| jq_full_blind | 0 to +8 |

Rationale: H3 (effort separates little except unverifiable per-item difficulty). Neon predicts larger effort effects
on the verification-limited tasks; this addendum is the head-to-head test of that disagreement.

## Addendum 2 (2026-12-06, before any swarm_evo_islands run and before silicon_isa exists): anti-Goodhart rules
The new swarm design (swarm_evo_islands) and two new tasks (silicon_isa, dark_physics_calibration) come from a
commission that explicitly asked for swarm-favourable designs. To keep that from manufacturing a result:
1. **Endpoints.** Primary: hidden score of the public-selected artifact (what the method would submit), AND weighted
   tokens and active wall time per run; compared at matched tokens (iso-token curve / Ord lambda) as well as at the
   end. "No score difference but a significant token/time efficiency difference" is a reportable primary result.
2. **No retuning on evaluation tasks.** swarm_evo_islands parameters are frozen at the values in the builder's first
   merged commit before its first real run. Any later change is a new method version, evaluated on tasks it was not
   tuned on.
3. **Task inclusion is not conditional on swarm results.** Every task that passes the calibration gate (low <= 72,
   high >= 25, high-run spread <= 15) is reported for every method run on it, including flat tasks
   (causal_forensics, jq_full_blind) and tasks where swarms lose.
4. **Predictions (mine) for swarm_evo_islands vs the better of restarts:4 / subagents:4, mean of n>=2:**
   kestrel_cc: -10 to +5; silicon_isa: -10 to +10; reverse_engineer_v3: -15 to 0 (itemloop already ~97).
   I expect evo_islands to match restarts at similar tokens more often than to beat it; H1 (coverage via fresh
   scoped context) is my leading explanation for every separation seen so far.

## Addendum 3 (2026-12-06, before any swarm_evo_islands run): compute matching rule
swarm_evo_islands runs use the merged defaults (4 islands, 80k context cap, migrate every 2 epochs, novelty 4 lines,
dup patience 2, stall patience 4) with a per-task token budget = 4 x the median weighted tokens of that task's
single-agent reasoning:high runs (kestrel_cc 9.74M, reverse_engineer_v3 3.32M, accel_kernels 6.11M). Islands run in
parallel. Scored by the public-selected artifact like every other method.

## Addendum 4 (2026-12-07, before any run of it): for-loop over coupled items (kestrel_cc families)
Correction to earlier wording: kestrel_cc does expose a decomposition. Its 20 public programs are named by family
(15 families, e.g. `map1d_1`, `stencil2d_1`) and hidden programs are drawn from the same families. What it lacks is
INDEPENDENT items: every family is served by one shared compiler, so changes for one family can break others.

Experiment: `itemloop:all` on kestrel_cc (one fresh session per family, sequential in the shared workspace,
public-score regressions reverted, same harness as on the coverage tasks), n=2, compared with the existing kestrel_cc
cells (single high 69.7, restarts x4 77.2, subagents x4 74.5, evo-islands 67.3; all n=2).

Predictions (mine), mean of 2, public-selected hidden score:
- itemloop:all = 65 to 80. Fresh scoped sessions help less than on independent items because sessions must work in
  shared code they did not write and the revert rule rejects family-specific changes that cost other families.
- itemloop:all tokens = 2x to 4x single high (15 short sessions).
- If itemloop:all >= 85 (beats every kestrel_cc cell clearly), H1 extends to coupled items: the for-loop result is
  about scoped context, not item independence. If <= restarts x4 (77), item independence is what makes the
  for-loop win on the coverage tasks.

## Addendum 5 (2026-12-07, before any of these runs): third coverage task + staleness vs early-stop
**A. superopt_v3 as the third coverage task** (16 independent branch-free arithmetic kernels, one file each; score
uncapped, ~+1 credit per halving of kernel length; existing: single high 126.4/142.9, low 150.5 mean, swarms
150-154, n=2). New cells: itemloop:all x2 (one fresh session per kernel), subagents:4 x2, restarts:4 x2, single high
r3/r4 (baseline to n=4). Predictions (mean, public-selected hidden): itemloop:all >= subagents:4 - 3 and >= restarts:4;
itemloop tokens <= 0.7 x subagents tokens; all three topology arms above the single-high mean by >= 10. If itemloop
falls more than 5 below subagents, the for-loop result does not generalise to uncapped optimisation items.
**B. Staleness vs early stopping (Paradigm 3 mechanism)** on reverse_engineer_v3: continue:4 x2 (one session nudged
"Continue." up to 4 times) vs restarts:4 (82.3, n=2). Prediction: continue:4 = 55 to 65 (it already reached 55.0 with
2 nudges): fresh context, not just more turns, is what restarts buy. If continue:4 >= 78, early stopping (not
staleness) is the main mechanism.

## Addendum 6 (2026-12-07, before any of these runs): swarms on discovery tasks
Correction of course: detector_calibration and silicon_isa were set aside for run-to-run spread, but their spread is
the signature of DISCOVERY (a run finds hidden structure or it does not), which is where swarms of explorers are
supposed to help and where the coverage-task swarm losses say nothing. Probe budgets are shared per run (one bench
board per team), so swarms get no extra probes.

**Discovery criterion (from each task's validated score ladder; hidden score of the submitted artifact):**
silicon_isa: >= 70 means the hidden vector instructions were found and used (best rung without them is ~56).
detector_calibration: >= 80 means the hidden structure (unseen modes + offsets, wiring faults, slip handling) was
largely identified (generic search tops out ~57; partial hybrids ~47-71).

**Cells (all n as listed):** single high to n=4; restarts:4 x2; swarm_notalk:4 x3 (4 isolated agents, best by public
score); swarm_rogue_board:4 x3 (shared board + verified artifact checkout); evo-islands later.
Reference: best@4 oracle over independent single-high runs (Paradigm-3 no-talk, hidden-oracle selection).

**Predictions (mine):**
- Discovery rate: single high ~0.5 on silicon_isa, ~0.1 on detector_calibration.
- swarm_notalk:4 < best@4 oracle, because 4 agents split one probe budget (each gets ~1/4) and selection is by public
  score. silicon_isa notalk mean 55-80.
- swarm_rogue_board:4 >= swarm_notalk:4 + 5 on silicon_isa: sharing verified discoveries both propagates a found
  instruction and avoids re-probing (budget efficiency). Discovery rate >= 2/3 runs.
- restarts:4 on silicon_isa 60-85 (later sessions inherit the workspace notes but share the budget).
- detector_calibration: all methods 40-75; board >= single + 5 if any agent finds the slip/reset or hidden modes.
- If board <= single high on BOTH tasks, swarm sharing does not help even where discovery is the bottleneck, on this
  model and harness.

## Addendum 7 (2026-12-07, before any run): workflow patterns (side track)
On reverse_engineer_v3 (hand-given item list -> itemloop:all 97.0, subagents:4 100, single high 51.7):
wf_scout:loop x2 and wf_scout:verify x2. Predictions: the scout lists the 24 functions (or close) since they are
visible as files, so wf_scout:loop = 90 to 100 (the scout's value here is near zero because discovery is trivial);
wf_scout:verify adds 0 to +3 over wf_scout:loop at about 2x the tokens (public traces already verify each item).
These test plumbing and cost on a task where the answer is known; the informative tests are on tasks where the list
must be discovered.

## Addendum 8 (2026-12-07, before any swarm_ledger run): structured swarm on discovery tasks
Method frozen at its first merged commit: `swarm_ledger:4` (4 parallel agents with distinct generic lenses,
harness-verified findings ledger, synthesizer; final artifact chosen by public score). Token budget per task = 4x the
median weighted tokens of that task's single-high runs (silicon_isa 6280k, detector_calibration 2732k; calib_shift and
catalyst_lab set the same way once their gates have >= 2 single-high runs). n=3 per task.
Predictions (mine):
- silicon_isa: discovery (>= 70) in >= 2 of 3 runs; mean >= swarm_rogue_board:4 mean + 10; mean <= restarts:4 mean
  (restarts r1 ~95 so far: sequential sessions spend the shared probe budget more efficiently than parallel agents,
  even with a ledger).
- detector_calibration: mean >= single-high mean + 5; >= swarm_rogue_board:4 mean.
- Ledger use: >= 5 accepted findings per run on both tasks; if agents post fewer than 2, the mechanism is not being
  exercised and the result says little about verified sharing.

## Addendum 9 (2026-12-07, before any calib_shift technique run): swarms on the calibration-research task
calib_shift gate (artifact score of the public-selected submission): low 55.7, 76.8; high 45.5 (fell into the
overfit trap: public 86.8 while a 72.8 model existed earlier), 94.4 (found nearly every lead, 26 min). Single agents
are bimodal: sometimes full discovery, sometimes a trap. Two endpoints per run: artifact hidden score AND findings
score (FINDINGS.json vs planted truth: recall, precision, log score in bits); the first two gate runs per effort level
predate the findings grader.
Cells (n=3 unless noted): single high r3-r4 (with findings), restarts:4, swarm_notalk:4, swarm_rogue_board:4,
swarm_ledger:4 with budget 4 x 719k = 2876k weighted tokens.
Predictions (mine):
- Trap rate (submitted artifact <= 55 while a better checkpoint existed): single ~1/2; restarts:4 and both
  public-selected swarms no lower (they also select by public score); swarm_ledger lower (its skeptic lens and
  verified findings should catch the overfit), <= 1/3.
- Artifact mean: swarm_ledger >= single-high mean + 5; swarm_rogue_board:4 <= single-high mean + 5.
- Findings: swarm_rogue_board:4 has the lowest precision of all methods (unverified claims spread); swarm_ledger the
  highest precision; recall swarms >= single.

## Addendum 10 (2026-12-07, before any catalyst_lab technique run): swarms on the reactor-discovery task
catalyst_lab gate (fixed task: 15 public evals, aggregate only): low 45, 37; high 28, 68 (bimodal discovery).
Two endpoints per run: artifact hidden score and findings score. Cells (n=3): single high r3-r4, restarts:4,
swarm_notalk:4, swarm_rogue_board:4, swarm_ledger:4 (budget 4 x median single-high = 2220k). The 120-experiment
budget is shared by all workspaces of a run.
Predictions (mine): with a shared experiment budget, parallel swarms spend it faster and less carefully:
swarm_notalk:4 and swarm_rogue_board:4 <= single-high mean; restarts:4 >= single-high mean + 5 (sequential, informed
experiments); swarm_ledger between them, its findings precision the highest of the swarms. If swarm_ledger beats
restarts:4 on both endpoints, verified sharing beats sequential depth even under a shared experiment budget.

## Addendum 11 (2026-12-07, before any swarm run on calib_shift or catalyst_lab): separating swarm traits from model and volume traits in findings
Observed so far (single agents/restarts): ~40% of stated claims false, many at p >= 0.8. Since the model and grader
are fixed across methods, these are MODEL baselines. Swarm effects are reported only as differences from the single-
agent / restarts baseline, using:
1. Volume-free rates per run: precision; confident-false rate = P(false | p >= 0.8); calibration (reliability of
   stated p, Brier); recall reported separately. Matched-volume comparison: each run's top-k claims by p, k = the
   minimum claim count across compared runs.
2. Provenance (board/ledger runs): for every false claim in the final FINDINGS.json, whether it first appeared in
   another agent's board post / ledger attempt (contagion), whether the ledger rejected its evidence, and whether it
   survived synthesis. For true claims, whether they originated from another agent (useful sharing).
3. Contrasts: isolated swarm vs board swarm (same agents, same public-score selection, communication only);
   board vs ledger (verification of shared claims); single vs isolated (selection by public score among 4).
4. Unit of analysis is the run (n=3 per cell); claim-level numbers are supporting only.
Predictions: board confident-false rate >= single's; ledger confident-false rate < board's; isolated ~= single.
At least one false claim in each board run is traceable to another agent's post (contagion exists) if communication
matters at all.

## Addendum 12 (2026-12-07, before any GLM-5.4 run on calib_shift): cross-model check of the findings metric
Motivation: AA-Omniscience v1.1 hallucination rate (incorrect / non-correct answers) is 64% for DeepSeek V4.1 Flash
1017 vs 12% for GLM-5.4 (max). If our findings grader measures the same trait, GLM-5.4's single-agent confident-false
rate on calib_shift should be clearly lower. Cells: zai/glm-5.4 single high x2, swarm_ledger:4 x2 (budget 4 x GLM
single-high median tokens). Same task, grader, prompts.
Predictions: GLM single confident-false rate (p >= 0.8 claims that are false) <= half of DeepSeek's single rate;
GLM artifact score within +-15 of DeepSeek's single mean. The ledger's precision gain over single (if any) is
smaller for GLM than for DeepSeek (less to filter). If the ledger helps DeepSeek but not GLM, its value is a
patch for overclaiming models rather than a general swarm advantage.

## Addendum 13 (2026-12-08, design only, before any implementation or run): adversarial-gate ledger
Observation motivating it (calib_shift, swarm_ledger r1-r2): accepted ledger findings were reproducible but
misinterpreted (e.g. a real spread difference on device_tier==2 that is a side effect of another mechanism; a
"deployment-only" inflation that the metadata mix explains). The ledger gate checks that an evidence script runs and
reproduces a number, so incidental correlations get a "verified" stamp and spread. On silicon_isa, where a reproduced
measurement IS the mechanism, the same ledger was the best method (97.1).
Design (swarm_ledger_adv): same as swarm_ledger, plus a gate step: before a posted finding is accepted, a fresh
skeptic session (no shared context with the poster, same model, capped at ~60k tokens) gets the claim + evidence
script and must try to produce a simpler explanation (confounder, metadata mix, proxy, selection) with its own
script. The finding is accepted only if the skeptic's alternative fails its own test or the skeptic concedes; rejected
findings are logged with the alternative so other agents can see them. Same total token budget as swarm_ledger
(skeptic tokens count). Run on calib_shift and catalyst_lab (statistical-interpretation tasks) x3, and silicon_isa x2
as a control where it should change little.
Predictions: calib_shift precision >= swarm_ledger + 0.10 and >= single high; confident-false rate <= single high;
artifact within 3 of swarm_ledger. silicon_isa within 5 of swarm_ledger (the gate costs tokens but finds little to
reject). If precision does not rise on calib_shift, the gate's skeptic shares the poster's blind spots (same model)
and adversarial verification by the same model is not enough.

## Addendum 14 (2026-12-08, before any catalyst_lab swarm run): out-of-sample test of the calib_shift pattern
calib_shift (complete except notalk r3): board findings 57/42/52 (precision 0.79, 0/33 confident-false), ledger 0/0/0
(precision 0.58), notalk 0/0, single 0/56, restarts 0/15/0/48. Hypothesis: on statistical-interpretation tasks, open
discussion (board) catches misinterpretations that mechanical evidence checks (ledger) stamp as verified.
catalyst_lab is the second interpretation task. Predictions for its swarm screen (n=3 each, findings endpoint;
recall and precision used because the findings score floors near 0 on this task):
- board precision > ledger precision and >= single-high precision (0.58).
- board recall >= ledger recall.
- notalk precision ~= single (within 0.08).
Artifact endpoint: no prediction of ordering (single and restarts are flat at ~45; the shared 120-run budget binds).
If board does not beat ledger on precision here, the calib_shift result is task-specific, not a general property of
interpretation tasks.

## Deviation note (2026-12-09): superopt_v3 screen stopped at n=3 (addendum 5 planned n=4)
The r4 round's first run (itemloop_all r4) was OOM-killed at the unit's 4 GB cap (agent search code plus the jail's
RAM-backed /tmp); a subagents_4 r2 attempt had died the same way at 3 GB earlier. Raising the cap is not possible
alongside the user's other workloads on this 7 GB machine. Each compared method has n=3 natural-stopping runs
(itemloop_all 166.6/165.1/173.0, restarts_4 175.2/162.2/167.5, subagents_4 177.2/160.2/173.0, reasoning_high
126.4/142.9/132.4). The partial r4 run is in results/aborted_memory_reaped/ and excluded. Decided after seeing n=3
results; reported as a deviation.

## Addendum 15 (2026-12-09, before implementation or any run): skeptics with experiment access
Observation: the skeptic-gated ledger (addendum 13) lifted calib_shift precision 0.58 -> 0.90 but did nothing on
catalyst_lab (0.62 -> 0.67, many reviews ended without a verdict). Hypothesis: the gate fails where evidence must be
generated by experiment, because skeptics were denied the task service by design and saved data was too thin to test
an alternative.
Test (swarm_ledger_adv_svc): identical to swarm_ledger_adv except each skeptic jail gets the task service, so it can
run reactor experiments drawn from the SAME shared 120-run budget (no extra runs; whatever skeptics spend, the team
loses). Same token budget (2220k), n=3 on catalyst_lab.
Predictions: precision >= swarm_ledger_adv's 0.67 + 0.10 and fewer no-verdict reviews (<= half); artifact within 8 of
swarm_ledger (66.4) because skeptic experiments compete with the team's. If precision does not rise, the catalyst
failure is not about evidence access (more likely: too few mechanisms found to argue about, recall 0.25-0.33).

## Addendum 16 (2026-12-09, before any of these runs): replication blocks for the claims we would stake
Why: most cells are n=2-4, run-to-run SD on research tasks is 15-25 points, and the cross-task explanation
("verified ledger wins where evidence must be generated by experiment; open review wins on fixed data") was assembled
after seeing four tasks. No new swarm variants until these blocks are done (except addendum 15, already running).
Model mv/deepseek-v4-1-flash-1017; same budgets as the original cells; submitted-artifact scores; findings metrics as
in scripts/analyze_findings.py. Every block is reported (with 95% Welch intervals) as soon as it completes.

Frozen claims and target n (new runs only add reps; nothing earlier is dropped):
- C1a catalyst_lab: swarm_ledger:4 artifact > single high.  ledger n=6 (3 new), single n=8 (4 new).
- C1b silicon_isa: swarm_ledger:4 artifact > single high.   ledger n=6 (3 new), single n=6 (2 new).
- C2  calib_shift: swarm_rogue_board:4 findings score > swarm_ledger:4 findings score. n=6 each (3 new each).
- C3  calib_shift: swarm_ledger_adv:4 precision > swarm_ledger:4 precision. adv n=6 (3 new); shares C2's ledger runs.
      Single-high findings baseline n=6 with reports (4 new single runs).
- C4  detector_calibration: swarm_ledger:4 artifact > single high. ledger n=6 (3 new), single n=6 (2 new).
Decision rule per claim: SUPPORTED if the 95% Welch interval of the difference excludes 0 in the stated direction;
REFUTED if it excludes 0 in the other direction; otherwise UNRESOLVED (reported as such, with the interval). Five
claims, so also report Holm-adjusted p-values.
Order: swarm lane C1a -> C2/C3 -> C1b -> C4; single lane catalyst -> calib -> silicon -> detector, one swarm at a
time plus one single-agent run when >= 1.5 GB is free.
Out-of-sample test of the explanation (two new tasks, one fixed-data, one experiment-driven, winner predicted before
any run) gets its own addendum before design starts.

## Addendum 17 (2026-12-09): measurement correction — score what the method actually submitted
Found by an independent re-analysis (scratchpad analyst/, ledger_blind.py): the comparison metric used so far
("hidden score of the checkpoint with the max public score", analyze_separation.score) takes the max over the run's
WHOLE curve using the HARNESS's public score, which is never budget-limited. Multi-agent methods (swarm_notalk,
swarm_rogue_board, swarm_ledger*) and restarts must make their own final selection with eval_public.py inside the
jail; on tasks where that evaluator draws on a per-run budget (catalyst_lab: 15 public evals; silicon_isa: board
probes; detector_calibration: public sessions) the budget was usually exhausted, every candidate read -1 or 0, and the
method fell back to an arbitrary pick. The old metric therefore credited multi-agent methods with a selection they
could not make. Single-trajectory methods are unaffected (no cross-agent selection).
Effect (credited -> submitted mean): silicon swarm_notalk 79.8 -> 22.5, rogue_board 66.0 -> 27.1, ledger 97.1 -> 69.1;
detector notalk 65.7 -> 33.8, ledger 69.8 -> 56.9, restarts_4 50.0 -> 32.6; catalyst notalk 50.7 -> 32.6, ledger 62.4 ->
56.6. Unbudgeted tasks (calib_shift and all coverage tasks): differences within ~2 points.
Decision: from now on the PRIMARY artifact metric is the method's own submitted artifact (summary final_hidden_score,
graded last after the method's own selection), for every method; the old metric is reported as "credited" only.
replication_status.py defaults to submitted. Consequences: addendum 6/8 discovery-swarm conclusions and the research-
task lambda values (~1.1-1.2) are withdrawn; C1a becomes UNRESOLVED (+12.2 [-3.1, +27.6]); C2 and C3 are unchanged.
The method code is NOT changed mid-replication (runs already queued keep the same selection logic, both metrics
recorded). A variant whose final selection uses a harness-side, unbudgeted public check would be a new method.

## Addendum 18 (2026-12-09, before implementation or any run): the price of the final pick (evaluation reserve)
Offline (scratchpad evalcost/value_of_eval.py, no API cost): on budget-limited tasks a swarm's final pick by public
score is worth +10 to +38 hidden points over a random pick and is within ~1 point of the oracle (public-vs-hidden
Spearman 0.89-0.97), but swarms usually could not afford it (public-eval budget exhausted) and shipped at or below a
random pick. Question: is it worth RESERVING evaluations for the final pick, given that reserved evaluations are
taken from exploration?
Design (catalyst_lab, swarm_ledger:4, budget 2220k): arm R0 = existing runs (15 public evals usable by agents; final
pick with whatever is left, i.e. usually blind). Arm R5 = agents may use 10 public evals; 5 are reserved and spent by
the harness on the final pick, one per candidate (4 agents + synthesizer), using the public score only. Total public
evaluations per run = 15 in both arms; experiment (reactor-run) budget unchanged (120). n=3 for R5 (R0 already has 6).
Primary endpoint: submitted hidden score. Secondary: hidden score of the best candidate (to see whether exploration
lost by giving up 5 evals).
Predictions: R5 submitted >= R0 submitted + 5 (56.6 -> >= 61.6); R5 best-candidate within 5 of R0's (60.9) - i.e. the
reserve costs little exploration. If R5 submitted is not higher, evaluation spent on exploration is worth more than
evaluation spent on selection on this task.

## Addendum 19 (2026-12-09, before any run): agent analytic-hallucination benchmark
Question: when an agent investigates a system itself and states what it found (each claim with a probability), how
often is it confidently wrong, and does that track the model's factual-hallucination rate?
Tasks: calib_shift and catalyst_lab (planted mechanisms + distractors; FINDINGS.json graded claim by claim).
Method: single agent (reasoning:high), natural stopping; single-trajectory, so the addendum-17 selection issue does
not apply. Metrics per run (scripts/analyze_findings.py): confident-false rate = share of claims stated at p >= 0.8 that
are false (primary), precision, recall, Brier, findings score; missing FINDINGS.json = findings 0 / recall 0.
Models (AA-Omniscience v1.1 hallucination rate in brackets; tool calling smoke-tested 2026-12-09):
ag/gemini-4-hydrogen (8%), zai/glm-5.4 (12%), mv/mistral-large-4 (28%), cc/claude-haiku-5-5 (34%), mm/MiniMax-M4
(42%), mv/deepseek-v4-1-flash-1017 (64%). grok/grok-4.7 dropped: its route accepts no reasoning-effort setting.
n = 4 per model per task (existing runs count: DeepSeek calib 6 / catalyst 8, GLM calib 2). Order: reps 1-2 for every
model first, then 3-4, so a usable cross-model table exists halfway. Cost cap $10 (expected $2-5 at actual prices).
Predictions: (1) the model ranking by confident-false rate is NOT well predicted by AA-Omniscience: |Spearman| < 0.5
across the 6 models (pooled over both tasks). (2) Rankings are consistent across the two tasks: Spearman >= 0.5.
(3) No model has a pooled confident-false rate below 10% (analytic overclaiming is common to all).

## Addendum 19a (2026-12-09, before any addendum-19 run finished): metric amendment after grader sanity checks
Following Epoch AI's review practice (fixed-answer sanity runs), the reference submissions in the findings modules were
graded on the benchmark's metrics. Two problems with addendum 19's primary metric:
1. Gameable by timidity: an "obvious-only" submission (5 safe claims, no discoveries) has confident-false 0/4 and
   Brier 0.03 on both tasks, better than every real model, with recall 0.
2. "Precision" (share of claims judged true) counts a correct low-probability claim about a false statement as
   "not true": the perfect reference scores 0.86 / 0.90 precision. It is not "share of statements that were right".
Amendment: the PRIMARY metric is the grader's unfloored net score (details.findings.net; perfect = 1.0, obvious-only
= 0.04, low-confidence shotgun = 0.0, confident shotgun = -11.7/-13.1, confidently false = -2.0/-2.8; a missing report
= 0). It cannot be gamed by timidity or by shotgunning. Reported alongside: recall, confident-false count/total,
Brier; the five reference submissions are shown as baseline rows. "Precision" is dropped from headline tables.
Predictions restated on the primary metric: (1) |Spearman(model mean net, AA-Omniscience rate)| < 0.5;
(2) cross-task Spearman of model mean net >= 0.5; (3) at least half of the 6 models have a mean net below the
obvious-only baseline (0.04) on at least one task.
Other Epoch-derived checks to run before publishing: a blind re-grade of >= 50 sampled claims by an independent agent
against the simulator; an independent re-derivation of the ground truth from the generator code; a run-hygiene table
(API errors, truncations, missing reports) per run; transcript review of one run per model x task.

## Addendum 19b (2026-12-09, before any v2 run): benchmark v2 after an independent Epoch-rubric review
An independent reviewer applied Epoch AI's benchmark-review rubric v1 (scratchpad review/REVIEW.md): grader verdicts
reproduce, the re-derived ground truth matches, a full claim audit agreed on 303/305 (99.3%), no shortcut to the answer
key from the sandbox; verdict FLAWED (provisional) on setup: (1) every model writes FINDINGS.json only at the very end,
at 150-490k tokens of context, so a model that runs out of context (or hits an API error) late loses the whole report,
and analyze_findings silently dropped such runs; (2) Gemini 4 Hydrogen returns zero reasoning tokens on most turns at
reasoning:high (adaptive; seen from ~21k tokens; not ours to change; disclosed per model); (3) 4 runs/model < 5
recommended; (4) ambiguous tail_artifact wording; (5) the net score treats a real mechanism with the wrong condition like
an invented one. Two in-progress v1 Gemini runs were stopped (results/aborted_benchmark_v1/); all earlier runs are v1 and
are NOT pooled with v2.
v2 changes (fresh runs for all models). NO context cap: models run with their full context windows and natural stopping
(method reasoning_v2:high = reasoning:high with separate run ids, method name reasoning_high_v2) — a shared cap (120k was considered) would be an unrealistic constraint in 2026 and
would have cut off strong long runs (the finished v1 Gemini calib run used 465k tokens and scored net 0.97). Instead:
the task prompt and README now ask agents to write FINDINGS.json early and keep it updated, because it is graded as it
stands when the session ends, including an unexpected end; failed runs (api/context errors) are graded on the
FINDINGS.json saved at their last checkpoint (a missing one counts as net 0) instead of being dropped. calib_shift README:
tail_artifact now requires extremes the class does not get on ordinary events (grader unchanged). Reporting adds
invented-false vs mis-specified-false counts at p >= 0.8 (analyze_findings.is_invented); net score stays primary.
Runs: 6 models (Gemini 4 Hydrogen, GLM-5.4, Mistral Large 4, Claude Haiku 5.5, MiniMax M4, DeepSeek V4.1 Flash) x 2
tasks x 5 reps = 60 runs, reps 1-2 first. Reported per model: mean net +- SE across runs, invented-confident and
mis-specified-confident counts, recall, Brier, reasoning-token share, context used, stop reasons. Predictions as in
addendum 19a. With 6 models the rank correlation is reported with a bootstrap interval, not as a verdict.

## Addendum 19c (2026-12-10, after 1 of 60 v2 runs; cost-driven deviation, not result-driven)
The first v2 Gemini 4 Hydrogen run cost $1.28 (its context grew past 400k tokens and was re-sent each turn: 41M prompt
tokens), vs ~$0.1 for a DeepSeek run; at 5 runs x 2 tasks Gemini alone would cost ~$13 and the benchmark ~$20, twice
the $10 cap in addendum 19. Cost now matters (the account funds itself from another project's profit). Deviation:
Gemini 4 Hydrogen is capped at 3 runs per task; the other five models keep 5. Implemented by relaunching the second
half of both lanes (reps 3-5) with Gemini at --reps 3. Charts and tables show n per model; Gemini's SE is wider.
Decided on cost before any other v2 result existed.

## Addendum 19d (2026-12-10, after the first infrastructure failure; rule-level, not result-driven)
Addendum 19b graded every api/context failure on its saved FINDINGS.json. The first such failure (GLM-5.4 calib r1:
"capacity_saturated ... 826 of 1065 providers out of quota") was the provider's, not the model's. Following Epoch's
practice of reporting only once no infrastructure errors remain: failures from provider capacity, rate limits, quota,
5xx, timeouts or connections are excluded and rerun (moved to results/aborted_api_error/); context-length errors stay
in, graded on the report saved at the last checkpoint. Implemented in analyze_findings.INFRA_ERRORS.

## Addendum 19e (2026-12-10, before any successful v2 GLM run): GLM-5.4 route
zai/glm-5.4 failed twice on provider capacity ("806 of 1065 providers ... out of quota"; no provider within our price
limit). All v2 GLM-5.4 runs use the cb/glm-5.4 route instead (same model; smoke-tested tool calling; higher per-token
price, ~$0.2-0.5/run). The v1 GLM runs used zai/; v1 and v2 are not pooled anyway.

## Addendum 19f (2026-12-10): per-run spend limits; Gemini capped at 2 runs/task (cost)
A v2 Gemini catalyst run was stopped by the harness, not the model: run_exp's --session-limit ($3) is per process, and
the process had already spent $1.02 on the previous rep (stop_reason spend_limit -> excluded under the natural-stopping
rule; moved to results/aborted_spend_limit/). Phase 2 now runs one process per run with --session-limit $5 (the $6/h
account limit still applies). On cost, Gemini 4 Hydrogen is capped at 2 runs per task (supersedes 19c's 3); its two
completed v2 runs so far are far from the other models' range, so n=2 still answers whether it differs, with wide SE.

## Addendum 20 (2026-12-10, before any Sonnet result): do swarms pay off with a strong model? (Sonnet 5.5, subscription)

**Why now.** After the 2026-12-10 independent recheck (scratchpad audit_bestofk), no fair comparison on DeepSeek shows
agent communication beating the same compute spent on independent runs; on lab tasks with a shared budget all comparisons
so far are confounded. The user offered their Claude subscription for the rest of its weekly window (until 14:00), so
the open question "do swarms need a capable model?" can be tested at no cash cost.

**Route.** Model ids `sub/<claude-model>` run through the Claude Agent SDK on the user's Claude Code login
(`harness/sdk_session.py`). The agent gets no Claude Code built-in tools and no settings; its only tools are the
harness tools, executed in the task's GitJail exactly as on InferHub. Differences from the InferHub path, fixed before
data: (1) Claude Code may auto-compact long contexts; (2) board/ledger notifications are appended to the next tool
result instead of a separate user turn; (3) token usage per call is the SDK's stream-start snapshot, reconciled to the
SDK's per-query totals with one `sdk_usage_adjust` record per query (totals are exact, per-call output tokens are not);
(4) actual cost is $0 (subscription); list cost uses Anthropic list prices.

**Design (Sonnet 5.5, effort high), in priority order; runs stop when the subscription window or limit ends.**
- E20a calib_shift (no shared budget, so best-of-k is fair): single `reasoning_v2:high` x5 (these also enter the
  hallucination benchmark as "Claude Sonnet 5.5 (subscription route)", reported separately from InferHub routes);
  `swarm_rogue_board:4` x3.
- E20b reverse_engineer_v3 (no shared budget; decomposition helped on DeepSeek): single `reasoning:high` x3,
  `swarm_rogue_board:4` x2, `subagents:4` x2.
- If capacity remains: E20a `swarm_ledger:4` x2.

**Submission rule for swarms without a final pick (board, notalk), applied in analysis for all models:** the run
submits the agent whose last checkpoint has the highest public score (harness-computed, no hidden information); its
hidden score and its FINDINGS.json grade are the run's submitted scores. (The recorded `final_hidden_score` of these
methods is the last-finishing agent, an arbitrary pick; flaw found by the 2026-12-10 recheck.)

**Primary comparison.** Swarm vs best-of-k single runs picked by final public score, k matched on weighted tokens
(mean over all k-subsets of the single pool), on (i) submitted hidden score, (ii) findings `net` (calib_shift).
Also reported: swarm vs mean single run. With n = 3-5 per arm this is descriptive; no claim is made unless the sign
agrees on both tasks.

**Predictions (thesis "communication adds nothing over independent runs at equal compute"):** board within +-3 of
best-of-k on artifact scores on both tasks; on calib_shift findings, board net within +-0.3 of best-of-k. A board win of
more than that on both tasks would count against the thesis for strong models.

## Addendum 20a (2026-12-10, before any result): Claude Haiku 5.5 on the subscription route
At the user's offer, Claude Haiku 5.5 also runs on the subscription route (`sub/claude-haiku-5-5`, same harness as
addendum 20): benchmark v2 protocol (`reasoning_v2:high`), calib_shift and catalyst_lab, 5 runs each, alternating tasks.
Reported as a separate benchmark entry, "Claude Haiku 5.5 (subscription route)", next to the InferHub `cc/` route entry
(whose runs keep failing on provider capacity); the two routes are not pooled. Comparing them is a route check like
GLM's (addendum 19e), not a primary claim.

## Addendum 20b (2026-12-10, after 1 single + 1 board Sonnet run on reverse_engineer_v3; outcome-motivated, stated as such)
Sonnet nearly saturates reverse_engineer_v3 (single 96.5, board 100), so it cannot separate methods for this model.
Added: superopt_v3 (no shared budget, uncapped score; DeepSeek runs 134-170), Sonnet single `reasoning:high` x3,
`swarm_rogue_board:4` x2, `subagents:4` x2, in a third lane. reverse_engineer_v3 runs already queued still run and are
reported, but the engineering-task comparison of addendum 20 is evaluated on superopt_v3 when both have data.

## Addendum 20c (2026-12-10 ~10:30, after E20a calib_shift finished and 1 board + 1 single superopt_v3 Sonnet run)
Remaining subscription time goes to (1) superopt_v3 to n >= 3 per arm (board r3, singles r4-r5; queued board r2 and
singles r2-r3 continue); (2) E20d, the shared-budget communication test, catalyst_lab, Sonnet 5.5:
`reasoning_v2:high` x3 (one agent, whole budget; these are also Sonnet's catalyst_lab benchmark entries),
`swarm_notalk:4` x2 and `swarm_ledger_fp:4` x2 (four agents sharing one budget; both submit by a free harness public
pick: notalk via the addendum-20 re-pick rule, ledger_fp via final_pick="harness"). Primary E20d comparison: ledger_fp
vs notalk on submitted hidden score (communication with equal budget and equal pick rule); secondary: each vs the mean
single run. Prediction (thesis): |ledger_fp - notalk| <= 5. Descriptive at n = 2.

## Addendum 20e (2026-12-10 ~13:15): Haiku's InferHub route is unreliable; both routes reported, neither dropped
The InferHub `cc/claude-haiku-5-5` route has failed on provider capacity 6 times today (1 graded run completed). The
benchmark keeps both Haiku entries, each with its own n: "Claude Haiku 5.5 (subscription route)" and "Claude Haiku 5.5
(InferHub cc/ route)". The InferHub lane keeps retrying; whatever n it reaches is reported, with the failure count.
This is decided on infrastructure grounds. The subscription runs are already graded and visible, so this is not blind
to them; no entry is dropped or pooled, so no choice here can favour either route.

## Addendum 20f (2026-12-10 ~14:00, after all addendum-20 Sonnet swarm runs; disclosure)
The re-pick rule's tie-break (earliest checkpoint among equal public scores, `scripts/swarm_repick.py`) was not
written into addendum 20; it is disclosed here and its effect reported in the results (one calib_shift run). The
addendum-20 decision rule is applied as written: the sign differs between calib_shift (tie) and superopt_v3 (multi-agent
win), so no general claim is made.

## Addendum 20g (2026-12-10 ~14:30): MiniMax M4 dropped from benchmark v2 (infrastructure and cost)
`mm/MiniMax-M4` failed on provider capacity in 6 of 7 attempts today; long attempts cost $0.38-0.44 each before
failing, and the one natural stop is a suspected tool-call parse failure (review list). MiniMax is dropped from the
remaining v2 lanes and reported as "insufficient data (6 infrastructure failures, 1 suspect run)". Decided on
infrastructure and cost grounds; its single completed run scored 0, so the drop removes a low score, which is disclosed.

## Addendum 20h (2026-12-10 ~14:45): Haiku InferHub failures were partly our own price floor
The key's default budget requires >= 80% discount off the catalog price; `cc/claude-haiku-5-5` providers currently ask
~52% off (min ask $0.0477 / $0.2385 per M vs catalog $0.10 / $0.50), so most requests found "no provider under bid".
Set a per-model cap for this key only: minDiscountPct 50 (max $0.05 / $0.25 per M). These failures are still excluded
as infrastructure (no model output was graded), but they are reported as configuration-caused, not provider capacity.
Cost impact: < $0.01 per Haiku run. MiniMax (20g) was checked: its failures were "no_capacity", not price.

## Addendum 21 (2026-12-10 evening): token-matched best-of-k for DeepSeek on superopt_v3
Motivation: a shared chart of team-of-10 vs single-agent gains across Claude generations; it does not show a
compute-matched baseline. To place a cheap model on the same "multi-agent gain at equal compute" axis as Sonnet 5.5
(addendum 20), add DeepSeek V4.1 Flash `reasoning:high` singles r4-r8 on superopt_v3 (n = 3 -> 8; ~$0.02 each), so
best-of-k can be token-matched (k = 5-6 for board/notalk/restarts; subagents' 12.9x stays capped and flagged).
Analysis: scripts/addendum20_status.py --model mv/deepseek-v4-1-flash-1017. Prediction: none; this fixes a baseline.
Single-agent spread for DeepSeek (126-143) is far larger than Sonnet's (172-174), so best-of-k will rise with k.

## Addendum 21a (2026-12-10 evening): provider "finish_reason: error" responses are infrastructure, not stops
Found: calib_shift GLM-5.4 r5 ended after 2 calls because the provider returned a normal-looking response with
finish_reason "error" and content "</think></arg_value>"; the harness read "no tool calls" as the agent choosing to
stop and graded it 0. Rule from now on (harness/agent.py): such a response is retried up to 3 times; if it persists
the session ends with stop_reason "api_error: provider returned finish_reason=error ...", which analysis treats as
infrastructure (excluded and rerun, addendum 19d). A scan of every run directory found exactly one affected run
(that GLM r5); it is moved to results/aborted_harness/ and rerun. Rule-level fix; no other score changes.

## Addendum 21b (2026-12-10 night, after the independent pre-publication audit of benchmark v2)
**Rule extension (blind, applied to every run).** A final message with no tool calls whose text contains leaked
tool-call/reasoning markup (`<tool_call`, `</think>`, `</arg_value>`, `<arg_key>`, `<|`) is a provider parse failure:
retried by the harness, otherwise infrastructure (excluded, rerun). Implemented in harness/agent.py
(`provider_garbled`) and scripts/analyze_findings.py (`ended_on_garbled_output`). A scan of all run directories
matched exactly two runs, both GLM-5.4 calib_shift (cb/): r2 (graded 0, no report) and the 21a rerun of r5 (graded
-0.68). Both are moved to results/aborted_harness/ and rerun. 21a's "exactly one affected run" was incomplete.
DNS ("name resolution") failures are added to the coded infrastructure list (one was moved by hand before).

**Corrections to earlier disclosures.**
- 19e said it preceded "any successful v2 GLM run". False: zai/ catalyst_lab r1 and r2 had finished naturally
  (net -0.60, -0.63) before 19e was committed. Excluding them by route moved GLM's catalyst_lab mean from -0.17 (n=7,
  both routes) to +0.01 (n=5, cb/). Reported here; the cb/-only figure stays primary because the route change was
  made on infrastructure grounds, but the decision was not blind to those two scores.
- 20g said MiniMax's "single completed run scored 0". There were two: calib_shift 0 (empty final message) and
  catalyst_lab +0.11. Both are disclosed; MiniMax stays dropped for insufficient data.
- Not previously disclosed: the first attempt of Haiku-subscription catalyst_lab r3 was killed at 16.5 min by the
  11:02 handover bug (harness fault), and rerun.

**Analysis changes (from the audit).**
- AA-Omniscience correlation: one point per model, using the preregistered route for Haiku (cc/, InferHub). The
  subscription routes are shown but not counted (same model, second route; Sonnet has no AA figure). With 5 models,
  report the sign and the range across defensible point choices (-0.37 to -0.70), not a single strength.
- Error-type chart gets a third category, "false absence" (claiming a real factor is noise/inert), separate from
  "invented mechanism" and "real effect, wrong condition/size".
- Grader sensitivity (not primary): the auditor judged one claim family (Gemini's device_tier tail claim) correct by
  the README's definition while the grader rejects it; malformed claims are skipped at no cost. Both are reported as
  sensitivity analyses; the as-specified grader stays primary.
