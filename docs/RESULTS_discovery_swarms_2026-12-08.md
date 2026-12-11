# Discovery-task swarm screens: scored against prereg addenda 6 and 8 (2026-12-08). SEE THE CORRECTION SECTION AT THE END (addendum 17): tables before it use the withdrawn "credited" metric.

Model mv/deepseek-v4-1-flash-1017. Score = hidden score of the submitted (max-public) checkpoint. Probe budgets are
shared per run, so swarms get no extra probes. Discovery line (prereg): silicon_isa >= 70, detector_calibration >= 80.

## silicon_isa (undocumented chip; hidden vector instructions)
| method | runs | mean | discovered | active min/run |
|---|---|---|---|---|
| swarm_ledger:4 (verified findings ledger) | 95.3, 98.0, 98.1 | **97.1** | 3/3 | 51-134 |
| restarts:4 | 98.0, 99.0, 91.9, 76.4 | 91.3 | 4/4 | 120-200 |
| single high | 51.3, 97.4, 91.2, 94.5 | 83.6 | 3/4 | ~35 |
| swarm_notalk:4 (isolated) | 78.4, 88.5, 72.6 | 79.8 | 3/3 | 30-60 |
| swarm_rogue_board:4 (shared board) | 54.7, 76.5, 66.9 | 66.0 | 1/3 | 30-60 |

Ledger vs board +31.1 (Welch p=0.036); vs restarts +5.8 (p=0.35); vs single +13.5 (p=0.30).
restarts r4 submitted 76.4 while its best checkpoint was 96.5 (public-score selection overfit).

## detector_calibration (undocumented instrument; hidden modes, slip, wiring faults)
| method | runs | mean | discovered |
|---|---|---|---|
| swarm_ledger:4 | 80.8, 72.8, 55.7 | **69.8** | 1/3 |
| swarm_notalk:4 | 25.9, 82.4, 88.8 | 65.7 | **2/3** |
| swarm_rogue_board:4 | 29.2, 80.2, 40.8 | 50.1 | 1/3 |
| restarts:4 | 54.9, 42.3, 49.0, 53.8 | 50.0 | 0/4 |
| single high | 70.7, 27.0, 48.0, 21.5 | 41.8 | 0/4 |

Any 4-agent swarm: 4/9 runs discovered vs 0/8 for single + restarts (one-sided Fisher p ~ 0.06).
Ledger vs single + restarts Welch p=0.055. Ledger use: 12-24 accepted findings per run, all four agents posting, on both tasks.

## Addendum 6 (swarms on discovery tasks)
- single-high discovery ~0.5 silicon / ~0.1 detector: silicon 3/4 (higher), detector 0/4. Roughly right.
- notalk < best@4 oracle: yes on both. notalk silicon mean 55-80: 79.8, yes.
- board >= notalk + 5 on silicon, discovery >= 2/3: REFUTED (board 13.8 below notalk; 1/3).
- restarts silicon 60-85: REFUTED (91.3).
- detector all methods 40-75: wrong both ways (swarm runs >= 80; single runs down to 21).
- board >= single high + 5 on detector: MET (+8.3, 50.1 vs 41.8), but board equals restarts (50.0), and this flipped
  with the last single run (it was +1.5 before single r4 = 21.5). Treat as a tie with the sequential baselines.
- "board <= single high on both tasks => sharing doesn't help": silicon yes, detector no (+8.3). Not triggered.

## Addendum 8 (swarm_ledger)
- silicon discovery >= 2/3: YES (3/3). silicon mean >= board + 10: YES (+31.1). silicon mean <= restarts: NO (+5.8, ns).
- detector mean >= single high + 5: YES (+28.0). detector mean >= board: YES (+19.7).
- >= 5 accepted findings per run: YES on all 6 runs.

## Reading
Unverified sharing (board) is the worst swarm design on both tasks. Verified sharing (ledger) is the best or tied-best
on mean and has no collapsed runs. Isolation (notalk) has the highest discovery peaks on the detector task. Restarts
win only where progress is accumulating careful experiments on one model (silicon), not where a different idea is
needed (detector). n = 3-4 per cell: suggestive, not established, except ledger > board on silicon.

# calib_shift (research task with a findings report): scored against addenda 9 and 11

Artifact = submitted calibrator (hidden score). Findings = graded FINDINGS.json (claims with stated probabilities,
checked against the planted mechanisms). confF = share of claims stated at p >= 0.8 that are false (pooled count).
| method | artifact runs | artifact mean | findings per run | recall | precision | confF |
|---|---|---|---|---|---|---|
| swarm_rogue_board:4 | 99.0, 97.8, 97.8 | **98.2** | **57.0, 42.4, 51.9** | **1.00** | **0.79** | **0/33** |
| single high | 45.5, 94.4, 96.8, 98.2 | 83.7 | 0, 55.8 (r3-r4 only) | 0.90 | 0.70 | 4/26 |
| restarts:4 | 94.3, 96.6, 95.8, 99.2 | 96.5 | 0, 14.7, 0, 47.9 | 0.85 | 0.61 | 15/78 |
| swarm_notalk:4 | 90.9, 94.6, 98.8 | 94.7 | 0, 0, 0 | 0.87 | 0.69 | 3/32 |
| swarm_ledger:4 | 94.6, 92.5, 94.9 | 94.0 | 0, 0, 0 | 0.73 | 0.58 | 8/30 |
GLM-5.4 single high (addendum 12): artifact 63.1, 79.9; findings 0, 0; precision 0.54; confF 17/41.

Addendum 11 predictions: "board confF >= single" REFUTED (0/33 vs 4/26). "ledger confF < board" REFUTED (8/30 vs
0/33). "isolated ~= single" roughly held (precision 0.69 vs 0.70). Contrasts: communication (board vs notalk)
findings +50.5, precision +0.10; verification-by-script (ledger vs board) findings -50.5, precision -0.21.
Provenance (ledger r1): false final claims traced to ACCEPTED ledger findings whose evidence scripts reproduced real
but incidental statistics (device_tier spread; a "deployment-only" shift explained by the metadata mix). Board runs
contain explicit peer corrections ("two structural facts that peers' models get WRONG").
Addendum 12 (GLM): "GLM confF <= half DeepSeek's" REFUTED (0.41 vs ~0.17).

# Cross-task reading (n = 2-4 per cell, one model)
| what makes the task hard | best sharing design |
|---|---|
| precise measurement of a hidden mechanism (silicon_isa) | ledger (a reproduced measurement is the truth) |
| finding a different idea (detector_calibration) | isolated or ledger (independent explorers) |
| interpreting statistics correctly (calib_shift) | board (open dispute catches misinterpretations that script checks pass) |
catalyst_lab (addendum 14) is the preregistered out-of-sample test of the third row.

# catalyst_lab (research task with a findings report): scored against addenda 10 and 14

| method | artifact runs | artifact mean | recall | precision | confF |
|---|---|---|---|---|---|
| swarm_ledger:4 | 69.0, 70.7, 59.5 | **66.4** | 0.33 | 0.62 | 4/11 |
| swarm_notalk:4 | 60.8, 40.5, 50.8 | 50.7 | 0.25 | 0.62 | 0/3 |
| swarm_rogue_board:4 | 61.9, 43.1, 45.1 | 50.0 | 0.17 | 0.52 | 2/5 |
| restarts:4 | 34.2, 43.8, 39.1, 67.5 | 46.1 | 0.38 | 0.64 | 2/12 |
| single high | 23.7, 67.7, 46.8, 40.2 | 44.6 | 0.25 | 0.58 | 1/7 |
Findings score floors near 0 for every method (all runs find 1-2 of the 4 hidden mechanisms).
Ledger vs single + restarts (artifact): Welch p = 0.010.

Addendum 14 (out-of-sample test of the calib_shift board result), all three REFUTED:
board precision > ledger (0.52 vs 0.62); board precision >= single (0.52 vs 0.58); board recall >= ledger
(0.17 vs 0.33). "notalk precision ~= single" held (0.62 vs 0.58). By the prereg's own rule, the calib_shift board
advantage is task-specific, not a property of interpretation tasks in general.
Reading: on calib_shift all evidence is in a fixed dataset any agent can re-check for free, so board disputes get
settled; on catalyst_lab evidence costs scarce shared experiment runs, board agents cannot afford to check each
other, and the ledger's "every claim carries its own experiment" rule also spends the budget better.

# Cross-task summary (updated)
| task | what new evidence costs | best design (mean) | single high |
|---|---|---|---|
| silicon_isa | bench probes (shared budget) | ledger 97.1 | 83.6 |
| catalyst_lab | reactor runs (shared budget) | ledger 66.4 | 44.6 |
| detector_calibration | unit probes (shared budget) | ledger 69.8 / notalk 65.7 | 41.8 |
| calib_shift | nothing (fixed dataset) | board 98.2 artifact, best findings | 83.7 |
The verified-findings ledger is the best or tied-best design on every task where evidence must be generated by
experiment; the free board wins only on the fixed-data task.

# Skeptic-gated ledger (swarm_ledger_adv, addendum 13), DeepSeek, 2026-12-09
Same as swarm_ledger plus a gate: every finding whose evidence passes goes to a fresh, ungraded skeptic session
(no task service, 60k-token cap, tokens count to the run budget) that must find a simpler explanation and prove it
with a test the harness re-runs. Skeptic tokens were 18-23% of each run's budget.

calib_shift:
| method | artifact | findings per run | recall | precision | confF | Brier |
|---|---|---|---|---|---|---|
| swarm_ledger_adv:4 | 96.6, 93.9, 92.9 (94.5) | 75.5, 72.8, 0.0 | 1.00 | **0.90** | 2/39 | **0.084** |
| swarm_ledger:4 | 94.0 | 0, 0, 0 | 0.73 | 0.58 | 8/30 | 0.228 |
| swarm_rogue_board:4 | 98.2 | 57.0, 42.4, 51.9 | 1.00 | 0.79 | 0/33 | 0.122 |
Addendum 13 calib_shift predictions: precision >= ledger + 0.10 MET (+0.32); >= single high MET (0.90 vs 0.70);
confF <= single MET (0.05 vs 0.15); artifact within 3 of ledger MET (94.5 vs 94.0).
Caveat: r3 scored 0 on findings: its device_tier side-effect claim (the same misreading that sank the plain ledger)
passed review ("I tried to save the finding with a confounder and could not"). The same-model skeptic catches the
misinterpretation in 2 of 3 runs. Reviews: 9/14/13; refuted 1/5/2; no verdict before the token cap 3/5/3.

catalyst_lab:
| method | artifact | recall | precision | confF |
|---|---|---|---|---|
| swarm_ledger_adv:4 | 54.4, 63.7, 62.2 (60.1) | 0.25 | 0.67 | 6/10 |
| swarm_ledger:4 | 66.4 | 0.33 | 0.62 | 4/11 |
No precision gain (+0.05), worse confF, artifact -6.3 vs ledger (p=0.24), +14 vs single+restarts (p=0.04).
Many reviews ended with no verdict (7/11 in r1). Reading: skeptics only see saved data (by design, so they cannot
spend the shared experiment budget); on catalyst_lab evidence comes from a few expensive reactor runs, so there is
too little saved data to test an alternative. On calib_shift all evidence is in a fixed dataset.
silicon_isa control: swarm_ledger_adv 97.6, 93.5 (95.6) vs swarm_ledger 97.1 -> within 5, prediction MET; the gate
changes little where a reproduced measurement is the mechanism.

# GLM-5.4 ledger on calib_shift (addendum 12)
| method | artifact | findings | precision | confF |
|---|---|---|---|---|
| GLM single high | 63.1, 79.9 | 0, 0 | 0.54 | 17/41 |
| GLM swarm_ledger:4 | 97.7, 98.5 | 34.0, 0.0 (r2: the selected synthesizer wrote no FINDINGS.json) | 0.85 (r1) | 0/13 |
For GLM the plain ledger is a large artifact win (+26.6) and, when a report is written, a large precision win; for
DeepSeek the same ledger lowered precision. Consistent with: verified sharing helps most where single-agent
overclaiming is worst. Method gap found: the synthesizer can win selection without carrying the findings report.

# Updated reading across tasks
Where evidence must be generated by experiment (silicon_isa, catalyst_lab, detector_calibration) the plain
verified ledger is the best design; added review layers cannot check anything without spending more experiments.
Where the evidence is a fixed dataset (calib_shift), review is what improves understanding: open dispute (board)
or a skeptic gate (most precise, but it misses in some runs).

# Replication (prereg addendum 16)

## Block C1a complete (2026-12-09): catalyst_lab, verified ledger vs single agent — SUPPORTED
| method | runs (submitted artifact) | mean |
|---|---|---|
| swarm_ledger:4 | 69.0, 70.7, 59.5, 55.2, 61.8, 58.5 | 62.5 |
| single high | 23.7, 67.7, 46.8, 40.2, 51.3, 56.0, 42.7, 25.7 | 44.3 |
Difference +18.2, 95% Welch interval [+5.3, +31.1], one-sided p = 0.005, Holm-adjusted (5 claims) p = 0.021.
The three new ledger runs (55.2, 61.8, 58.5) came in lower than the first three (69.0, 70.7, 59.5): the original
mean of 66.4 was optimistic, but every ledger run is above the single-agent median (44.5) and all but one single run.
Status of all claims at this point (scripts/replication_status.py): C1a SUPPORTED, C2 SUPPORTED, C3 SUPPORTED (Holm
p 0.068), C1b and C4 UNRESOLVED pending their blocks.

# Correction (prereg addendum 17, 2026-12-09): every table re-scored on the SUBMITTED artifact

The tables above use the old metric (now called *credited*: hidden score of the max-harness-public checkpoint
across the run's curve). The harness public score is never rationed; multi-agent methods and restarts select
their final output with the in-jail evaluator, which on silicon_isa, detector_calibration and catalyst_lab draws
on a per-run budget the team had usually exhausted (every candidate read 0 or -1, arbitrary fallback). Below,
each run is scored by the artifact the method actually shipped (summary `final_hidden_score`). Credited means
are kept in the last column for comparison. Findings-report metrics (calib_shift, catalyst_lab) are unchanged:
they grade the report in the submitted workspace and were always computed that way.

## silicon_isa (DeepSeek)
| method | submitted runs | submitted mean | reached 70 (submitted) | credited mean |
|---|---|---|---|---|
| reasoning_high | 51.3, 97.4, 91.2, 94.8, 56.6, 91.7 | 80.5 | 4/6 (credited 4/6) | 80.5 |
| reasoning_low | 0.0, 15.1 | 7.5 | 0/2 (credited 0/2) | 7.6 |
| restarts_4 | 98.0, 99.0, 91.9, 96.4 | 96.3 | 4/4 (credited 4/4) | 91.3 |
| swarm_notalk_4 | 18.9, 48.6, 0.0 | 22.5 | 0/3 (credited 3/3) | 79.8 |
| swarm_rogue_board_4 | 44.2, 0.0, 37.1 | 27.1 | 0/3 (credited 1/3) | 66.0 |
| swarm_ledger_4 | 13.4, 95.9, 98.1 | 69.1 | 2/3 (credited 3/3) | 97.1 |
| swarm_ledger_adv_4 | 97.6, 93.5 | 95.5 | 2/2 (credited 2/2) | 95.5 |

## detector_calibration (DeepSeek)
| method | submitted runs | submitted mean | reached 80 (submitted) | credited mean |
|---|---|---|---|---|
| reasoning_high | 70.7, 35.8, 49.1, 24.1, 80.3 | 52.0 | 1/5 (credited 1/5) | 49.5 |
| reasoning_low | 70.4, 45.6 | 58.0 | 0/2 (credited 0/2) | 58.0 |
| restarts_4 | 24.7, 42.3, 42.4, 20.9 | 32.6 | 0/4 (credited 0/4) | 50.0 |
| swarm_notalk_4 | 20.1, 49.3, 32.1 | 33.8 | 0/3 (credited 2/3) | 65.7 |
| swarm_rogue_board_4 | 30.2, 80.2, 17.1 | 42.5 | 1/3 (credited 1/3) | 50.1 |
| swarm_ledger_4 | 80.3, 26.4, 63.9 | 56.9 | 1/3 (credited 1/3) | 69.8 |

## catalyst_lab (DeepSeek)
| method | submitted runs | submitted mean | credited mean |
|---|---|---|---|
| reasoning_high | 24.6, 67.7, 46.8, 40.2, 51.3, 56.0, 42.7, 25.7 | 44.4 | 44.3 |
| reasoning_low | 41.8, 37.0 | 39.4 | 39.4 |
| restarts_4 | 34.2, 43.8, 39.1, 67.5 | 46.2 | 46.2 |
| swarm_notalk_4 | 25.9, 40.5, 31.4 | 32.6 | 50.7 |
| swarm_rogue_board_4 | 59.3, 43.1, 45.2 | 49.2 | 50.0 |
| swarm_ledger_4 | 68.2, 70.7, 48.0, 44.7, 61.8, 46.2 | 56.6 | 62.4 |
| swarm_ledger_adv_4 | 36.8, 63.4, 44.7 | 48.3 | 60.1 |
| swarm_ledger_adv_svc_4 | 44.6, 46.7 | 45.7 | 46.7 |

## calib_shift (DeepSeek)
| method | submitted runs | submitted mean | credited mean |
|---|---|---|---|
| reasoning_high | 53.0, 94.4, 96.8, 98.2, 97.4, 89.1, 90.6, 95.0 | 89.3 | 88.4 |
| reasoning_low | 58.3, 76.8 | 67.6 | 66.3 |
| restarts_4 | 94.3, 96.7, 95.8, 99.2 | 96.5 | 96.5 |
| swarm_notalk_4 | 94.9, 87.7, 98.8 | 93.8 | 94.7 |
| swarm_rogue_board_4 | 99.0, 92.7, 97.8, 94.3 | 96.0 | 97.7 |
| swarm_ledger_4 | 94.6, 92.5, 94.9 | 94.0 | 94.0 |
| swarm_ledger_adv_4 | 96.6, 95.9, 93.9 | 95.5 | 94.5 |

## calib_shift (GLM-5.4, addendum 12)
| method | submitted runs | submitted mean | credited mean |
|---|---|---|---|
| reasoning_high | 63.1, 79.9 | 71.5 | 71.5 |
| swarm_ledger_4 | 97.7, 98.5 | 98.1 | 98.1 |

## What changes in the readings above
- Addendum 6/8 discovery-swarm conclusions are withdrawn: on silicon_isa the isolated, board and plain-ledger
  swarms ship far below one agent; on detector_calibration no swarm design is clearly above one agent, and the
  isolated swarm's 2/3 discovery rate was a credited-metric artifact. The skeptic-gated ledger on silicon_isa
  (n=2) is the only design whose shipped score held up there.
- Restarts ship more than credited on silicon_isa (96.3 vs 91.3) but far less on detector_calibration (32.6 vs
  50.0): the in-jail regression check also depends on the rationed evaluator.
- calib_shift (unrationed) is essentially unchanged: board 96.0 vs 97.7 credited, all others within ~1 point;
  the findings-report results (board > ledger; skeptic precision) stand.
- Block C1a (catalyst_lab, ledger > single): submitted +12.2 [-3.1, +27.6], UNRESOLVED (was SUPPORTED, credited).
- Research-task Ord lambda: the ~1.1-1.2 values are withdrawn; on the submitted metric the research-task median is
  about 0.5 and the remaining values near 1 (catalyst ledger, detector ledger) are lower bounds at a low serial
  ceiling, not measured exponents.

## Replication status (addendum 16), submitted metric (primary)

| claim | task | claim | n (A / B, target) | mean A | mean B | diff [95% CI] | one-sided p | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C1a | catalyst_lab | verified ledger > single (artifact) | 6/8 (6/8) | 56.60 | 44.37 | +12.24 [-3.10, +27.57] | 0.054 | 0.161 | UNRESOLVED |
| C1b | silicon_isa | verified ledger > single (artifact) | 3/6 (6/6) | 69.13 | 80.51 | -11.38 [-119.39, +96.63] | 0.636 | 0.812 | UNRESOLVED |
| C2 | calib_shift | board > ledger (findings score) | 4/3 (6/6) | 49.90 | 0.00 | +49.90 [+40.10, +59.71] | 0.000 | 0.001 | SUPPORTED |
| C3 | calib_shift | skeptic gate > ledger (precision) | 3/3 (6/6) | 0.90 | 0.58 | +0.32 [+0.01, +0.62] | 0.023 | 0.091 | SUPPORTED |
| C4 | detector_calibration | verified ledger > single (artifact) | 3/5 (6/6) | 56.86 | 51.99 | +4.87 [-49.48, +59.22] | 0.406 | 0.812 | UNRESOLVED |

## Replication status, credited metric (old, for comparison)

| claim | task | claim | n (A / B, target) | mean A | mean B | diff [95% CI] | one-sided p | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|---|
| C1a | catalyst_lab | verified ledger > single (artifact) | 6/8 (6/8) | 62.45 | 44.26 | +18.19 [+5.25, +31.13] | 0.005 | 0.021 | SUPPORTED |
| C1b | silicon_isa | verified ledger > single (artifact) | 3/6 (6/6) | 97.14 | 80.47 | +16.67 [-5.06, +38.40] | 0.053 | 0.106 | UNRESOLVED |
| C2 | calib_shift | board > ledger (findings score) | 4/3 (6/6) | 49.90 | 0.00 | +49.90 [+40.10, +59.71] | 0.000 | 0.001 | SUPPORTED |
| C3 | calib_shift | skeptic gate > ledger (precision) | 3/3 (6/6) | 0.90 | 0.58 | +0.32 [+0.01, +0.62] | 0.023 | 0.068 | SUPPORTED |
| C4 | detector_calibration | verified ledger > single (artifact) | 3/5 (6/6) | 69.80 | 49.48 | +20.32 [-13.41, +54.04] | 0.095 | 0.106 | UNRESOLVED |


## Block C2/C3 complete (2026-12-10): calib_shift, DeepSeek V4.1 Flash, findings report
| design | runs | findings score per run | mean | net per run | confident claims false |
|---|---|---|---|---|---|
| board swarm | 6 | 57, 42, 52, 48, 45, 39 | 47.3 | +0.57, +0.42, +0.52, +0.48, +0.45, +0.39 | 1/69 |
| skeptic-gated ledger | 6 | 76, 73, 0, 42, 66, 0 | 42.7 | +0.76, +0.73, -0.27, +0.42, +0.66, -0.22 | 4/71 |
| single agent | 6 | 0, 56, 0, 0, 0, 78 | 22.3 | -0.85, +0.56, -0.03, -0.88, -0.26, +0.78 | 8/63 |
| restarts x4 | 4 | 0, 15, 0, 48 | 15.7 | -3.39, +0.15, -0.53, +0.48 | 15/78 |
| plain ledger | 6 | 0, 0, 0, 23, 0, 43 | 11.0 | -0.79, -0.28, -1.39, +0.23, -0.82, +0.43 | 12/68 |

Addendum 16 verdicts at full n (scripts/replication_status.py, 5 claims, Holm):
- C2 board > plain ledger (findings score): +36.4 [+17.3, +55.4], Holm p = 0.008 -> SUPPORTED.
- C3 skeptic gate > plain ledger (precision): +0.16 [-0.02, +0.35], Holm p = 0.16 -> UNRESOLVED (was "supported" at n=3;
  two weaker skeptic runs pulled it down).
The board swarm is the only design whose findings report is good in every run (39-57); the skeptic gate peaks higher
(66-76) but misses in some runs; single agents succeed in 2 of 6; the plain ledger stays near zero (mean 11).

## Do swarms pay off with a strong model? Claude Sonnet 5.5 on the subscription route (2026-12-10, addenda 20-20e)

Method: `sub/claude-sonnet-5-5` through the Claude Agent SDK (harness tools only, executed in the jail). Swarms without
a final pick (board, notalk) submit the agent whose last checkpoint has the best public score (scripts/swarm_repick.py).
Comparison: swarm vs best-of-k single runs picked by final public score, k matched on weighted tokens
(scripts/addendum20_status.py). Preregistered "no difference" margins: +-3 on artifact scores, +-0.3 on findings net.

| task | method (n) | tokens vs single | swarm | best-of-k singles | difference | verdict |
|---|---|---|---|---|---|---|
| calib_shift (artifact) | board (3) | 3.7x | 97.9 | 98.6 (k=4) | -0.7 | tie |
| calib_shift (findings net) | board (3) | 3.7x | +0.36 | +0.23 | +0.14 | tie |
| calib_shift (artifact / net) | ledger (2) | 3.4x | 98.4 / +0.27 | 98.6 / +0.23 | -0.1 / +0.04 | tie |
| reverse_engineer_v3 | board (2) | 2.4x | 100.0 | 98.8 (k=2) | +1.2 | tie (ceiling) |
| reverse_engineer_v3 | subagents (2) | 1.1x | 100.0 | 96.4 (k=1) | +3.6 | small edge (ceiling) |
| **superopt_v3** | **board (3)** | 2.8x | **179.6** (180.8, 180.0, 178.2) | 173.5 (k=3) | **+6.1** | **swarm wins** |
| **superopt_v3** | **subagents (2)** | 3.9x | **182.1** (184.1, 180.1) | 173.6 (k=4) | **+8.5** | **swarm wins** |

Sonnet single runs on superopt_v3: 172.1, 173.6, 173.4, 172.2, 173.3. A single agent plateaus near 173 with almost no
spread, so best-of-k cannot exceed it; every multi-agent run (178.2-184.1) beats every single run.

Shared-budget test (E20d), catalyst_lab, four agents sharing ONE lab budget, both swarms submit by a free harness pick:

| arm | recipe (hidden) | findings net |
|---|---|---|
| one agent, whole budget (3) | 72.8, 98.1, 62.3 (mean 77.7) | +0.34, +0.62, +0.07 (mean +0.34) |
| 4 isolated agents (notalk, 2) | 74.4, 81.9 (mean 78.2) | -0.17, +0.12 (mean -0.03) |
| 4 agents + verified ledger (ledger_fp, 2) | 75.0, 76.8 (mean 75.9) | +0.22, +0.52 (mean +0.37) |

Primary (ledger vs isolated, recipe): -2.3, inside the +-5 prediction. All three arms are level on the recipe
(75.9-78.2). Exploratory: on findings the ledger (+0.37) matches one agent with the whole budget (+0.34) and beats the
isolated swarm (-0.03): with a quarter of the experiments each, isolated agents understand less, and sharing verified
results recovers it. Splitting the budget costs nothing on the recipe here.

**Preregistered verdict (addendum 20: "no claim is made unless the sign agrees on both tasks"): no general claim.**
calib_shift is a tie and superopt_v3 is a clear multi-agent win, so the signs disagree. superopt_v3 also replaced the
saturated reverse_engineer_v3 after data were seen (addendum 20b). The superopt_v3 result stands as a strong
task-specific, descriptive finding:
- Every multi-agent run (178.2-184.1) beats every single run (172.1-173.6); the worst multi-agent run is ~6 single-run
  standard deviations above the best single. Even a harness-side union of all 5 single runs (best program per kernel,
  more tokens than any swarm) reaches only 175.3 (independent audit, 2026-12-10).
- The gain is concrete: all 5 multi-agent runs found a 6-instruction udiv3 (and 4-instruction umod3) via a
  modular-inverse range trick; none of the 5 single runs did (udiv3 checked exhaustively on all 2^32 inputs).
- Audit checks passed: no hidden information reaches agents, identical starter tree and limits across arms, per-agent
  token totals match the SDK's own totals, no context compaction; public == hidden at every superopt checkpoint, which
  makes selection trivial for both arms (favours best-of-k, not swarms).

**Reading for "swarms are overhyped":** on interpreting fixed data (calib_shift) swarms add nothing over independent
runs at equal compute, for DeepSeek and Sonnet; when experiments are the scarce resource (catalyst_lab), four agents sharing one
budget match one agent on the recipe, and only the communicating swarm matches it on understanding. On one decomposable engineering task (superopt_v3) multi-agent
methods clearly win for Sonnet, and decomposition (subagents) beats a shared board, matching DeepSeek's ordering there.
Hypothesis (not tested here): what decides it is whether the work splits into many parts that one agent cannot cover
in one session, rather than the model's strength.

Not preregistered and disclosed: `swarm_repick.py` breaks ties between equal public scores by the earliest checkpoint;
on calib_shift board r1 this moves that run's findings net between +0.10 and +0.33 (arm mean +0.06 vs +0.14), no
conclusion changes. Missing baseline: one single agent given k x the tokens (singles stop on their own at ~430k).

Caveats: one model per route, n = 2-5 per arm, one engineering task with headroom; reverse_engineer_v3 is at ceiling
for Sonnet. The swarm submission rule was fixed in addendum 20 before any Sonnet swarm finished.

### Addendum 21 result: DeepSeek on superopt_v3 at token-matched best-of-k (2026-12-10 night)
DeepSeek single runs (n = 8): 126.4, 142.9, 132.4, 146.2, 127.7, 142.3, 150.2, 149.3 (spread 24, vs Sonnet's 1.5).

| method (n) | tokens vs single | method score | best-of-k singles (k) | gain |
|---|---|---|---|---|
| swarm_notalk_4 (2), isolated agents | 5.7x | 150.4 | 149.8 (6) | +0.6 |
| swarm_rogue_board_4 (2) | 5.2x | 154.1 | 149.4 (5) | +4.6 (was +11.2 vs a capped k=3) |
| restarts_4 (3), one agent continuing in fresh sessions | 4.8x | 168.3 | 149.4 (5) | +18.8 |
| subagents_4 (3) | 12.6x | 170.1 | 150.2 (8, capped from 13) | +20.0 |

Reading: an isolated swarm is equivalent to best-of-k (sanity check passes); a shared board adds a little; the large gain
comes from carrying work forward (restarts, a single agent, +18.8) and from decomposition (subagents). For Sonnet the
same order holds where measured (subagents +8.5 > board +6.1); Sonnet restarts/notalk were not run, so its
communication share is unmeasured. Descriptive (n = 2-3 per method).
