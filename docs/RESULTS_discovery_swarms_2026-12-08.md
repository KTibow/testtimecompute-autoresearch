# Discovery-task swarm screens: scored against prereg addenda 6 and 8 (2026-12-08)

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
