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
