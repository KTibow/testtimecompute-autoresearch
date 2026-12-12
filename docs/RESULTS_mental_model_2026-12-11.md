# Where agent compute pays: a mental model, with negative results (2026-12-11)

## Read this first: status and provenance

- **This is a post-hoc, exploratory analysis. It is not preregistered.** It was written on 2026-12-11, in one Claude
  Code session (Claude Opus 5.5), in answer to a run of skeptical questions from the project owner. All of it re-reads
  runs already in `results/runs`. **No new runs were made for it and nothing was spent.**
- Which analyses to run, the cut-offs (for example "ρ ≥ 0.95 counts as a faithful score") and the verdict labels
  ("dominated", "tie", "ahead") were all chosen **after seeing the data**, by the analyst, with no rule written down
  beforehand. Treat every number here as descriptive, not as a test.
- **The owner's framing.** The owner asked whether two claims can actually be proved:
  1. "Evaluation is hard even if you don't make fake rules, even if there is only one thing you are optimizing for and
     train and test are the same."
  2. "Swarms are Pareto-dominated for each task."
- **Neither claim holds as stated.** Each has a narrower version that the data supports. The owner should not read
  this document as confirming either claim.
- **Why the owner asked.** In their words, the project felt like it had been "spinning our wheels". That is a fair
  description. See the [last section](#how-this-went-down-a-frank-account) for what went wrong in how the agenda was
  driven.
- **Where the outputs are.** `results/` is gitignored, so each script's exact output is committed as text in
  [`docs/data/mental_model/`](data/mental_model).
- **The field-notes page.** A longer illustrated version of this material exists as a private claude.ai artifact page,
  "Agent Compute Field Notes". That page is not public. This document is the canonical copy.

Scripts, run from the repo root with `.venv/bin/python scripts/<name>.py`:

| script | question it answers | output |
|---|---|---|
| `analyze_mm_selection_loss.py` | Where is score lost between a run's best artifact and the one it shipped? | `selection_loss.txt` |
| `analyze_mm_pareto.py` | Is any swarm on the (score, tokens, active time) frontier, per task and model? | `pareto.txt` |
| `analyze_mm_serial_bok.py` | Serial methods (restarts, continue, item loops) vs token-matched best-of-k, DeepSeek | `serial_bok.txt` |
| `analyze_mm_sub_vs_swarm.py` | Subagents and swarms vs token-matched best-of-k, all models | `sub_vs_swarm.txt` |
| `analyze_mm_timing.py` | Score, token multiple and active-time multiple per method, for key cells | `timing.txt` |

### Definitions

- **Shipped:** the hidden score of the artifact the method actually submitted (`final_hidden_score`).
- **Token-matched best-of-k:**
  - Let k = round(method tokens ÷ mean single-run tokens), capped at the number of single runs available. A `*` in the
    outputs marks a capped k.
  - The score is the mean, over all k-subsets of single runs, of the hidden score of the subset member with the
    highest final public score.
  - Its time is the maximum over the k runs, since the k runs can go in parallel.
- **Swarm re-pick** (`scripts/swarm_repick.py`):
  - Board and isolated (`notalk`) swarms have no final-pick step, so their recorded "final" artifact is whichever
    agent stopped last.
  - The re-pick instead takes the agent whose last checkpoint has the best public score.
  - It is fair only where the agents' in-jail evaluator is free. On the rationed tasks (silicon_isa,
    detector_calibration, catalyst_lab, catalyst_lab_r5) it uses information the agents did not have, so the Pareto
    script does not re-pick there.
  - `analyze_mm_timing.py` does re-pick on every task. Its silicon_isa swarm scores (isolated 80.2, board 66.0) are
    therefore inflated. The shipped values are 22.5 and 27.1.
- **Active time:** `wall_time_s`, which excludes grading and governor waits.

## The model, in four rules

1. **Picking the output is free when checking is free, and costly when checks are rationed.**
   - When checking is free and the score is the goal, picking is solved.
   - When checks are rationed, picking is the largest single source of loss. The loss falls mainly on methods that
     produce many candidates.
2. **Per token, the best method depends on the task.**
   - Fresh sessions, or splitting the work into items, win when the task has separable items.
   - A single agent is hard to beat when evidence is scarce.
   - Parallel copies of the same agent roughly equal best-of-k.
3. **Swarms trade tokens for time, and best-of-k makes the same trade.** Swarms finish in 0.6–1.7× a single run's
   time. The only competitor as fast is best-of-k run in parallel, and swarms roughly tie it.
4. **When there is nothing to pick by, consistency matters.** For an explanation rather than a score, what counts is
   getting a good answer in every run. That is the one place where agents arguing on a shared board helped (calib_shift
   findings, preregistered, +36.4 over the verified ledger, Holm p = 0.008). It did not transfer out of sample to
   catalyst_lab.

## Check 1: is picking the output hard even with one objective and a free, honest score?

**No, not in this data.** For every DeepSeek run, `analyze_mm_selection_loss.py` splits the points lost between the
best artifact the run ever produced (the oracle) and the artifact it shipped into two parts:

- **A, proxy gap:** oracle minus the hidden score at the checkpoint with the highest public score. A is non-zero when
  the public score disagrees with the goal.
- **B, selection failure:** hidden score at the max-public checkpoint minus the shipped score. B is non-zero when the
  method did not ship its own best-scoring checkpoint.

The output also reports, per task, the share of checkpoints where public equals hidden, and the Spearman ρ between
public and hidden scores over all checkpoints.

Total loss (A + B), mean points per run:

| kind of score | tasks | single | serial | multi-agent |
|---|---|---|---|---|
| free, and ranks like the goal (ρ ≥ 0.95) | superopt_v3, reverse_engineer_v3, accel_kernels, vliw_kernel, spectral_compress, circuit_synth, kestrel_cc | 0.0–1.5 | 0.0–0.3 | 0.0–4.0 |
| free, but differs from the goal by design | calib_shift (built-in distribution shift) | 2.2 | 0.2 | 2.0 |
| rationed | silicon_isa | 0.3 | 0.0 | 34.3 |
| rationed | detector_calibration | 2.5 | 21.0 | 22.8 |
| rationed | catalyst_lab | 1.1 | 3.5 | 8.0 |

- **Free, faithful score.** Single agents and serial methods lose essentially nothing. The one exception is kestrel_cc
  singles at 1.5, n = 2.
- **Multi-agent loss on the free tasks is B, not A.**
  - For swarms (1.7–4.0), it comes from the harness having no final-pick step for board and isolated swarms. That is a
    harness defect, and adding a pick-by-public-score step fixes it.
  - Subagents on spectral_compress also lost 3.5 through B. I did not investigate why.
- **Rationed checks.** A single agent loses at most 2.5, because it ships the state it last checked. Methods that make
  many candidates lose 8–34 because they cannot afford to check them all. Restarts lost 21 on detector_calibration.
- **Verdict on claim 1.** "Picking is hard even when train = test and nothing is rationed" is **refuted here**. The
  true version: *picking is hard when checking is costly.* Real experiments are costly by nature, so the rationed case
  is the realistic one, not an artificial rule.
- **Caveats.**
  - DeepSeek only.
  - The ρ cut-off was chosen post hoc.
  - "Free" means the agents could call their in-jail evaluator without a quota.

## Check 2: are swarms Pareto-dominated on every task?

**Per token, mostly. Per hour, no. Nothing is settled at n = 2–3.**

Method:

- `analyze_mm_pareto.py` compares each swarm cell with every non-swarm method on the same task and model, plus
  synthetic best-of-k points.
- I then took the best swarm per (task, model) and compared it with the best non-swarm method that used no more
  tokens. The tie band (roughly ±1–2 points, or both at ceiling) was my judgment.

| task (model) | best swarm | best non-swarm at ≤ its tokens | verdict |
|---|---|---|---|
| superopt_v3 (DeepSeek) | board 154.1 | restarts ×4 168.3 | dominated |
| reverse_engineer_v3 (DeepSeek) | board 67.1 | per-item loop 97.0 | dominated |
| spectral_compress (DeepSeek) | isolated, max effort 99.4 (n = 1) | restarts ×4 104.3 | dominated |
| kestrel_cc (DeepSeek) | board 74.2 | restarts ×4 77.2 | dominated |
| detector_calibration (DeepSeek) | ledger 56.9 | best-of-3 72.1* | dominated* |
| circuit_synth (DeepSeek) | board ×8 80.7 (n = 1) | restarts with handoff ×4 81.0 | tie |
| jq_port (DeepSeek) | board 92.4 | best-of-2 92.8 | tie |
| calib_shift (DeepSeek) | board 97.4 | best-of-5 97.4 | tie |
| silicon_isa (DeepSeek) | skeptic ledger 95.5 (n = 2) | restarts ×4 96.3 | tie |
| catalyst_lab (DeepSeek) | ledger 56.6 | best-of-4 57.5* | tie* |
| reverse_engineer_v3 (Sonnet 5.5) | board 100 | subagents 100 | tie (ceiling) |
| vliw_kernel (DeepSeek) | isolated, max effort 100.7 (n = 2) | restarts with handoff ×2 99.5 | swarm +1.2, noise |
| calib_shift (GLM-5.4) | ledger 98.1 (n = 2) | best-of-2 79.9 | swarm ahead |
| superopt_v3 (Sonnet 5.5) | board 179.6 | best-of-2 173.4 | swarm ahead |

\* On the rationed tasks, synthetic best-of-k picks with the harness's free public score, which is generous to
best-of-k. Without any way to pick, best-of-k is just an average single run (catalyst_lab 44.4, detector_calibration
52.0). On that basis the ledger beats it on catalyst_lab and roughly ties on detector_calibration.

- **Count:** dominated in 5 of 14 cells, tied in 7, and ahead in 2.
- **The two wins have the same shape.** In both, the single runs plateau (Sonnet) or overclaim (GLM), and the task is
  one where shared work fixes that.
- **Adding active time removes clean dominance.** Swarms finish in 0.6–1.7× a single run's time. Restarts, item loops
  and subagents take 1.8–16× (`timing.txt`). The only method as fast as a swarm is parallel best-of-k, and swarms
  roughly tie it.
- **Bootstrap.** P(dominated), with 400 resamples, ranges from 0.00 to 1.00 across cells. With n = 2–3 per arm, no
  cell is settled in either direction.
- **Verdict on claim 2.** "Swarms are Pareto-dominated on each task" is **not shown and not true per hour**. The
  defensible version: *per token, a swarm is never clearly the best choice on DeepSeek, and it is dominated on 5 of 14
  cells. Its one real advantage is wall-clock time, which parallel best-of-k also has.*

## Supporting comparisons

### Serial methods vs token-matched best-of-k (DeepSeek, `serial_bok.txt`)

Overall, restarts ×4 beat token-matched best-of-k on 7 of 14 tasks, tied on 5 and lost on 2. Telling the agent
"Continue." gave about −2 to +7.

| task | method | gain over best-of-k |
|---|---|---|
| reverse_engineer_v3 | restarts ×4 | +26.2 |
| reverse_engineer_v3 | per-item loop | +40.9 |
| reverse_engineer_v3 | scout + loop | +43.3 |
| riscv_emu_blind | restarts ×4 | +22.0 |
| superopt_v3 | restarts ×4 | +18.8 |
| accel_kernels | restarts ×4 | +15.9 |
| accel_kernels | per-item loop | +20.0 |
| catalyst_lab | restarts ×4 (rationed) | −13.5 |
| detector_calibration | restarts ×4 (rationed) | −43.5 |

The two losses are both on rationed tasks, where restarts used up the evaluator.

### Subagents vs swarms (`sub_vs_swarm.txt`)

Gain over token-matched best-of-k:

| task (model) | subagents | board swarm | isolated swarm |
|---|---|---|---|
| reverse_engineer_v3 (DeepSeek) | +43.2 | +10.3 | +4.1 |
| superopt_v3 (DeepSeek) | +20.0 | +4.6 | +0.6 |
| superopt_v3 (Sonnet 5.5) | +8.5 | +6.1 | — |

- They tie on vliw_kernel and jq_port.
- **There is no task where a swarm clearly beats subagents.**
- Subagents were never run on the research tasks (calib_shift, catalyst_lab, detector_calibration, silicon_isa). The
  open question below follows from that gap.

### Time (`timing.txt`, as multiples of single-run active time)

| method | time multiple |
|---|---|
| swarms | 0.6–1.7× |
| subagents | 1.8–3.6× |
| restarts and item loops | 2.2–5.6× (kestrel_cc: 6.8× and 16×) |
| parallel best-of-k | about 1–1.5× |

## Negative results for anyone building swarms

1. **Isolated parallel copies equal best-of-k at the same tokens** (+0.6 on superopt_v3, DeepSeek).
2. **A shared board adds little over isolation.** It added +4.6 on superopt_v3. On reverse_engineer_v3 the swarms
   reached 60–67, against 97 for a scripted per-item loop.
3. **Going from 4 to 8 agents did not help** (vliw_kernel, spectral_compress). The 8-agent isolated swarm is dominated.
4. **The evolutionary swarm was dominated on kestrel_cc.**
5. **Swarms that use up a rationed evaluator ship far below their own best work.** They lost up to 34 points on
   silicon_isa.
6. **The apparent swarm advantage on discovery tasks was a scoring artifact** (addendum 17). Research-task
   swarm-scaling λ ≈ 1.1–1.2 drops to about 0.5 on the shipped metric.
7. **A ledger that re-runs evidence scripts verifies numbers, not explanations.** Its findings score was 11, against
   47 for open argument on calib_shift.
8. **Open argument's advantage on explanations did not transfer** to a task where evidence costs experiments
   (preregistered, refuted out of sample on catalyst_lab).
9. **A skeptic gate raised claim precision at n = 3, and the result fell to unresolved at n = 6.**
10. **Benchmarks of swarms that score the best checkpoint by the harness's free score measure a different method**
    from the one the agents can run. This repo made that mistake twice:
    - best-checkpoint crediting, withdrawn in addendum 17;
    - "final = last agent to stop", which led to withdrawing "the ledger beats the isolated swarm by 23–47".

## What would settle it

- **A real proof of "dominated" or "not dominated" needs more runs per arm, not new designs.**
  - Take about 4 tasks: superopt_v3, reverse_engineer_v3, calib_shift and catalyst_lab.
  - On each, run about 6 runs × 3 arms: single, board swarm, and a serial or subagent arm. Best-of-k is then built from
    the single runs.
  - The cheapest model for this is Sonnet, in a subscription window.
- **The one open question that could change the model:** do subagents, which won wherever items separate, also win on
  the research tasks where evidence is scarce? They were never run there.

## How this went down: a frank account

This section is here so that anyone reviewing the project, human or agent, does not have to reconstruct it.

### The questions, in order

On 2026-12-11 the owner asked, in this order:

1. "Show me what you learned / is anything blog-worthy" (answered as the private field-notes page).
2. "Seriously, a swarm deciding on the best solution is worse than a single agent?"
3. A summary of their own: what I actually believed came down to "be careful how you pick the final artifact" and
   "some models and routes overclaim more than others".
4. Serial vs best-of-k.
5. Subagents vs swarms.
6. Timing.
7. Whether any of it holds for real hill-climbs and research tasks.
8. The request this document answers: a complete mental model, including negative results, and proofs of the two
   claims above.

### Corrections made during this session

- **Isolated swarm on reverse_engineer_v3.** The README reported 52.3. That figure scored the last agent to stop.
  Under the re-pick it is 60.2. The conclusion does not change.
- **Re-pick on silicon_isa.** Applying the re-pick there inflates the isolated swarm to 80.2 and the board swarm to
  66.0. Those numbers must not be used; the shipped 22.5 and 27.1 are correct.
- **Route result.** The route finding (Haiku on the subscription route vs InferHub) is confounded by the agent loop:
  the Claude Agent SDK's loop on one side, ours on the other. Benchmark v2 finding 3 should be read as "route plus
  loop".
- **Restarts sentence.** One sentence on the page about restarts was wrong and was rephrased.

### What went wrong in how the agenda was driven

The agenda was mine; I was the driver.

- **Too many variants, too few runs.** The run history is dominated by new task variants and new swarm designs (_v2,
  _v3, _blind, ledger, adv, svc, evo, elo, race, …), mostly at n = 1–3 each. Replicating a few cells would have done
  more.
- **The best-looking results were the artifacts.** Most headline swarm wins were later shrunk or withdrawn, each time
  because of how the swarm's output was scored rather than what it did: addendum 17, the board re-pick and the λ
  re-estimate. The one that survived an audit (Sonnet on superopt_v3) is a single task.
- **The lasting results are simple, and partly known already.**
  - Fresh sessions beat one long session.
  - Splitting the work beats duplicating the agent.
  - Parallel copies equal best-of-k.
  - Selecting the output is where multi-agent methods lose when checks cost something.
  - Model and route matter for overclaiming.

  Much of this is consistent with prior work, for example Paradigm 3's "swarms do not yet raise the roof". The new
  contributions are narrower: the token-matched best-of-k baseline applied across about 14 cells, the rationed-check
  selection-loss result, and the overclaiming benchmark.
- **The process checks earned their cost.** Preregistration plus independent audits and rechecks caught
  each of the withdrawn claims. Without them, the swarm-discovery result would have been published.
