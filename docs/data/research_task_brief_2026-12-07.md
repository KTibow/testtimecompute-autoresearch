# Commission: open-ended RESEARCH tasks where you don't know what you don't know (for testing agent swarms)

Think hard and use the web freely. Write a concrete, buildable answer to `answer.md` in the current directory.

## Why
We benchmark ways to spend test-time compute with one fixed, cheap model (DeepSeek V4.1 Flash) in an offline sandbox
(git, Python 3.12 + numpy, gcc) graded by a hidden host-side grader. Findings so far:
- On tasks made of known independent items, the multi-agent gain is just fresh scoped context: a scripted per-item
  loop matches an LLM orchestrator at half the tokens; swarms of identical agents duplicate each other.
- On a single coupled artifact (a compiler), nothing beats plain restarts by much.
- Tasks with any self-check saturate in under an hour; bug hunts in readable code fall to code reading.
- The owner's real use case is OPEN-ENDED RESEARCH: e.g. an overnight 12-agent swarm doing Bayesian false-positive
  calibration research for a detector ("play around with priors and false positives, push learnings, hill-climb,
  explore rather than exploit, are you calibrated yet in bits?"). It achieved about an hour of a stronger model's
  work: poor direction choices, stuck on slip-ups. The owner thinks the place swarms should apply is research where
  "you don't know what you don't know" and unlikely leads may turn out useful.
- Two of our tasks look like this and are bimodal: an undocumented chip whose hidden vector instructions a run either
  discovers (~97) or not (~53); an undocumented instrument with hidden modes/hysteresis/wiring faults (27-71).

## What we need
Design 3-5 OPEN-ENDED RESEARCH tasks (benign; offline; buildable in Python by an agent in a few hours) where:
1. The deliverable is a research outcome judged by a HIDDEN QUANTITATIVE grader on the host (e.g. predictive accuracy
   on held-out data, calibration in log-loss/bits on unseen cases, recovered parameters, a policy evaluated on
   unseen conditions), not a checklist.
2. There are many possible leads, most of which are dead ends, and a few non-obvious ones (planted in the simulated
   world, discoverable only by experiment/analysis, not by reading code) that pay off a lot. Breadth of exploration
   and sharing verified findings should matter; a single agent should usually converge on the obvious lead.
3. Realistic: something a team would hand to a research swarm (calibration of a detector/classifier under shift,
   root-causing a metric regression in logged data, finding the mechanism behind an anomaly in a simulated system,
   discovering features/laws that predict an outcome, etc.).
4. The public signal is honest but partial (e.g. a validation set from the same distribution as part of the hidden
   one, or the ability to run experiments with a budget), so agents can verify discoveries without a full oracle,
   and so it doesn't saturate in an hour.
5. Run-to-run bimodality from discovering vs missing a lead is FINE (that is the phenomenon), but there must be a
   smooth ladder of partial credit too.

For each task: framing; world/data generation from a seed (what is planted, how many leads, how rare); the agent's
interface (files, budgeted experiment API if any); hidden grader and score formula; why a single agent misses the
non-obvious leads; which swarm design should win (diverse priors, shared verified-findings ledger, partitioned
exploration, island evolution) and why; predicted scores for single / restarts x4 / scripted loop (if applicable) /
orchestrator+subagents x4 / isolated swarm x4 / board swarm x4; main risks (saturation, capability floor, noise,
gameability). Rank them and name the 2 to build first. Write everything to answer.md.
