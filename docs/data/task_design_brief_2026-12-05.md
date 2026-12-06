# Commission: design benchmark tasks that separate test-time-compute techniques (and survive a for-loop control)

You are an independent research designer. Think hard, use the web freely (papers, repos, benchmarks, real
engineering/research workflows), and write a concrete, buildable answer to `answer.md` in the current directory.

## The project
An empirical benchmark of test-time-compute (TTC) techniques for LLM agents, all on ONE fixed model
(DeepSeek V4.1 Flash via an API; cheap, decent coder, ~300k-token natural session length):
- single agent at reasoning effort low / high / max
- `continue:N` (nudge "Continue." when it stops), `restarts:N` (N sequential fresh sessions on the same git repo)
- `subagents:N` (an orchestrator model spawns scoped subagents and adopts their files)
- swarms of 4 (isolated, or with a shared board with CLAIM/RELEASE signals), merged by picking the best agent
- NEW control `itemloop:all`: a dumb script runs one fresh session per KNOWN work item, sequentially, no orchestrator.
Outputs per run: (score, tokens, wall time) trajectory -> deltas vs single-high, Ord's lambda vs a serial curve.

Harness: each agent works in an offline bubblewrap jail with git, Python 3.12 stdlib + numpy, gcc/as/ld. No network.
Grading runs on the host: hidden expected outputs never enter the jail (jail gets inputs, prints outputs; host
compares). Each task ships `eval_public.py` printing a public_score the agents can use; the hidden grader is
separate. Scores 0-100 (or uncapped where natural). A single agent run is ~40-110 minutes.

## What we learned today (the reason for this commission)
1. Anything with an internal way to know you're right saturates in 10-60 min: spec+tests ports (CommonMark, SQL,
   Scheme, a brand-new 20-page config-language spec), RISC-V emulator (98), data analysis (99), format reverse
   engineering with checksums (100), storage/RAID recovery (98-100), vuln PoCs (~90). Prompt wording and removing
   hints moved scores <=10 points. Removing verification was the only big lever (RISC-V 98 -> 61-88, jq 95 -> 77) but
   blind tasks are then dominated by run-to-run luck about which hidden bugs slip through (riscv blind: 61 vs 88).
2. Reasoning effort does NOT separate: low >= high >= max on causal-inference forensics (91/87/90), an invented-ISA
   assembly-optimisation task (81/75/79), jq blind (~77 all).
3. Separation found only on COVERAGE tasks: 24 independent reverse-engineering functions -> single 53, restarts:4 89,
   subagents:4 100. Every session stops voluntarily at ~200-400k context tokens having done ~12 items.
   An invented-accelerator kernel task (10 kernels) shows subagents:4 ~97 vs single ~75 (in progress).
4. BUT the dumb `itemloop:all` for-loop also scores 100 on the 24-function task at HALF the subagents' tokens.
   So the "multi-agent advantage" there is just fresh scoped context per item. Nothing about orchestration,
   planning, or coordination is being measured.
5. Swarms lose (60-67) because all 4 agents solve the same easy items and stall on the same hard ones (merging
   their best per-item work adds only 0-11 points); they logged zero CLAIMs. Correlated blind spots.
6. Flat tasks (every method within noise): causal forensics (all 85-93), jq_port (all 90-94).

## The owner's bar (quote these constraints seriously)
- Tasks must be realistic work people would actually hand to a swarm ("claude do this, make no mistakes"), e.g.
  building an evaluation harness like this one, overnight research, porting/infra/optimisation work.
- NOT "unrealistically verifiable": no tasks that are secretly a test suite you can run to 100.
- The owner ran a real overnight swarm (12x concurrency) on open-ended calibration research (Bayesian false-positive
  calibration of a detector); it did about as much as an hour of a stronger model, chose poor directions, got stuck
  on slip-ups. The owner's caution: judgment/taste failures may be per-model limits that no technique fixes; what we
  want is whatever gives TECHNIQUE separation (or at least effort separation) on a fixed model.
- Going out of distribution is fine and encouraged (inventing machines/formats/worlds), as long as it's realistic.

## What we need from you
Design 4-6 candidate tasks where a scripted per-known-item for-loop CANNOT be written or would be clearly worse,
i.e. where planning, decomposition-discovery, integration, or coordination is genuinely required, AND where a single
agent plausibly does not saturate in ~2 hours, AND which are realistic. Examples of properties to consider (don't
limit yourself): items only discoverable by investigation; items that interact (fixing one breaks another, shared
global design decisions); a large system that must be integrated end to end; budgets/search where exploration
diversity matters; long-horizon optimisation with no done signal. Also consider whether any task could make
REASONING EFFORT matter, given it didn't anywhere so far.

For each task give:
1. One-paragraph realistic framing (who would hand this to a swarm, why).
2. Exact build spec: starter workspace contents, how to generate data/worlds deterministically from a seed, the
   hidden grader (continuous score, robust to gaming, hidden truth stays on the host), the public signal the agent
   gets (must be informative but NOT a full oracle), and how to validate the task (reference/oracle solution scores
   ~100, stub ~0, hostile solutions contained). Must be buildable offline in Python by an agent in a few hours.
3. Why a single agent won't saturate in 2h AND why the itemloop control cannot match a good multi-agent method.
4. Predicted score for: single low/high/max, restarts:4, subagents:4, swarm_board:4, itemloop (or why N/A).
5. The main failure risk (saturates anyway / capability floor where everything is flat / grader gameable / noise).
Then rank them and say which 2 you would build first. Be concrete and skeptical; we've already burned many designs
that saturated. Write everything to answer.md.
