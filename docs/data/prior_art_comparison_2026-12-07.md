# Prior art vs our results (2026-12-07)

Compiled by a reader agent from the sources linked below; verify quotes against the originals.

I read all five sources. Two corrections first: the Paradigm URL you gave returns 404, and the post actually lives at https://www.paradigm.xyz/writing/swarms, which I found through the site's llms.txt. For Paradigm 3 I also read the code in https://github.com/paradigm-3-institute/raising-the-roof, mainly `analysis/lam.py`, `analysis/restart.py` and `docs/setups.md`.

The most useful finding: Ord measures λ against a single agent given a longer chain of thought, and our effort sweep shows that axis is flat on our tasks. So his λ cannot be computed for us, and the serial baseline has to be restarts, as Paradigm 3 uses.

## (a) Per-source summary

| | Paradigm 3, Zanichelli & Leech, 24 Nov 2026 ([link](https://paradigm3.org/research/swarms)) | Ord, 21 Sep 2026 ([link](https://tobyord.com/writing/swarm-scaling)) | Paradigm, Konstantopoulos, 20 Nov 2026 ([link](https://www.paradigm.xyz/writing/swarms)) | Anthropic ([link](https://www.anthropic.com/engineering/built-multi-agent-research-system)) | Kim et al. v3 ([link](https://arxiv.org/html/2512.08296v3)) |
|---|---|---|---|---|---|
| **Tasks** | git-to-zig (743 git tests), ALE-Bench AHC014 and AHC038 (2,000 hidden cases), Anthropic perf take-home; a BrowseComp check on 253 questions | OpenAI's GPT-5.6 Sol charts: BrowseComp, SEC-Bench Pro, Terminal-Bench | Anecdotes only (Bun in Rust, Tempo ports) | Internal research eval, BrowseComp, about 20 dev queries | BrowseComp-Plus, Finance-Agent, PlanCraft, WorkBench, SWE-bench Verified (20-task subset), Terminal-Bench (20-task subset) |
| **Models** | Opus 5.5, Sonnet 5.5, GPT-6.1 Sol and Terra, GPT-6.2 Sol, all at "high" | GPT-5.6 Sol | "Opus 5.5" | Opus 4 lead, Sonnet 4 subagents | 9 models from the GPT-5, Gemini 2.x and Claude 3.7/4/4.5 families |
| **Topologies** | Single agent; protocol teams; self-organized (message board); orchestrated (Codex Ultra); no-talk best@k; restarted single agent (git-to-zig only); teams of 2 to 32 | 1, 4 and 16 agents, each across chain-of-thought lengths | Recommends against "plans, orchestration, memory" | Single agent vs orchestrator-worker | Single agent, Independent (3 agents), Centralized (3 workers + orchestrator, ≤5 rounds), Decentralized (3 agents, 3 debate rounds), Hybrid; sweep n∈{1,3,5,7,9} |
| **Compute matching** | Weighted tokens: output 100%, unique input 23%, total input 2% (so uncached input costs 25%, cached 2%); 8M per team in most runs, some at 32M | Total tokens read off the curves | None | **Not matched.** "token usage by itself explains 80% of the variance" | "total reasoning-token budget (mean 4,800 tokens per trial)"; the single agent got "proportionally more reasoning rounds" (from §4.1, via a summary, not checked word for word) |
| **Metric** | Team score is "the best submission made by any of its agents"; λ = ln(X/b)/ln N, where X comes from log-linear interpolation of single-agent means at 2M/8M/32M | "N people working together get as much done as one person working for N^λ times as long". The serial curve is the single agent at lengthening CoT ("duration scaling"); λ is the slope of the swarm line divided by the slope of the single-agent line | None | Gain relative to the single agent; LLM judge | Relative gain (MAS−SAS)/SAS; overhead; efficiency; error amplification |
| **Headline** | "~7% worse than a single agent in 54 of our 70 comparisons"; at 32M on git-to-zig, Sol single 83.7%, team of 8 93.2%, restarted 97.0% (Terra 26.6 / 32.0 / 41.9); λ vs restarted 0.94 and 0.75 at 32M, 0.89 and 0.60 at 8M; over all four tasks λ is 0.235 [−0.39, 0.86]; teams finish about 6x sooner | λ: BrowseComp 0.68 [0.63, 0.76], SEC-Bench 0.57 [0.52, 0.61], Terminal-Bench 0.48 [0.40, 0.57]; each step from 1→4→16 agents needs about 2x the tokens | None | +90.2% over a single Opus 4; multi-agent uses "about 15× more tokens than chats" | Finance +80.8% (Centralized); PlanCraft −70.0% (Independent); SWE-bench negative for every multi-agent setup; mean −0.3%; error amplification Independent 17.2x, Centralized 4.4x |
| **Mechanism** | "a single agent going stale"; compaction "has to guess what will matter later" | Teams step on each other's toes; the gain is speed | Persistence, simple setup | Separate context windows add capacity; breadth-first queries | Capability saturation (β=−0.236 at a single-agent baseline of about 45%); tool-coordination overhead |
| **Admitted limits** | "fairly budget-constrained"; restart run only on git-to-zig; Claude single agents stopped early (Sonnet spent 30–43% of budget) | Swarm-size scaling simulated by interpolation; λ may vary with scale | "I don't know what the right thing is yet" | "most coding tasks involve fewer truly parallelizable tasks"; runs are synchronous | Only up to 9 agents; benchmarks lack long horizons; 20-instance subsets have CIs of about ±20 points |

## (b) Our findings against the sources

1. **Reasoning effort is within noise.** This contradicts Ord's premise. His serial curve is "duration scaling", the single agent at longer CoT with log-linear returns ("roughly 100x" tokens for 20%→80%). On our agentic tasks that slope is about zero, so his slope-ratio λ has no denominator. It is also in tension with Anthropic's "token usage by itself explains 80% of the variance": thinking tokens did not buy score for us, though tokens spent on structure did. Paradigm 3 ran everything at "high", so they did not test effort.

2. **Restarts x4 beat one long session (51.7→82.3 and 75.2→93.6).** This replicates Paradigm 3's restarted single agent (83.7→97.0 for Sol, 26.6→41.9 for Terra).
   - It extends their mechanism. Our single session stops voluntarily at about 200–400k tokens with roughly half the items done. That is closer to their "Claude's single agents often stopped early" (Sonnet "spent 30–43% of their budget") than to staleness under compaction.
   - It also echoes Anthropic's lead agent, which saves its plan because context over 200,000 tokens "will be truncated".

3. **The for-loop gets 97.0/98.1 against orchestrator+subagents at 100/98.8, for about half the tokens (2.6x vs 5.0x, 4.7x vs 8.2x).**
   - This agrees with Anthropic (+90.2% on "breadth-first" work) and with Kim (Centralized +80.8% on decomposable Finance).
   - It extends both: once the item list is known, about 95% of the gain comes from a fresh scoped context per item, not from orchestration. That fits Paradigm's "avoid… orchestration".
   - It contradicts Kim's ~45% threshold ("diminishing returns beyond ∼45% single-agent baselines"). Our baselines are 51.7 and 75.2 and still gained 25–48 points. Caveat: Kim matched compute and we did not.

4. **Swarms of 4 identical agents score 60/67; merging their best per-item work adds 0–11; the claim tool was never used.**
   - This agrees with Paradigm 3 (teams below single in 54/70), Ord (λ<1) and Kim (Independent is the worst setup, 0.370 success and 17.2x error amplification).
   - The correlated failures extend Paradigm 3's diversity result: mixed teams "usually scored between the two single-model teams".
   - It contrasts with Paradigm 3's git-to-zig. There, agents "claimed parts of git's functionality in the first minute and stuck to it", and talking gained 16–53 points. Our board gain is at most +7 (if 60/67 means isolated/board) and agents made no claims. Anthropic also says agents are "not yet great at coordinating… in real time".

5. **On the compiler task with no item list: restarts +7.5, subagents +4.8, island swarm −2.4 at 2.2x; none significant.**
   - This agrees with Paradigm 3 (on the AHC optimisation tasks teams were worse, with improvements "mostly alternatives to one another"; this is their speculation, not tested).
   - It agrees with Anthropic ("most coding tasks involve fewer truly parallelizable tasks") and with Kim (every multi-agent setup was negative on SWE-bench; PlanCraft was −39 to −70%).

6. **Measurement pitfalls.** Our max-over-agents/checkpoints inflation (up to 25 points) applies to Paradigm 3's own method.
   - They score teams on the best agent's submission, which they partly control with no-talk best@k.
   - `lam.py` builds the restarted reference from the "best graded snapshot so far". That max favours the restarted arm and would push λ down. This comes from the code; the post does not discuss it.
   - Their spend handling matches ours: "waiting for usage limits is excluded from reported times", and mixed teams pause at 250k tokens ahead.
   - Our whole-file overwrite problem is the failure Anthropic tries to avoid with "subagent output to a filesystem".

## (c) New vs replication

**Replication:**
- Restarts beat one long session (Paradigm 3).
- Swarms fall short of a matched single agent (Paradigm 3, Ord, Kim).
- Orchestration wins on breadth tasks (Anthropic, Kim).
- Single sessions stop early (Paradigm 3).

**New:**
- The for-loop control with no orchestrator, which separates decomposition from coordination. No source runs it.
- Effort is flat on agentic tasks, so Ord's duration axis does not apply here.
- A union-oracle measure of correlated swarm failure.
- A measured size for max-over-agents/checkpoints inflation.
- An inexpensive open-weight model (DeepSeek V4.1 Flash); every source used closed frontier models.
- A result against Kim's threshold, though at unmatched compute.

## (d) Experiments

1. **Ord's λ exactly as he defines it.**
   - Run swarms of 1, 4 and 16 at a fixed per-agent budget, crossed with low/high/max effort.
   - Fit score against log total tokens for each size, then λ = slope of the swarm-scaling line / slope of the single-agent line.
   - Prediction: the single-agent slope is near 0, so λ is undefined. That would confirm duration scaling is the wrong serial reference for agentic tasks.
   - Then compute Paradigm 3's version, λ = ln(X/b)/ln N, with a single agent capped at 0.5x/1x/2x/4x. λ≈0.5–0.7 confirms Ord. λ≥1 on the 24-function task refutes it for coverage tasks, and the for-loop suggests it will.

2. **Paradigm 3's restart protocol.**
   - 8 legs, an even split of weighted tokens (out 1.0, unique-in 0.23, total-in 0.02), and their exact leg prompt: "You are building on top of a previous agent's work… Continue the task."
   - Score finals only. Find X as the first point where the restarted mean curve reaches the team mean.
   - Add a single-session arm forced to continue, and log calls per run.
   - If restarts still win at equal calls, staleness is confirmed; if forced continuation closes the gap, our early-stop explanation wins.

3. **Kim's threshold.**
   - Copy Kim's configs: Independent with 3 agents; Centralized with 3 workers and ≤5 rounds.
   - Match total tokens to the single agent.
   - Vary the single-agent baseline from about 20% to 90% by changing the item subsets or difficulty.
   - A sign flip near 45% confirms the threshold. Centralized staying above 0 at a 75% baseline refutes it.

4. **The no-talk control for Paradigm 3's talk gain.**
   - Build no-talk teams the way their footnote 13 does: average the best-of-k over all k-subsets of independent solo runs.
   - Compare against board swarms, and add a variant that forces claims.
   - A talk gain near 0 refutes generalising their 16–53 points; a positive gain with forced claims would point to claiming as the mechanism.

5. **Anthropic's 80% variance claim.**
   - Regress score on log tokens, tool calls and method across all runs.
   - If tokens alone reach R²≥0.8, that confirms it. A large method term at equal tokens (for-loop vs restarts) refutes it for our setting.

## Could not verify
- The Paradigm 3 per-cell data page (https://paradigm3.org/research/swarms/data) is JS-rendered, so I could not read it.
- How Paradigm 3 derived the four-task λ of 0.235.
- The verbatim Kim abstract (the fetch tool would not quote it at length); its numbers are confirmed.
- Kim's limitations section and the §4.1 extra-rounds detail came through a summarised fetch.
- How Ord's regressions were done ("I asked Claude Opus 5"); no data is released.
- How large Anthropic's eval was, and whether its compute was matched.
- The Paradigm post has no data at all.
---
## Free checks on our existing runs (scripts/prior_art_checks.py, 2026-12-07)
1. **Paradigm 3's no-talk best@k** (best of k independent single-high runs, hidden-oracle selection, averaged over
   k-subsets): reverse_engineer_v3 solo 51.7 -> best@4 56.7 (measured isolated swarm 60.2; for-loop 97.0);
   accel_kernels 75.2 -> 78.0 (for-loop 98.1). Independent agents fail on the same items, so parallel sampling buys
   little; the oracle estimate and the measured swarm agree. Exception: riscv_emu_blind 84.1 -> 96.3, the same as
   restarts (97.8): there, redundancy insures against occasional collapses.
2. **Anthropic's "tokens explain 80% of variance"**: here log weighted tokens explain 35% of within-task score
   variance (93 runs, 6 tasks); adding the method dummies raises it to 50%. At equal tokens, how compute is
   structured matters (for-loop vs restarts vs swarms).
