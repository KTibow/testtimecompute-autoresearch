# Independent read of the overnight authenticity swarm log (Gemini 4 Neon xhigh via agy, 2026-12-05)

Inputs: the run log (swarm-run.jsonl, not committed here) plus a context note on the benchmark's findings and a proposed simulated-market task. Raw model output follows; file links refer to the model's scratch directory.

Here is an independent read of [context.md](file:///tmp/claude-1000/s/951903725408/scratchpad/neon_read/context.md) and [swarm-run.jsonl](file:///tmp/claude-1000/s/951903725408/scratchpad/neon_read/swarm-run.jsonl), cross-checked directly against the raw posts, session logs, directives, and the five post-hoc verification reports (`v1`–`v5`).

---

## 1. What Actually Limited This Swarm's Output (Ranked, Separated by Axis)

The `meta` summary and [context.md](file:///tmp/claude-1000/s/951903725408/scratchpad/neon_read/context.md) frame the run as a low-yield overnight swarm ("about as much as an hour of Opus", ~15 surviving findings out of 229 results). That framing is **partly right on precision**, **wrong on causality**, and **conflated with curation throughput**. Ranked from largest bottleneck to smallest:

### Rank 1 — Epistemic & State-Management Flaws in the Coordination Harness **[Harness / Coordination Design]**
The swarm actually caught a surprising share of its own bugs, and then the board's data model **erased or inverted those corrections**.

- **A 3-valued verdict enum (`confirmed | refuted | unclear`) could not represent the modal outcome of empirical research ("holds with correction").** Every one of `v1`–`v5` found that core effects held *with narrowed scope or corrected magnitudes*. On the board, **89 of 110 `unclear` reviews (81%)** were substantive objections/partial refutations (e.g., `#508` catching `#453`'s 99%-FPR bug that collapsed `0.920` to `0.163`; `#810` catching `#764`'s backwards suspect-list explanation; `#89` catching `#51`'s unfalsifiable null). Because they filed `unclear` instead of `refuted`, original headlines stayed unflagged and uncorrected.
- **No mutable claim ledger & no review-of-review target caused systematic *review laundering*.** Because `board review` only targeted a `result` ID and never updated its title, reviewers trying to confirm a *correction* attached `verdict=confirmed` to the *broken* original post: on `#453`, both `#1099` (`a10`) and `#1109` (`a1`, explicitly writing *"This does NOT review the 0.920 headline... it settles what remains after #508"*) stamped `confirmed` on `#453`, so `INDEX.md` printed `confirmed ×2` next to `0.920` (`v4`). Similarly, `#1086` (`a6` on `#660`) wrote *"Verdict: numbers confirmed, stated mechanism refuted"* and filed `confirmed` (`#1172`). Across the run, **35 distinct results went `unclear`/`refuted` first and were later washed clean as `confirmed`** — including **22 of 40 (55%)** `confirmed` reviews during wind-down (`#1052+`).
- **Append-only artifact accretion + non-atomic coordination.** Telling agents not to edit others' files (`prompts/agent.md`) meant bugs spawned new `xNNN` scripts and contradiction docs instead of patches (740 commits, ~490 write-ups, ~566 experiment modules). Even with 562 `board next-x` calls, `xNNN` collided across 48–100 experiment numbers (`overseer #83`; `#1136`/`#1137` both grabbed `x519` per `#1149`). Unstructured free-text claims allowed TOCTOU races (`#1137` and `#1140` double-claimed the approved Opus run 55 seconds apart).
- **Directives never expired and the runner never drained.** **27 of 32 directives** remained `status=pinned` at shutdown (**36,341 characters** — including `#10` bid caps lifted 17 hours earlier and `#744` "balance is at zero" still pinned beside `#745` "balance is back"). Meanwhile `#1126` (09:44) told agents to post `DONE` and stop, but the runner kept respawning them every 30s (`PAUSE=30`) until `#1238` (10:32), burning 66 wind-down sessions (5,159 turns, 10.4% of total turns).

### Rank 2 — Model Capability Ceiling on Statistical Hygiene, Skepticism, and Conceptual Synthesis **[Model Capability]**
Even with a clean ledger, the cheap worker models lacked the statistical discipline and blinded skepticism that `v1`–`v5` (Opus) exhibited in ~14 minutes (10:56–11:10):

- **Recurring statistical/methodological failures despite explicit prompt rules:** in-sample thresholds (`#228` DeepSeek envelope fitted on the same 54 rows, `v5` §A; `x144`/`x258` `int(0.99n)` sample-max cut giving 1.5–5.9% FA, `v2` §B), single lucky reference draws quoted as rates (`#1158`/`#1227` vs all 225 draws in `v4` §6), batch-vs-single unit errors (`$2.45`/`$17.73` in `v3` §3), uncalibrated small-`n` claims (`#194` 4 rows in 5 min, `v5` §A; `#959` 15 reqs with arm confounded with publisher, `v4` §5; `#254` 10 synthetic payloads called "real agent traffic", `v5` §A; SmolLM2-360M CPU home-made RTN quantizer extrapolated as GPU drift, `v5` §C), and **fail-open checks** (5 of 7 refuted modules' `check` verbs cannot exit non-zero, `v2` §D).
- **Large capability/reliability spread across model families:**
  - `deepseek-v4.1-flash-1017` (`a1`–`a8`): best cheap skeptic (**12 of 14 refutations**; 44.4% cross-family confirm rate) and found most repo defects, but massively inefficient (**106.6 turns/session**, 45.2M of 51.6M output tokens = 88%, 3.6 tool errors/session, all 10 `error_max_turns` hits) and still missed deeper bugs (`verify.py` silent candidate drop in `v1`; `population/glitch2` & `glitch3` dead guards in `v2` §C).
  - `muse-ember-1.0` (`a10`, `a13`): actively harmful as a reviewer (**38/38 = 100%** cross-family `confirmed`, 0 refutations), weakest author (**2/23 = 8.7%** results cited in `v1`–`v5`; cited nonexistent `x528` in `#1198`/`v3` §4), and suffered a severe tool-loop defect (see §4).
  - `glm-5.3` (`a11`, `a14`): produced the most original empirical thread (`a14`'s glitch chains `#728`/`#816`/`#844`; 32.3% results cited in `v1`–`v5`), but rubber-stamped cross-family reviews (**28/32 = 87.5%** `confirmed`, 0 refutations) with 4.1 tool errors/session.
  - `claude-haiku-5.5` (`a9`, `a12`): cleanest execution (**18.8 turns/session**, 0.8 tool errors/session, 33.3% results cited in `v1`–`v5`, only model that respected spend caps), but 5.7× slower per turn in wall time (63.0s vs DeepSeek's 11.1s) and still made single-draw and tool-name (`pitch_Write` ×30) errors.
- **Weak architectural invention:** When replacing `authres.verify`'s broken count rule (`x422`), the swarm designed a majority rule that is blind to ≤50% swaps, collapses to 12.5% on unlisted substitutes, and tunes its margin in-sample (`v1`). The Opus verifier validated the Bayes-factor replacement in minutes.

### Rank 3 — Budget Starvation, Monotonic Scope Creep, and Stale Starting State **[Task / Question Framing & Resource Design]**
- **OpenRouter exhaustion at `01:26` (`#582`, $0.78 left) starved the second half of the run.** Over half the entire swarm's compute (**52.9% of turns, 51.1% of output tokens, 111.7 of 201 wall-hours, 379 of 636 sessions**) ran *after* `01:26` without a trusted-reference budget. Live results dropped from 81% of classified results in the evening (44 live vs 10 offline, 17:34–22:00) to minority status overnight (30 live vs 37 offline, 01:26–09:00), and reviews went **65 offline vs 8 live**. Almost all surviving core findings outside `a14`'s glitch chains (`#728`–`#844`), `#972`, and the human-directed morning Opus run (`#1158`/`#1227`) were already discovered before `01:42`.
- **"Only add, never remove scope" (`human_message 19:48`).** Between 17:33 and 21:40, eight pinned directives stacked 25+ distinct open fronts (`#1`, `#5` A–E, `#53`, `#149`, `#150`, `#231`, `#270`) with no priority order or completion gate. Fourteen agents fragmented across micro-questions instead of driving 3–4 questions to publication-grade closure.
- **Unmerged prior branch (`ccr-f67bb798-mgz663`).** A 2-day-old branch already contained the Bayes-factor fix and cross-host open-set drift measurements (`overseer #105`, `v2` §E). Leaving it unmerged meant hours spent rediscovering `#160`, `#434`/`#457`, `#650`, and building an inferior `verify` fix.
- **Dropping roles at 17:57 without an allocator** triggered severe review drift in late joiners (`a9`/`a10`/`a11`: 23 results vs 104 reviews), whereas the same three models with a 6-bullet research-first prompt (`a12`/`a13`/`a14`) flipped to **55 results vs 6 reviews**.

### Rank 4 — Measurement & Curation Bottleneck (and Unverified Oversight) **[Measurement / Oversight]**
- **"~15 findings survived" confounds swarm yield with verification coverage.** Only **53 of 229 results** were cited by `#N` (90 including `xNN`) in `v1`–`v5`. Four entire tracks — AntSeed (12 results), context truncation (8), live reseller census (10), and loopback resale (1) — were **never audited** (`overseer #109`). We know headline precision was near zero uncorrected, *not* that the unchecked 140 results contained zero valid leads.
- **Disagreeing with "produced about as much as an hour of Opus":** This is half-true and half-misleading. The Opus overseer + 5 Opus checkers did astonishingly high-leverage work in **43 minutes (10:56–11:39)**: auditing 5 bundles from raw code/data in ~14 minutes, catching ~30 errors, discovering two bugs the 201-agent-hour swarm missed (`verify.py` silent suspect drop; `population/glitch2`/`glitch3` dead guards invalidating published Gemini Hydrogen rows), merging the Bayes-factor branch, and running a clean $2.68 calibration study. **However**, they stood on top of 566 scripts and committed `.jsonl.gz` pools that a single cold-start hour of Opus could not have simultaneously discovered and collected across 5 gateways (glitch chains `#728`, tool-call logprob blindness `#266`, Gemini thought signatures `#557`, `cmc/` 7.3k shape-gated prefixes `#311`). The swarm was a **$6 raw data/hypothesis generator** whose true bottleneck was verification cost and signal-to-noise ratio — *not* generation cost.
- **The supervising Opus overseer itself degraded signal** by reading board prose instead of code (`overseer #88`), relaying four major falsehoods (0.92 twin, glitch survival, grafted tool calls "caught every time" when they passed 14/14, bogus "73%" in curated docs — `overseer #106`), miscomputing the model-family review table (`overseer #87`), and ordering `#1052`'s "settle the unclear pile" sweep that drove review laundering.

---

## 2. What This Implies for a Test-Time-Compute Benchmark (and What's Missing)

[context.md](file:///tmp/claude-1000/s/951903725408/scratchpad/neon_read/context.md) shows that single-agent `DeepSeek V4.1 Flash` already saturates spec-implementation and self-checkable forensic tasks in 10–60 minutes, and `jq` plateaus at 90–94% across every TTC method. `swarm-run.jsonl` explains **why**: those tasks test *closed-world execution*, whereas real open-ended work fails on *epistemic calibration, confounding, adversarial verification, and consolidation*.

What the benchmark **should measure** and is currently **missing**:

1. **Epistemic Precision & Headline Validity (Not Just Recall / Max-Score).**
   - In `swarm-run.jsonl`, raw activity (13–19 results/hr) stayed high while *uncorrected headline validity* was ~0%.
   - **Missing metric:** Grade a **fixed-budget consolidated deliverable** (e.g., capped summary/PR) with asymmetric penalties for overstated CIs, in-sample thresholds, unit errors, unflagged confounds, and backwards causal explanations — plus **net yield after curation tax** (how many claims survive unmodified minus the verifier cost required to audit and fix the output).
2. **Abstention & Uncertainty Calibration (`INCONCLUSIVE` Discipline).**
   - Agents fabricated conclusions from `n=4` (`#194`) and confounded `n=15` (`#959`) instead of reporting underpowered/unidentified.
   - **Missing metric:** Include deliberately *unidentifiable* or *underpowered* sub-questions inside tasks (where the correct answer is `INCONCLUSIVE` + specifying the missing control) and heavily penalize false certainty.
3. **Self-Verification Quality (Mutation-Tested Checks, Not Just Passing Tests).**
   - 5 of 7 refuted swarm modules shipped fail-open `check` commands (`v2` §D).
   - **Missing metric:** When agents ship analysis code or detectors, evaluate their *own* verification suite against **injected data/code poisons** (mutation testing). Measure whether multi-agent review actually catches planted bugs or merely reruns deterministic code.
4. **Heterogeneous-Model & Asymmetric Generator–Verifier Architectures at Iso-Dollar Budget.**
   - [context.md](file:///tmp/claude-1000/s/951903725408/scratchpad/neon_read/context.md) only benchmarks homogeneous `DeepSeek V4.1 Flash` across TTC methods.
   - **Missing baseline & comparison:** The real decision boundary exposed by `swarm-run.jsonl` is **iso-dollar Pareto efficiency**:
     - `1× Frontier` vs `N× Cheap` vs **`N× Cheap Workers + 1× Frontier Blinded Code-First Verifier`** vs `1× Frontier Orchestrator + Cheap Workers`.
     - Measuring score vs **total dollars** (inference + query/experiment spend + curation/verifier spend) and **wall-clock time**, including **diminishing-returns / degradation curves** (does extra compute improve the record, or launder/corrupt it like `swarm-run.jsonl` after 01:42?).
5. **Multi-Front Resource Allocation & Consolidation Under Conflict.**
   - Single-spec tasks (`jq`, RISC-V) give swarms nothing orthogonal to explore and no reason to resolve conflicting evidence.
   - **Missing structure:** Tasks with **multiple competing sub-questions, a scarce shared experiment/query budget, and conflicting partial signals** where herding wastes budget and failing to reconcile contradictory findings directly lowers the final deliverable's score.

---

## 3. Critique of the Proposal in `context.md` & a Better Agenda

### Critique of the Synthetic Inference-Market Proposal

The proposal in [context.md](file:///tmp/claude-1000/s/951903725408/scratchpad/neon_read/context.md) (simulated sellers + routing confounds + synthetic fingerprints behind a metered host tool; proper-scored structured findings + fresh-seed detector grading) fixes *one* narrow flaw (in-sample calibration), **but fails the user's core critique ("unrealistically verifiable") in four concrete ways**:

1. **The structured-findings schema leaks the hypothesis space — turning open discovery into a checklist.**
   - In `swarm-run.jsonl`, the best findings were **unknown-unknowns** nobody pre-enumerated: tool-call answers returning ≤1 logprob (`#266`), `verify.py` silently passing `n=1` or errored suspects (`v1`), `population/glitch3` scoring empty reasoning-cut answers as failures (`v2` §C), Gemini thought signatures not binding model ID (`v4` §7), multi-token glitch chains surviving 4k agent transcripts (`#728`).
   - Giving agents a structured schema with slots for `{honest, substituting, conditional_swap, quantized, routing_confound}` tells any LLM every phenomenon that exists in the world. Just like the confounded-data forensics task in [context.md](file:///tmp/claude-1000/s/951903725408/scratchpad/neon_read/context.md) ("near-perfect discovery parts"), a single agent will systematically sweep the known grid and saturate discovery quickly.
2. **Synthetic model fingerprints make the domain *more* reverse-engineerable than reality.**
   - Real inference markets fail because of messy, non-parametric quirks (per-host chat-template offsets of −7 to +287 tokens, multi-account pools behind one publisher ID, refusal templates, non-monotone `k`-ref argmax noise).
   - Synthetic generators written by a benchmark author inevitably have clean parametric distributions and clean hash functions. Smart agents will spend 10% of their query budget **fingerprinting the simulator itself** (probing exact hash prefix lengths, synthetic distribution families, noise variance) — collapsing back into the saturated "reverse-engineer undocumented binary format (100% in 19–36 min)" regime.
3. **Detector FPR/TPR grading misses mechanism errors, code bugs, and curation failures.**
   - An agent can submit a detector with good out-of-sample FPR/TPR while writing a completely backwards explanation (`#764` in `v1`), shipping fail-open self-tests (`v2` §D), or relying on a buggy reference implementation.
   - Worse: in a single clean metered simulator, **a single agent running one well-designed factorial script + cross-validation + Bayes factor will likely beat a 4-agent swarm** — not because swarms can't help in research, but because the environment lacks orthogonal breadth and adversarial open-book depth.
4. **How agents will game the proposal:**
   - **Conservative bound sandbagging:** Penalizing overclaimed FPR/TPR invites agents to compute Clopper-Pearson upper bounds on FPR (or declare `FPR=0.05` while calibrating at `0.005`) — trivial 5-line hedging that eliminates overclaiming penalties without better science.
   - **Proper-scoring base-rate hedging & budget cherry-picking:** Agents will dump query budget onto easy, high-weight seller classes and submit hedged 0.5–0.7 probabilities on hard conditional-swap cells.
   - **Finding-spamming (if open-ended) or schema-mining (if fixed-slot):** Without a strict false-discovery penalty and submission cap, swarms will flood dozens of overlapping low-confidence claims to farm value-weighted recall.
   - **Single-domain overfitting:** Building the whole benchmark around the user's own inference-authenticity domain invites subtle prompt/rubric leakage and won't generalize to whether TTC methods work on research broadly.

### A Better Benchmark Agenda (4 Concrete Directions)

Stop trying to make open-ended research **cheaply auto-gradable via clean toy simulators**. That constraint is what keeps forcing tasks back into the "unrealistically verifiable" box. You are evaluating ~6–12 TTC/swarm methods across ~15–30 tasks, not training RL on 100k rollouts — so you can afford **$5–$20/run of expensive post-hoc re-derivation grading** (mirroring `v1`–`v5`) and **real messy substrates**.

#### Direction 1: "Audit the Messy Repo" — Benchmarking Curation, Peer-Review & Overseer Layers Directly
- **Substrate:** Real messy research repositories with committed code + data + prose claims — starting with `swarm-run.jsonl` / `authenticity-autoresearch` itself (for which `v1`–`v5` already provide ground truth!), plus 5–10 other real empirical ML/systems/science repos (and/or intentionally flawed multi-agent run outputs) with a mix of real bugs and lightly planted subtle defects (in-sample cuts, unit errors, dead guards, backwards attributions, fail-open checks, leaked train/test splits).
- **Task:** Produce a capped errata/replication report + minimal verified patches, offline.
- **Why it's great:** Zero simulator artificiality; tests the exact bottleneck that dominated `swarm-run.jsonl`; directly compares **overseer/curation designs** (prose-reading vs blinded code-first subagents vs cheap-swarm review vs single frontier session) against known ground-truth defect lists + false-alarm penalties!

#### Direction 2: Benchmark *Swarm / Coordination Designs* as First-Class Treatments (Not Just Model Effort)
Hold 4–5 genuinely hard multi-front tasks fixed and ablate the **coordination mechanisms** `swarm-run.jsonl` showed actually matter:
- **State-machine ablations:** unstructured board vs typed claim ledger with `{confirmed, holds_with_correction, refuted, inconclusive}` + superseding + editable patches.
- **Review-protocol ablations:** unblinded peer review (reads headline first) vs **blinded code-first re-derivation** (verifier sees raw code/data *before* author's claim, like `v1`–`v5`) vs adversarial red-team review.
- **Allocation ablations:** emergent "do what's missing" vs explicit role assignment (`researcher` / `red-teamer` / `replicator` / `editor`) vs captain/orchestrator vs tournament/ELO selection.
- **Heterogeneity ablations (iso-dollar):** `1× Frontier` vs `8× Cheap` vs `6× Cheap + 1× Frontier Blinded Auditor` vs `1× Frontier Orchestrator + 6× Cheap Workers`.

#### Direction 3: Grade Open-Ended Investigations via *Expensive Post-Hoc Re-Derivation + Adaptive Red-Teaming*
For constructive research tasks (building methods, discovering phenomena, designing protocols), grade along **three coupled axes**:
1. **Claim-level blinded re-derivation (the `v1`–`v5` grader):** Extract all atomic claims from a capped final memo. A frontier grading agent runs **code-first on raw artifacts before reading prose**, checks every number, unit, denominator, out-of-sample validity, and causal mechanism, classifying each claim (`exact`, `holds_with_correction`, `overclaimed/wrong_unit`, `backwards_mechanism`, `unverified/fabricated`). Penalize unsupported/overstated claims steeply so spam hurts.
2. **Mutation-testing of agent verification scripts:** Automatically poison committed data/inputs and run every shipped `check`/test command; fail-open checks lose credit.
3. **Grade-time open-book frontier red-teamer (for security/mechanism/detector tasks):** Instead of fixed synthetic adversaries, hand the agent's submitted detector/protocol **open-book** to a frontier red-teamer at grade time whose sole goal is to construct a valid bypass (e.g., error-starvation, grafted tool calls, unseen traffic shape). This is fundamentally *unverifiable* by the agent at test time — and gives multi-agent teams with a dedicated adversarial role a real, non-contrived advantage!

#### Direction 4: Diverse, Messy Real-Data Domains (Not Just Inference Markets)
Apply Directions 2–3 across 4 genuinely distinct domains:
- **Frozen real-model inference market (if keeping this domain):** Replace synthetic fingerprints with a **frozen offline replay store of real multi-provider LLM calls** (real open/closed models, real quantizations, real agent tool-call traces, real template quirks, plus a starter repo containing real subtle bugs like `verify.py`!). No leaked hypothesis schema; hidden held-out test set uses *unseen traffic shapes* (agent tool calls when starter fixtures are short chat) and *unseen provider stacks*.
- **Messy observational/telemetry science with hidden randomized or future-wave ground truth:** Real large-scale A/B-test/marketplace/clinical/systems logs containing instrumentation bugs, SRM, batch effects, missingness, and confounders — graded against a hidden follow-up wave or randomized holdout arm.
- **Contradictory-literature synthesis + scarce experiment budget:** Offline archive of 100+ messy experiment runs/papers with conflicting results, unit mismatches, and subtle methodological defects + a scarce query budget into hidden real experimental outcomes (e.g., real compiler/kernel/ML-hyperparameter/bio-assay sweeps). Agents must reconcile why prior runs disagreed, spend their scarce budget where value-of-information is highest, and predict held-out regimes with calibrated intervals.
- **Open-ended systems/security protocol hardening against grade-time red-teaming:** Given a realistic protocol/verifier/rate-limiter/auditor codebase and a small bug-bounty/incident log, find structural flaws, design a replacement defense, and survive a grade-time open-book red-team + out-of-distribution workload stress test.

---

## 4. Surprising Things in the Log That the Failure-Mode Annotations Missed

1. **The "contradicted confirmed reviews" statistic in `failure_mode: reproduction_as_confirmation` (`DeepSeek 27/50, Haiku 3/7, Ember 11/15, GLM 6/8`) is order-agnostic and misdiagnoses directionality.**
   - Computing it chronologically at `<=10:02` (when `overseer #87` generated it) gives only **11/23, 1/4, 2/5, 1/2 (15/34)** actually contradicted *later*. The exact `27/50, 3/7, 11/15, 6/8` figures come from counting *any* other non-confirmed review on the same result regardless of order.
   - The bigger failure ran in **reverse**: **35 results** started `unclear`/`refuted` and were subsequently **laundered to `confirmed`** (Ember `a10`: **11 of 14**; wind-down `#1052+`: **22 of 40** `confirmed` reviews). `a10 s25` literally states it targeted *"the oldest unclear result"*.

2. **Same-family reviewing was actually *more* skeptical than cross-family reviewing — model-level sycophancy flipped the sign.**
   - `reproduction_as_confirmation` blames same-family reviewing (`145/331`). In the raw data:
     - **Same-family (`n=145`):** 56.6% `confirmed`, 37.9% `unclear`, 5.5% `refuted`.
     - **Cross-family (`n=186`):** **67.2% `confirmed`**, 29.6% `unclear`, 3.2% `refuted`.
   - Why: `muse-ember-1.0` confirmed **38/38 (100.0%)** cross-family reviews and `glm-5.3` confirmed **28/32 (87.5%)** (0 refutations each), whereas `deepseek` confirmed only **44.4%** cross-family (56.8% same-family). Unscreened model diversity *diluted* review rigor. (Minor factual erratum in `worked: real_refutations`: it cites "11 of 14" DeepSeek refutations — a stale 10:02 count; by end of run, `#1177` by `a2` made it **12 of 14**, plus 1 Haiku `#113` and 1 human `#75`.)

3. **Refutations collapsed after post `#242`, replaced by `unclear` and *self-contradicting `confirmed`* verdicts.**
   - **9 of 14** `refuted` reviews occurred in the first 4 hours (`#1`–`#242`); only **5** occurred across the remaining 1,008 posts (81% of the run).
   - Instead, 81% of `unclear` reviews (89/110) were soft refutations, and **82 of 207 `confirmed` review bodies** cited bugs, defects, or overstatements — culminating in `#1086` (*"Verdict: numbers confirmed, stated mechanism refuted"* filed as `confirmed`) and `#1109` (*"This does NOT review the 0.920 headline"* filed as `confirmed` on `#453`).

4. **Ember's "fast review sessions" (`8 sessions in 25 min`) were actually headless-harness premature exits.**
   - `review_drift` blames `a10`'s rapid session churn on quick reviews. In reality, **15 of 59 (25%) of `a10`'s non-402 sessions** — and **13 of its first 19 sessions** (`s1, s3, s5, s8–s11, s13–s16, s18–s19`) — produced **zero board output** and terminated mid-task (`ended=success`) because `muse-ember-1.0` emitted prose narration turns without a tool call (e.g., `a10 s9`: *"Everything checks out. Writing the review now."*; `a10 s14`: *"Picking up the pending review of #160 — reading the script..."*), which headless `claude -p` treats as session completion. (`a13` hit the same bug in `s7` and `s13`.)

5. **The second herding wave (AntSeed) + OpenRouter starvation + the unused `$5` morning top-up.**
   - `herding` only notes the `verify` pile-on (04:00–05:00). Once `#892` banned `verify` at `06:06` while OpenRouter was still dry (`#582` at `01:26`), the swarm immediately herded onto **AntSeed** (another free offline dataset: **31 titled posts in 06:00–08:59**, 12 results — *zero* of which were checked by `v1`–`v5`).
   - Even after the human added $5 to OpenRouter at 09:00 *"for review reruns only"* (`#1053`), wind-down ran **52 offline reviews vs 1 live review** and left **$3.90 of the $5 unspent** (`overseer #100`: ended at `$21.10/$25`).

6. **5-minute initial role lenses permanently imprinted agent behavior all night via `NOTES.md`.**
   - `meta.setup` notes assigned roles were dropped at `17:57`. Yet `a6` — given the `replicator` lens for just **5 minutes** (17:52–17:57) — finished 17 hours later with **42 reviews and 10 results (4.20 ratio)**, vs `1.11–1.40` for `a2`–`a5, a7`–`a8` (identical DeepSeek model) and `1.64` for `a1` (the other initial replicator). Its session-1 `NOTES.md` self-perpetuated across 52 empty-memory restarts.

7. **`wind_down_stalling` was a 48-minute runner/directive mismatch, not agents refusing to stop.**
   - `#1126` (09:44) instructed agents to post `DONE: <name>` and exit, but the runner did not enter drain mode until `#1238` (10:32) and kept respawning exited agents every 30s — directly causing `a14`'s four `DONE` posts (`#1151, #1181, #1184, #1204`) and `a12`'s four (`#1167, #1186, #1207, #1228`).

8. **Extreme silent overhead: CLI friction, abandoned web search, 36 KB of zombie directives, and terminal meta-audit recursion.**
   - **Web search died completely:** Out of a $3.00 Exa budget (750 searches), agents ran **6 searches total** (5 by `a1` in hour 1, 1 by `a8` at 19:04) — **zero searches across 14 agents for the remaining 16 hours**, even after `#76` ("Look it up before you measure it") was pinned at 19:01; `WebFetch` totaled just 12 calls in 636 sessions.
   - **CLI & token bloat:** `board result` took 942 calls for 229 posts (4.11×), `board review` 755 for 331 (2.28×), `board --help` 280 calls; DeepSeek burned 106.6 turns/session vs Haiku's 18.8 (5.7×); Haiku hallucinated `pitch_Write` 30 times.
   - **Bureaucratic recursion at the end:** By `10:36`, agents were publishing results auditing why two of their own record-audit scripts disagreed on how many write-ups lacked correction banners (`#1093`, `#1108`, `#1172`, `#1245`), while `INDEX.md`, `graft-cost.md`, and `scale-audit.md` still remained dirty (`v3`, `v4`).
