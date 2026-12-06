# Gemini 4 Neon (xhigh, web access) on what separates TTC techniques, with preregistered screen predictions (2026-12-05)

Committed before any separation-screen run finished (sep_screen DONE count was 0). Raw model output follows.

# 1. A First-Principles Theory of What Separates Test-Time Compute Techniques for LLM Agents

Test-time compute (TTC) techniques do not form a single scalar axis of "more intelligence." They operate on **different failure modes of the score distribution** $S \in [0, 100]$ of an unattended agent. A technique separates from a single high-effort agent **if and only if** the task sits in a regime where the single agent's dominant bottleneck matches the specific mathematical lever that technique pulls.

## 1.1 The Five Governing Task Properties

Every agentic task can be positioned along five structural axes:

1. **Local Verifiability ($V \in [0, 1]$) — The Oracle Gap.**
   Can the agent tell locally whether a candidate solution (or sub-solution) is right, and rank continuous quality without seeing the hidden grader?
   * **$V \approx 1$ (exact/self-verifiable):** I/O trace matching (`reverse_engineer_v3`), VLIW cycle simulator (`accel_kernels`), equivalence + instruction count (`superopt`), reference compiler oracle (Carlini's 16-agent Rust C compiler using GCC), formal/programmatic evaluators (AlphaEvolve; ALE-Bench local scorer), executable specs (your 20-page config language, 99.4% blind).
   * **$0 < V < 1$ (proxy-verifiable):** Partial visible tests (`jq` with tests), self-written tests against a complex/implicit spec (`riscv_emu_blind`, `jq_full_blind`), CV proxies (`MLE-bench`). Selection suffers from Goodharting and silent proxy ceilings.
   * **$V \approx 0$ (judgment-limited):** Causal identification and CI calibration (`causal_forensics` estimates), open-ended empirical research (your 14-agent inference-seller swarm). Without an external verifier, selection collapses back onto the model's own judgment — exposing Brown et al.'s (*Large Language Monkeys*, 2024) **verifier divide** (coverage/pass@$k$ climbs log-linearly toward 95%+, while majority vote and reward-model selection plateau early).

2. **Decomposability & Partial-Credit Composability ($D \in [0, 1]$).**
   Can the task be partitioned into $M$ loosely coupled subproblems with independent verification so the total score is composable across attempts ($\frac{1}{M}\sum_{j=1}^M \max_i s_{ij}$), or is it tightly coupled/sequential where you must adopt one coherent whole ($\max_i \frac{1}{M}\sum_{j=1}^M s_{ij}$)?
   * By Jensen's inequality, whenever per-item success varies across contexts/draws, **per-item adoption strictly dominates whole-run selection**:
     $$\frac{1}{M}\sum_{j=1}^M \max_{i=1..k} s_{ij} \;\gg\; \max_{i=1..k} \frac{1}{M}\sum_{j=1}^M s_{ij}$$
   * Empirically, Kim et al. (*Towards a Science of Scaling Agent Systems*, Google/MIT 2025) measured up to **+80.8%** gain for multi-agent architectures on parallelizable/decomposable tasks versus up to **-70.0%** degradation on strictly sequential tasks due to handoff overhead and compounding errors.

3. **Horizon Load vs. Single-Session Capacity ($H / H_{\text{cap}}$).**
   Every model + harness has a finite effective single-session capacity $H_{\text{cap}}$ set by two distinct mechanisms:
   * **Context rot** (Chroma *Context Rot*; Anthropic *Effective Harnesses for Long-Running Agents*): attention dilution, constraint drift, and fixation on dead-end traces long before the nominal context limit.
   * **Premature / natural stopping** (*Stopping is Not the Limit* / SCoRe; FrontierSWE's Proximus harness): RL-trained agents carry a learned work-per-session prior and emit a stop response after "a session's worth of effort" or a stall burst, even with visibly unfinished work on disk.

4. **Error Correlation ($\rho$), Run Variance ($\sigma^2$), and Serial Depth Requirement ($d$).**
   * **Effective sample size** under pairwise inter-run error correlation $\rho$ is:
     $$N_{\text{eff}} = \frac{N}{1 + (N - 1)\rho}$$
     When errors are stochastic/path-dependent ($\rho \approx 0$, high $\sigma^2$, bimodal crashes like `accel_kernels` 71 vs. 9), $N_{\text{eff}} \approx N$ and independent draws yield huge leverage ($1 - (1-p)^N$, order statistic $\mathbb{E}[\max] \approx \mu + c_N \sigma$). When errors are systematic model blind spots ($\rho \to 1$: quirky `jq` edge cases, collider traps in `causal_forensics`, methodological confounds in open research), $N_{\text{eff}} \to 1/\rho \approx 1$: adding homogeneous copies cannot fix what the model systematically believes.
   * **Depth-gated insight ($d$):** Some problems have $p_{\text{low}} \approx 0$ and only become solvable when a single coherent chain-of-thought chains enough deductive steps (`low -> high -> max`). Snell et al. (*Scaling LLM Test-Time Compute Optimally*, 2024/2025) showed parallel Best-of-$N$ works well on easy/medium problems ($p_0$ non-trivial), whereas hard problems require deeper serial computation/revision.

5. **Filesystem State Compressibility.**
   Can verified partial progress be persisted cleanly into code/tests/scoreboards so a fresh context loses almost no tacit state while shedding 100% of context rot? High compressibility (`reverse_engineer_v3`, `accel_kernels`, Git-backed repos) empowers restarts and subagents; low compressibility (tacit mental models over noisy data, unmaterialized proofs) imposes a cold-start tax.

---

## 1.2 Technique-by-Technique Separation Matrix

| Technique | Primary Mechanism | When It Clearly Beats Single `high` (and by how much) | When It Ties or Loses to Single `high` | Key Literature Support / Tension |
|---|---|---|---|---|
| **Reasoning effort (`low` $\to$ `high` $\to$ `max`)** | Serial deductive depth *before* acting; anticipates edge cases and non-obvious architectures inside one CoT. | **Depth-gated insights** (single VLIW kernel, codec, circuit synthesis: often +15–40 pts) and **low-verifiability tasks** ($V < 1$: blind specs, causal identification: +5–20 pts) where execution feedback cannot catch sloppy mistakes. | **High-verifiability grind** (`jq` w/ tests: low 91.8 vs high 92.1; `reverse_engineer_v3`: low 47.9, high 53.1, max 53.2) where fast tool feedback substitutes for internal CoT; **overthinking / distractor traps** (inverse scaling). | Snell et al. (2024): serial depth needed for hard bin. Gema et al. / Anthropic (2025, *Inverse Scaling in Test-Time Compute*): longer reasoning can degrade via distractor fixation, framing overfitting, and deductive drift. |
| **Same-context `"continue"` nudges** | Overrides premature stopping while keeping 100% of tacit in-context state — **but keeps 100% of context rot and fixation**. | Narrow niche: agent stopped mid-flight on a tightly coupled task while context was still clean and approach was sound (+5–15 pts). | Almost everywhere once rotted or anchored (`jq`: 90.3 vs 92.1; `reverse_engineer_v3`: 55.1 vs 53.1). Nudging a fixated context produces circular tinkering or polite re-assertion of completion. | *Continue or Restart?* (coding agents): uninterrupted continuation beats premature killing *before* rot (early failure prediction AUC ~0.50). *SCoRe*: stop bursts need context compaction/reframing, not bare nudges. |
| **Fresh-context restarts (files only)** | **Triple lever:** (1) resets natural-stopping clock ($k\times H_{\text{cap}}$), (2) purges context rot & fixation, (3) sequential monotone ratchet on disk when $V \approx 1$. | **$H > H_{\text{cap}}$ + compressible state + $V \approx 1$** (`reverse_engineer_v3`: +36 pts at `restarts:4`); **bimodal / catastrophic-start tasks** (`accel_kernels`: rescues ~9 crashes); **coupled blind specs with large headroom** (`riscv_emu_blind`: fresh unanchored code/test audit, +10–20 pts). | **Unverifiable judgment ($V \approx 0$)** (`causal_forensics`): without a ratchet pawl, restarts can over-adjust or anchor on Session 1's plausible files. **Saturated tasks** (zero headroom). Slower wall-clock ($k\times$) than parallel methods. | Paradigm 3 (*Swarms do not yet raise the roof*, Zanichelli & Leech, Nov 2026): **fresh-context restarts beat 8-agent swarms at matched 32M tokens**. Anthropic (*Effective Harnesses*): file-backed session handoffs cure context rot. |
| **Orchestrator + fresh subagents adopting files** | **Quadruple lever:** (1) explicit decomposition keeping every worker $\ll H_{\text{cap}}$, (2) clean focused contexts, (3) centralized verification & per-item adoption ($\frac{1}{M}\sum \max s_{ij}$), (4) wall-clock parallelism. | **Decomposable + locally verifiable + $H > H_{\text{cap}}$** (`reverse_engineer_v3`: 100% vs 53% high and 88.8% restarts:4; `accel_kernels`). Massive gain (+30–50 pts) *and* fast wall-clock. | **Tightly coupled or unverifiable tasks** (`jq_full_blind`, `causal_forensics`, single-insight kernels): interface mismatches, lossy delegation summaries, and no oracle for the orchestrator to verify adopted files (ties or loses by -2 to -10 pts). | Kim et al. (2025): centralized orchestrator acts as a validation bottleneck, containing error amplification to **4.4×** vs **17.2×** in unverified independent agents; wins big on parallelizable tasks, degrades on sequential ones. Cemri et al. (2025, MAST): inter-agent misalignment & missing verification drive 41–86% MAS failure rates. |
| **4-agent isolated swarm (best-of-4)** | Pure independent draws: variance reduction and whole-run order statistic ($\max_i S_i$), zero coordination tax, 1× wall-clock. | **High-variance, whole-task verifiable problems** where single runs crash or spread widely (`accel_kernels`, short-horizon RE-Bench best-of-$k$, `superopt` upper tail: ~+$1.03\sigma$). | **Horizon-limited multi-item tasks** (`reverse_engineer_v3`: 60.2% vs 100% subagents — max of four 53%-capacity runs is still ~60%!). **Unverifiable tasks** ($V \approx 0$): cannot reliably pick the best of 4 without an oracle. Dominated in token efficiency by restarts whenever progress compounds. | Brown et al. (2024): pass@$k$ scales only when an automatic verifier exists. RE-Bench (METR): best-of-$k$ excels on short horizons; continuous serial depth dominates longer horizons. |
| **4-agent swarm w/ shared board of verified artifacts** | Parallel exploration + cross-pollination of verified winners (island-model search / recombination) in ~1× wall-clock. | **Uncapped continuous optimization with deceptive local optima + exact evaluator** (ALE-Bench, AlphaEvolve, `superopt`: 148–156 vs 126–151) where parallel agents avoid serial path-dependence and recombine verified breakthroughs; **massive verifiable builds with lockfiles** (Carlini's C compiler) for wall-clock speed. | **Unpartitioned item lists** (`reverse_engineer_v3`: 58.9/75.4 vs subagents 100 — agents step on toes and duplicate easy items). **Unverifiable/weakly-verified boards** (your 14-agent research swarm): herding, sycophancy, review drift, board-induced context rot, and error correlation jump. Usually **loses on token efficiency** to fresh restarts. | **Toby Ord** (*Swarm Scaling*, Sept 2026): stepping-on-toes exponent **$\lambda \approx 0.57$** (16× swarm $\approx 4.9\times$ serial depth). **Paradigm 3** (Nov 2026): swarms are ~6× faster wall-clock but incur a **~7% quality penalty** at equal tokens and fail to raise the ceiling over fresh restarts. **Choi et al.** (*Debate or Vote*, NeurIPS Spotlight) & **AceMAD** (ICML): unverified peer communication is a **martingale** (no positive drift to truth) and collapses into correlated consensus ("Martingale Curse"). |

### Resolving Your Own Data Through This Lens
* **Why `reverse_engineer_v3` exploded for `subagents:4` (100) and `restarts:4` (88.8) while stalling for `single high/max` (53), `continue:2` (55), `swarm isolated` (60), and `swarm board` (67):**
  24 files exceed one clean session's $H_{\text{cap}}$ (~12–13 items). `max` effort doesn't expand $H_{\text{cap}}$. `continue:2` nudges a rotted/anchored context. `swarm isolated` takes $\max$ of four ~53% draws ($\approx 53 + 1.03\sigma \approx 60\%$). `swarm board` suffers stepping-on-toes duplication without clean partitioning. `restarts:4` chips away sequentially across 4 fresh horizons (88.8%). `subagents:4` partitions into ~6-item slices ($\ll H_{\text{cap}}$) with clean contexts + orchestrator verification = 100%.
* **Why your 14-agent research swarm matched ~1 hour of Opus:**
  You are **mostly right** about per-model correlated blind spots ($\rho \to 1$, $N_{\text{eff}} \approx 1$) capping judgment-limited ($V \approx 0$) research — *and* a free-form message board actively degrades *below* that cap via herding, sycophancy, and the Martingale Curse (review drift reinforces plausible in-sample claims rather than falsifying them).

---

## 1.3 Which Task Properties Make Techniques Indistinguishable? (The Four Collapse Regimes)

Techniques collapse onto the same score whenever a task falls into any of four regimes:

1. **Ceiling Saturation ($H \ll H_{\text{cap}}, V \approx 1, p_{\text{low}} \approx 1$):** Zero headroom (Zheng et al., *Long-Horizon Scaling: Stalls Predict When, Headroom Predicts How Much*, arXiv:2609.35236; Kim et al.'s capability-saturation threshold). Your CommonMark, SQLite sample, 20-page config spec (even blind), RAID recovery, and binary-format tasks all sit here.
2. **Proxy / Absorbing-State Plateau ($0 < V < 1$, visible tests $\ll$ hidden tests):** Your `jq` port with visible cases (every single method 90–94%). Passing 100% of visible cases creates an absorbing stopping state; all techniques stop at the exact same ~92% proxy ceiling.
3. **Correlated Blind Spots Without an Oracle ($V \approx 0, \rho \to 1$):** Every draw shares the same misconceptions, and even a rare lucky draw cannot be reliably selected. Restarts, subagents, and homogeneous swarms collapse to single-agent `high` (or degrade slightly via coordination/over-adjustment). Only **stronger models, deeper serial effort, externalized verifiers, or heterogeneous cross-family red-teaming** move this ceiling.
4. **Hard Capability Floor ($p \approx 0$ everywhere):** Required insight exceeds the model's reasoning horizon even at `max` effort, so parallel draws and restarts all stall at the same naive baseline.

---

# 2. Preregistered Predictions for the Pending Separation Screen

**Protocol:** Model = DeepSeek V4.1 Flash; $n = 2$ runs each for `low`, `restarts:4`, and `subagents:4`; compared against your existing `single high` baselines on hidden score (0–100). Ranges below are **~80% credible intervals** for the observed difference of means `(mean of 2 new runs) − (existing high baseline)`, with point estimates in parentheses.

| Task | Existing `high` Baseline | `low − high` | `restarts:4 − high` | `subagents:4 − high` | Dominant Separating Mechanism |
|---|---:|---:|---:|---:|---|
| **`reverse_engineer_v3`** | 53.1 *(54.1 / 52.0)* | **−10 to +2** *(−4)* | **+25 to +42** *(+34)* | **+40 to +47** *(+45)* | Exact $V$, full $D$, $H > H_{\text{cap}}$: scope isolation + per-item verification ratchet. |
| **`accel_kernels`** | ~40.0 *(~71 / ~9)*† | **−32 to +5** *(−16)*† | **+25 to +48** *(+38)*† | **+28 to +50** *(+40)*† | Exact $V$, 10 kernels ($D$ high, shared ISA), bimodal crash elimination + optimization ratchet. |
| **`riscv_emu_blind`** | 61.0 | **−20 to −5** *(−12)* | **+8 to +22** *(+14)* | **+4 to +20** *(+11)* | Blind spec with large headroom (37 pts) & derivable ISA: effort prevents silent bugs; fresh restarts audit & self-test; subagents face CPU-state coupling seams. |
| **`jq_full_blind`** | 77.0 | **−14 to −3** *(−8)* | **+2 to +11** *(+6)* | **−4 to +8** *(+2)* | Smaller headroom (18 pts), tightly coupled parser/evaluator, high-$\rho$ quirky semantics: effort matters (flipping `jq`-w/-tests!), restarts help modestly, subagents hit coupling friction. |
| **`causal_forensics`** | 87.2 *(88.8 / 85.5)* | **−16 to −4** *(−9)* | **−5 to +5** *(+1)* | **−8 to +3** *(−2)* | Discovery saturated (~63/64); remaining 12 pts are $V \approx 0$ causal/CI judgment: effort separates, restarts & subagents stall or slip without an oracle. |

> **†Important baseline caveat on `accel_kernels`:** Because your observed `high` baseline is bimodal (~71 and ~9, mean ~40), the deltas above are anchored to that **observed mean of ~40**. Relative to the *healthy* `high` mode (~71), my predictions are: `low` $\approx 15\text{–}35$ (**−35 to −55** vs healthy `high`), `restarts:4` $\approx 70\text{–}85$ (**0 to +15** vs healthy `high`), and `subagents:4` $\approx 72\text{–}88$ (**+2 to +18** vs healthy `high`). Two diagnostic hypotheses explain the ~9 run: (i) catastrophic early stall / broken shared VLIW harness / failed local correctness gate before stopping, or (ii) silent hidden-input correctness bug across shared code. Both `restarts:4` and `subagents:4` strongly suppress (i), and `subagents:4` also decorrelates (ii) across kernel slices, though `subagents:4` pays an ISA re-learning tax per worker.

### Structural Crossovers Predicted by the Theory

1. **Effort × Verifiability Flip:** On `jq` *with* visible cases, `low − high` was **−0.35** (flat). On `jq_full_blind` (same task, tests hidden), `low − high` flips to **−14 to −3**; similarly `riscv_emu_blind` (**−20 to −5**) and `causal_forensics` (**−16 to −4**) show real effort drops where `reverse_engineer_v3` (**−10 to +2**) stays noisy/small.
2. **Decomposability × Verifiability Crossover (`subagents:4` vs. `restarts:4`):**
   * `reverse_engineer_v3` ($V=1, D=1$): **`subagents:4 > restarts:4 >> high`**
   * `accel_kernels` ($V=1$, $D$ high with shared ISA): **`subagents:4 ≈ restarts:4 >> high`**
   * `riscv_emu_blind` ($V<1$, coupled CPU state): **`restarts:4 ≥ subagents:4 > high`**
   * `jq_full_blind` ($V<1$, tightly coupled + quirky): **`restarts:4 > subagents:4 ≈ high`**
   * `causal_forensics` ($V \approx 0$ on headroom, coupled dataset): **`restarts:4 ≈ high ≥ subagents:4`**

### Which Task/Technique Pairs Will Clearly Separate (Even at $n=2$)?

* **Clear, near-certain separations:**
  1. `reverse_engineer_v3` × `subagents:4` (massive +40 to +47 vs `high`, and likely +8 to +15 over `restarts:4`)
  2. `reverse_engineer_v3` × `restarts:4` (+25 to +42 vs `high`)
  3. `accel_kernels` × `restarts:4` and `accel_kernels` × `subagents:4` (+25 to +50 vs the noisy 40 `high` mean; primarily via crash elimination + sustained optimization)
* **Likely moderate separations (clean if per-run $\sigma \le 5$, borderline at $n=2$ if $\sigma \ge 8$):**
  4. `riscv_emu_blind` × `restarts:4` (+8 to +22)
  5. `riscv_emu_blind` × `low` (−20 to −5)
  6. `causal_forensics` × `low` (−16 to −4)
  7. `jq_full_blind` × `low` (−14 to −3)
  8. `accel_kernels` × `low` (clear drop vs healthy `high` ~71; potentially masked if compared only to mean 40 at $n=2$)
* **Predicted non-separations (null / noise / slight degradation):**
  * `causal_forensics` × `restarts:4` and `subagents:4`
  * `jq_full_blind` × `subagents:4`
  * `reverse_engineer_v3` × `low`

---

# 3. Concrete Task Designs & Measurement Design

## 3.1 Realistic Tasks Engineered to Maximize Separation

Rather than one omnibus benchmark, use a **5-task diagnostic battery** of realistic work people would actually hand an agent/swarm, with each task targeting a distinct quadrant of the 5-axis space so different techniques win on different tasks:

### 1. Effort-Maximizing, Swarm-Flat Task (Depth + Judgment, $V \approx 0$ or Single-Insight)
* **Option 1A — Quasi-Experimental Causal Audit (Hard Mode):** Hand agents a realistic multi-table observational dataset (e.g., marketplace pricing / clinical trial rollouts / ad-lift logs) where basic data cleaning is already done, and score 16–20 estimands spanning staggered DiD with treatment-effect heterogeneity (TWFE failure), collider/M-bias, weak/invalid instruments, selection-on-outcome, clustered/network standard errors, and Rosenbaum sensitivity bounds.
  * *Expected ordering:* **`max > high >> low`**, while **`restarts ≈ subagents ≈ swarms ≤ high`** (exposing correlated judgment ceilings and herding).
* **Option 1B — Single-Bottleneck Compression / Systems Kernel (Verifiable Single-Insight):** Build a lossless domain-specific columnar/time-series compressor (or single complex SIMD/GPU kernel like exact NFA regex or quantized GEMM) scored continuously on hidden-corpus `compression_ratio × throughput` with a hard correctness gate. Cannot be sliced across subagents; rewards deep architectural insight (`low << high << max`) and tests whether parallel search raises the ceiling over `max`.

### 2. `subagents`-Maximizing Task (High $D$, Exact $V$, $H \gg H_{\text{cap}}$)
* **Large Clean-Room Compatibility / Migration Suite:** Migrate or re-implement 30–50 realistic independent modules (e.g., POSIX CLI tools, legacy stored procedures, or binary protocol decoders in a real repo), each with an automated differential fuzzer against a reference binary/test suite, plus a thin integration manifest.
  * *Expected ordering:* **`subagents >> restarts > swarm board > swarm isolated > continue ≈ single high/max`** (at matched wall-clock; at matched tokens, `subagents ≈ restarts >> single`).

### 3. `restarts`-Maximizing Task (Tight Coupling, Exact $V$, $H \gg H_{\text{cap}}$)
* **Coupled Systems Hardening & Optimization Campaign (FrontierSWE-style):** Take a real 15–30k LOC tightly coupled codebase (e.g., an embedded SQL/KV storage engine with WAL + MVCC + crash recovery, or a real bytecode VM/JIT) with a rigorous local conformance, crash-fuzzing, and latency/throughput benchmark suite, and require fixing 25+ interacting bugs/regressions plus continuous performance optimization over an uncapped score.
  * *Expected ordering at matched tokens:* **`restarts > single high > subagents ≈ swarm board`** (and `restarts >> continue` due to context rot). Shared invariants punish parallel subagent edits; Git-backed fresh restarts compound cleanly (replicating Paradigm 3).

### 4. `swarm board`-Maximizing Task (Exact $V$, Deceptive Multi-Basin Search, Uncapped Score)
* **Multi-Basin Heuristic Optimization / ML Engineering Pipeline (ALE-Bench / AlphaEvolve / MLE-bench style):** Hard combinatorial optimization (vehicle routing, chip placement, or scheduling) or realistic tabular/multimodal Kaggle-style modeling where qualitatively different families (DP, simulated annealing, ILP/LNS; or GBDT, neural net, custom feature sets) occupy distinct local basins and **can be combined/ensembled** into a strictly stronger verified artifact. Board enforces programmatic scoring + diversity (MAP-Elites / archive of distinct verified candidates), not free-form chat.
  * *Expected ordering:* **`swarm board (archive) > restarts ≥ swarm isolated >> single high`** at matched wall-clock, and potentially `swarm board ≥ restarts` even at matched tokens by breaking single-trajectory path-dependence and enabling cross-basin recombination.

### 5. Decorrelation / Herding Stress-Test (Delayed Verifier, Red-Herring Trap)
* **Adversarial Root-Cause & Clean-Room Protocol Audit:** Either (a) diagnosing 6–8 subtle concurrency/security vulnerabilities in a realistic codebase containing planted plausible red herrings, graded only on working exploit/repro scripts (tests **`swarm isolated` vs `swarm board`** herding!), or (b) implementing an RFC protocol (e.g., Raft or HTTP/2 framing) completely blind, testing **`subagents` structured as Implementer + Clean-Room Adversarial Test-Writer** vs `restarts` vs `high`/`max`.

---

## 3.2 Measurement Design That Shows Separation Cleanly

### What to Vary (Controlling the Compute Confound)
1. **Cross effort × topology at matched budgets:** Do not compare 1×-token `single high` only against 4×-token `restarts:4`/`subagents:4`. Evaluate techniques along **iso-token (and iso-dollar, accounting for prompt-cache discounts vs. reasoning/output token cost)** budgets $B \in \{1\times, 2\times, 4\times, 8\times\}$ of a typical single `high` run, *plus* natural-stopping uncapped runs. Crucially include **`single max`**, **`4 × low` subagents vs `1 × high/max`**, and a **naive scripted per-item fresh loop** (to separate "fresh context per item" from "orchestrator intelligence").
2. **Anytime checkpoint logging:** Snapshot Git/workspace artifacts at every milestone or fixed token/time intervals (as in FrontierSWE's Proximus) so each run yields a full trajectory $S(t_{\text{wall}})$ and $S(C_{\text{tok}})$ without multiplying experiment cost.
3. **Separate generation from selection in `swarm isolated`:** Always report *both* **Oracle Best-of-$N$** (coverage upper bound) and **Self-Selected Best-of-$N$** (actual deployable score using only local verifier/judge), directly measuring the **verifier gap**.

### Sample Size ($n$) & Statistical Power
* With typical run-to-run $\sigma \approx 8\text{–}12$ points (and $>40$ on bimodal tasks like `accel_kernels`), $n=2$ yields $\text{SE}(\Delta) = \sigma$, making 95% CIs roughly $\pm 20\text{–}40$ points wide — able to see only 35+-point cliffs.
* **Minimum $n$:** Use **$n \ge 5$** per `(task, technique)` cell for screening (especially for the shared `high` reference baseline, which should have **$n = 8\text{–}10$** so its noise doesn't contaminate every delta), and **$n = 8\text{–}10$** on bimodal/optimization tasks. On multi-item tasks (20+ items), run **item-level paired bootstrap / permutation tests**, which drastically boost power.
* Report **full run dot-plots, median + IQR, catastrophic-failure rate $P(S < \tau)$, and bootstrap CIs** — never bare $n=2$ means.

### Core Metrics to Compute
1. **Three Pareto Frontiers:** Score at matched **total tokens / dollar cost**, Score at matched **wall-clock time**, and **Asymptotic natural-stopping ceiling** (plus Area Under the Anytime Curve).
2. **Toby Ord's Parallelizability Exponent ($\lambda$):** Fit the serial scaling curve $S_{\text{serial}}(C)$ using **fresh-context restarting single-agent runs** (critical per Paradigm 3 — using a non-restarting rotted single agent artificially inflates $\lambda > 1$!), then invert the $N$-agent swarm score at per-agent budget $c$:
   $$S_{\text{swarm}}(N, c) = S_{\text{serial}}\!\left(N^\lambda \cdot c\right) \implies \lambda = \frac{\log\big(C_{\text{serial}}^{\text{equiv}}(S_{\text{swarm}}) / c\big)}{\log N}$$
   * $\lambda \approx 1$: lossless parallelization; $0 < \lambda < 1$: speed at a token tax (Ord found ~0.57); $\lambda \le 0$: coordination/herding net damage.
3. **Item-Level Error Correlation ($\bar\rho$) & Effective Independent Samples ($N_{\text{eff}}$):** From the $n \times M$ pass/fail matrix of independent runs, compute mean pairwise error correlation $\bar\rho$ and $N_{\text{eff}} = N / (1 + (N-1)\bar\rho)$, plus compare **whole-run max** $\mathbb{E}[\max_i \bar s_i]$ against **per-item max** $\frac{1}{M}\sum_j \max_i s_{ij}$.
4. **Stall & Overhead Accounting (Zheng et al.):** Log fraction of budget used before natural stop, stall-onset time, fraction of items *never attempted*, and token split across **productive edits / verification / re-reading / coordination messages**.

---

# 4. What I Think You Are Getting Wrong

1. **You are conflating multi-agent architecture with total compute and natural-stopping overrides.**
   Your headline separation (`reverse_engineer_v3`: `single high` 53% vs `restarts:4` 88.8% vs `subagents:4` 100%) compares a single ~1×-budget session that stops early against ~4–5×-budget harnesses that force fresh contexts. You haven't matched tokens, and you haven't tested the obvious minimalist control: a **dumb single-agent per-item fresh-context loop** (no orchestrator LLM, just handing each unsolved file to a fresh session). If that loop also hits 98–100%, then `subagents:4` isn't winning via "orchestration" — it's winning via **context scoping and persistence**, exactly as Paradigm 3 warned.

2. **Your $n=2$ screen is dangerously underpowered, especially with a noisy shared baseline.**
   Comparing three new techniques at $n=2$ against a single-high baseline of `71` and `9` on `accel_kernels` (or single runs `61` on `riscv_emu_blind` and `77` on `jq_full_blind`) means baseline sampling error alone can flip the sign of every 8–15 point effect (`causal_forensics`, `jq_full_blind`, `riscv_emu_blind`) and make every delta on a task share the same baseline error. You should invest your next tokens in bringing the `single high` baseline to $n \ge 6\text{–}8$ (at least on `accel_kernels`) before drawing conclusions from $n=2$ screens.

3. **Dropping `max` effort from the pending screen removes the exact control you need to test effort vs. topology.**
   Your own earlier result showed `high -> max` drove the biggest gains on single-insight optimization while swarms didn't, and `causal_forensics` + the two blind tasks (`riscv_emu_blind`, `jq_full_blind`) are precisely where `high -> max` should separate from restarts/subagents. Running `low` vs `high` tests only the *degradation* side of effort, not whether deeper serial reasoning actually raises the ceiling where restarts and subagents stall.

4. **You are over-attributing the 14-agent research swarm failure solely to per-model judgment limits.**
   Correlated model blind spots ($\rho \to 1$) are real and set a hard ceiling for homogeneous copies, **but a 14-agent free-form message board is close to the worst possible multi-agent topology for $V \approx 0$ work.** It actively *destroys* epistemic hygiene via herding, sycophancy, review drift, and context pollution (the Martingale Curse). Before concluding that "more agents cannot beat 1 hour of Opus on open research," you would need to test **anti-herding epistemic structure**: blind independent replication (agents cannot read peers until committing hypotheses/estimates), harness-enforced holdout splits (preventing in-sample calibration mechanically rather than politely), dedicated adversarial falsifiers rewarded for breaking claims, and **cross-family model diversity** to actually lower $\rho$.

5. **Your `swarm isolated` and `swarm board` implementations appear confounded by selection and partitioning mechanics.**
   * If `swarm isolated` uses hidden-score max, it's an unrealistic oracle (unusable on blind/forensic tasks); if it uses self-selection, you need to log the oracle gap so you know whether generation or selection failed.
   * On `reverse_engineer_v3`, `swarm board` scored only 58.9/75.4 while `subagents:4` scored 100 — that strongly implies your board swarm lacks explicit **work claiming / partitioning** (unlike Carlini's Git-locked task queue) and is burning its budget duplicating easy items. You're partially measuring a fixable coordination bug in your board harness rather than a fundamental limit of artifact boards.

6. **You are treating "natural stopping" as a black box instead of measuring *why* runs stopped.**
   Without logging tokens consumed, turns taken, items attempted vs. skipped, and whether the agent thought it passed vs. gave up, you cannot separate **capability limits** (couldn't solve item 17) from **stopping-prior artifacts** (never even opened item 17) or **harness/tool crashes** (likely the `~9` run on `accel_kernels`). A 10-minute trajectory post-mortem on `accel_kernels` (~9 vs ~71) and `reverse_engineer_v3` (`high` vs `restarts:2` vs `restarts:4`) will tell you more than another 20 blind runs.

7. **Generalizing from DeepSeek V4.1 Flash alone risks mistaking a Flash-tier capacity cliff for a universal scaling law.**
   Flash-tier models typically hit context rot and premature stopping earlier than flagship models while having steeper effort-to-insight cliffs on hard reasoning. Per Kim et al.'s capability-saturation effect and Zheng et al.'s narrowing-improvement curves, some separations that look dramatic on V4.1 Flash (e.g., `subagents:4` on `reverse_engineer_v3`) will vanish on a stronger model that clears all 24 items in one session, while *other* separations (e.g., whether swarms raise the ceiling on 10-hour coupled engineering) only appear once the base model clears the capability floor. Validate key conclusions on at least one flagship model family too.

8. **Optimizing tasks purely for "raw score separation" can push you toward unrealistic puzzle packs instead of the real value of swarms.**
   If you select tasks solely because `subagents` beats `single` by +45 points in raw score, you will end up with embarrassingly parallel independent item batches (`reverse_engineer_v3`) that are really just disguised `for`-loops. As both Paradigm 3 and Toby Ord emphasize, the main real-world payoff of swarms today on *coupled* work is **wall-clock speedup ($\sim 4\text{–}6\times$ faster) at an acceptable token tax ($\lambda \approx 0.5\text{–}0.7$)** — not magically raising the single-agent intelligence ceiling. If you only plot uncapped final score and ignore wall-clock time and iso-token efficiency, you are measuring the wrong objective for what swarms are actually good at.
