# Hydrogen (Gemini 4, agy): what makes great swarms; benign undocumented-but-verifiable tasks

(Commissioned 2026-12-06; brief in docs/data/task_design_brief_2026-12-05.md context. Cyber content removed at the owner's request.)

# What Makes a Great Agent Swarm, How to Build the Harness, and Which Tasks Prove It

**Bottom line:** Across controlled matched-compute studies through late 2026, naive multi-agent swarms *lose* to a single agent or sequential restarts whenever tasks are sequential, internally verifiable, or homogeneous. Swarms beat single agents and restarts at matched compute only when the **harness** supplies what a single session cannot buy with more tokens: **(1) verified evolutionary stepping-stone accumulation across isolated islands**, **(2) parallel exploration of an undocumented state space paired with harness-verified discovery sharing**, **(3) scoped fresh contexts that compress noisy observations**, and **(4) adversarial falsification against a deterministic oracle**—while preventing weak models from skipping optional coordination protocols.

Your benchmark's Findings 1–6 match the literature almost point for point:
- **Finding 3** (`swarm_notalk` / `swarm_rogue_board` at 60–67 vs 100, zero `CLAIM` usage, 0–11 pt merge gain) is a textbook combination of **correlated blind spots** under a homogeneous model ([Estornell & Liu, 2024](https://arxiv.org/abs/2409.16292)) and **MAST inter-agent misalignment** where models under local task pressure ignore optional coordination signals ([Cemri et al., 2025](https://arxiv.org/abs/2503.13657)).
- **Finding 4** (12-bug KV task falling in 16 min) reflects **capability saturation**: [Kim et al. (2025/2026)](https://arxiv.org/abs/2512.08296) show multi-agent gains turn zero or negative once single-agent baseline performance passes ~45%.
- **Finding 6** (overnight 12× swarm on detector calibration yielding ~1 hour of a stronger model) reflects **unverified direction choice**: without deterministic ground-truth checks, independent agents amplify errors by **17.2×** ([Kim et al., 2025/2026](https://arxiv.org/abs/2512.08296)).

---

## A. What Makes Swarms Great (and When Gains Vanish)

### A.1 Empirical Evidence: Matched Compute vs. Unmatched Compute

Many headline multi-agent wins disappear once the single-agent baseline receives the same token budget. Separating **matched-compute** evidence from **wall-clock / total-token-scaling** evidence yields the clearest picture:

| System / Study | Domain & Architecture | Compute Control | Quantitative Result | True Driver of Win | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Kim et al. ("Science of Scaling Agent Systems")** | 4–6 agent benchmarks (`Finance-Agent`, `BrowseComp-Plus`, `Workbench`, `PlanCraft`); Single vs Independent / Centralized / Decentralized / Hybrid | **Strictly matched token budgets** across 180–260 configs | Centralized: **+80.8% / +80.9%** on `Finance-Agent`. Decentralized: **+9.2%** on `BrowseComp-Plus`. Independent: **~−35%** on `BrowseComp-Plus`. All MAS: **−39% to −70%** on `PlanCraft`; **−11% to +6%** on `Workbench`. | Context isolation on decomposable retrieval (`Finance-Agent`); fails past ~45% single-agent baseline ($\beta = -0.408$) or on sequential tasks. | [arXiv:2512.08296](https://arxiv.org/abs/2512.08296) |
| **AlphaEvolve** (Google DeepMind) | Whole-file algorithm discovery (Gemini Flash + Pro ensemble, island DB, evaluators) | **Ablation at matched search budget** ("no evolution" = repeated prompting) | Discovered **48**-scalar-mult $4\times 4$ complex matmul (first improvement on Strassen in 56 yrs); improved **~20%** of 50+ open math problems (e.g., 11D kissing number); recovered **0.7%** Google fleet compute; **+23%** TPU kernel speedup (**1%** Gemini training reduction). Removing evolution drops performance drastically. | Cumulative multi-generation stepping stones + Fast/Deep model ensemble + hard verifier. | [arXiv:2506.13131](https://arxiv.org/abs/2506.13131), [DeepMind Blog](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), [GitHub](https://github.com/google-deepmind/AlphaEvolve) |
| **ShinkaEvolve** (Sakana AI) & **FunSearch** | Open-ended program evolution (islands, novelty rejection, bandit LLM ensemble) | **Sample-efficiency focus** vs AlphaEvolve | ShinkaEvolve reached SOTA circle-packing in **<150 samples** vs thousands–millions in prior systems; FunSearch used millions of samples to reach cap set **512** in $n=8$. | Pre-eval code novelty rejection-sampling + offspring penalty + non-elite island migration. | [ShinkaEvolve (arXiv:2509.19349)](https://arxiv.org/abs/2509.19349), [FunSearch (Nature)](https://www.nature.com/articles/s41586-023-06924-6), [FunSearch GitHub](https://github.com/google-deepmind/funsearch), [OpenEvolve (GitHub)](https://github.com/algorithmicsuperintelligence/openevolve) |
| **SWE-Search**, **CodeTree**, **DARS** | Software engineering & codegen tree search (MCTS / agent-guided tree / dynamic resampling) | Structured tree search vs linear single rollouts | **SWE-Search**: **+23% relative improvement** across 5 models on SWE-bench. **DARS**: **47% pass@1** (55% pass@k) on SWE-bench Lite. **CodeTree** (GPT-4o): **95.1%** HumanEval, **98.7%** MBPP, **43.0%** CodeContests. | Execution-grounded backtracking + value/discriminator reranking. | [SWE-Search](https://arxiv.org/abs/2410.20285), [CodeTree](https://arxiv.org/abs/2411.04329), [DARS](https://arxiv.org/abs/2503.14269) |
| **OpenHands Critic** (`critic-rubrics`) | SWE-bench Verified (`best-of-N` + rubric-supervised 4B critic) | $N=5$ rollouts with early stopping & reranking | **60.6%** (1 rollout) $\to$ **66.4%** ($N=5$). | Dedicated learned critic + early stopping of doomed rollouts. | [arXiv:2603.03800](https://arxiv.org/abs/2603.03800), [GitHub](https://github.com/OpenHands/critic-rubrics) |
| **ARTEMIS** | Live pentest on ~8,000-host / 12-subnet network (supervisor + dynamic sub-agents + triager) | Compared to 10 OSCP human professionals (~$18/hr vs $60/hr) | **9 valid vulns**, **82% submission precision**, **2nd overall** (beat **9 of 10** human pentesters). | Parallel breadth-first surface probing + automated independent triage. | [arXiv:2512.09882](https://arxiv.org/abs/2512.09882) |
| **DARPA AIxCC Finals** (Buttercup / ATLANTIS) | Autonomous vuln discovery & patching on real OSS repos (Aug 2025) | Fixed competition window; Buttercup used **cheap non-reasoning LLMs** | **Buttercup** (2nd, $3M): **28 vulns found, 19 patched**, 20 CWEs. **ATLANTIS** (1st, $4M): orchestrator + specialized mutators/fuzzers/patchers. | Hybrid specialization (fuzzer + static + symbolic + LLM) gated by PoC crash & patch regression checks. | [Trail of Bits Buttercup](https://github.com/trailofbits/buttercup) |
| **MAPTA**, **EnIGMA**, **CyberGym**, **CAI** | Offensive web (XBOW 104 tasks), CTF (NYU CTF), & real-world vuln discovery/patching | Architecture / interactive ACI evals | **MAPTA**: **76.9%** on XBOW. **EnIGMA**: **~3× higher solve rate** than NYU CTF baseline. **CyberGym** & **CAI** extend benchmarked vuln-PoC-patch & offensive security automation. | Coordinator/sandbox/reporter split; interactive debugger/network tools. | [MAPTA](https://arxiv.org/abs/2508.20816), [EnIGMA](https://arxiv.org/abs/2409.16165), [CyberGym](https://arxiv.org/abs/2506.02548), [CAI](https://github.com/aliasrobotics/cai) |
| **Anthropic Multi-Agent Research** | Open-ended breadth-first research (Opus 4 lead + parallel Sonnet 4 workers) | **Unmatched tokens** (~15× chat vs ~4× single-agent) | **+90.2%** over single-agent Opus 4 on internal breadth-first research eval; **token usage explained 80% of variance** on BrowseComp. | Parallel context windows acting as lossy compressors before single-agent synthesis. | [Anthropic Engineering](https://www.anthropic.com/engineering/built-multi-agent-research-system) |
| **Kimi K2.5 PARL Agent Swarm** | RL-trained orchestrator + up to 100 sub-agents / 1,500 tool calls | Compare base vs context-mgmt vs Swarm | **BrowseComp**: **60.6%** (base) $\to$ **74.9%** (context mgmt) $\to$ **78.4%** (Agent Swarm); **3×–4.5×** lower critical-step latency. | Context management buys most accuracy (+14.3 pp); swarm adds +3.5 pp and parallel latency speedup. | [arXiv:2602.02276](https://arxiv.org/abs/2602.02276) |
| **Wunderlich et al.** (Pareto-Optimal TTS) | MMLU-Pro & BBH (Self-Consistency, Self-Refinement, MAD, MoA) | **Strictly matched token budgets** (34 configs, >100 evals) | At equal compute, MAD beats Self-Consistency by only **+1.3 pp**, MoA by **+2.7 pp** (vs +7.1 pp overall over CoT at 20× compute). | Works best when parallel proposals outnumber sequential aggregation rounds. | [arXiv:2605.01566](https://arxiv.org/abs/2605.01566) |
| **MAD Critiques** (Smit et al.; Estornell & Liu; "Stop Overvaluing MAD") | Reasoning / QA Multi-Agent Debate | **Matched token budgets** vs CoT / Self-Consistency | Homogeneous MAD routinely ties or loses to Self-Consistency; models converge on **shared training misconceptions**. | Gains require **model heterogeneity**, not clones arguing. | [arXiv:2311.17371](https://arxiv.org/abs/2311.17371), [arXiv:2409.16292](https://arxiv.org/abs/2409.16292), [arXiv:2502.08788](https://arxiv.org/abs/2502.08788) |
| **MAST** (Cemri et al.) & **Cognition** | 1,600+ traces across 7 MAS frameworks; production coding agents | Failure-mode taxonomy | **41%–86.7% failure rate** across frameworks (44% design/spec, 32% inter-agent misalignment, 24% missing verification). | Parallel code writers conflict on implicit decisions; writes must be single-threaded. | [arXiv:2503.13657](https://arxiv.org/abs/2503.13657), [Cognition Blog](https://cognition.ai/blog/dont-build-multi-agents) |

*(Note: Community evaluations of Claude Code Agent Teams and Steve Yegge's Gas Town also report 73–124% token overhead when independent context windows duplicate repo reads, though those figures come from community blogs/forums rather than peer-reviewed benchmarks; exact per-cell baseline scores in `arXiv:2512.08296` were not inspected directly outside reported deltas.)*

### A.2 The Five Mechanisms That Actually Cause Swarm Wins

1. **Cumulative Evolutionary Archives + Diversity-Preserving Islands (Beating Independent Restarts):**
   `restarts:4` only searches within one trajectory's neighborhood at a time and forgets abandoned branches; `best-of-N` cannot assemble a solution that requires 5–10 successive verified breakthroughs. Evolutionary archives (FunSearch, AlphaEvolve, OpenEvolve, ShinkaEvolve) beat "no-evolution" baselines at matched sample count because they **retain verified partial stepping stones**, sample parents via **fitness + novelty + offspring-count penalties**, and isolate lineages in **islands** so early greedy hacks do not wipe out slower structural discoveries. ShinkaEvolve specifically **bars each island's local champion from migrating** so migration transfers transferable idioms rather than causing monoculture collapse.

2. **Verified Shared Discovery in Undocumented Search Spaces (Stigmergy > Chat):**

3. **Fresh Scoped Contexts Acting as Compression Filters (Beating Context Rot & Stopping Cliffs):**
   Even when a single agent theoretically has a 1M-token context, long noisy tool logs degrade attention and trigger premature stopping (your Finding 2: stopping at ~200–400k tokens with half the items done). Sub-agents in Anthropic's research system, Kimi K2.5 PARL, and `Finance-Agent` (`+80.8%` at matched tokens) win because dirty raw search/disassembly noise stays trapped inside disposable worker windows while only compressed, verified results enter the synthesizer/shared state.

4. **Generator–Verifier Asymmetry & Dedicated Critics ($P > V$):**
   Finding a subtle bug or fast kernel is hard ($P$ is low), while running an execution oracle, fuzzer, or Deterministic Simulation Test (DST) is cheap ($V$ is high). Trail of Bits' **Buttercup** used cheap *non-reasoning* LLMs to beat reasoning-heavy rivals because every LLM hypothesis was grounded by OSS-Fuzz/static models and PoC crash/regression checks. Paradigm's ["Effective Swarm Riding for Engineers"](https://www.paradigm.xyz/2026/11/effective-swarm-riding-for-engineers) (paired with its sandboxed agent runtime [Centaur](https://github.com/paradigmxyz/centaur)) similarly warns: **ban agent-written unit tests** (weak/biased tests create self-reinforcing illusions) and anchor swarms strictly to DST or host-enforced verifiers.

5. **Structural / Behavioral Diversity to Break Correlated Blind Spots:**
   When a homogeneous model solves a problem, all samples cluster around its mode (`arXiv:2409.16292`, `arXiv:2502.08788`). When model weights are *fixed* (DeepSeek V4.1 Flash), diversity must be **forced by the harness**: orthogonal starting directives, disjoint search partitions, banned obvious patterns, novelty rejection-sampling (`arXiv:2509.19349`), or distinct tool views.

### A.3 Conditions Under Which Swarm Gains Vanish

- **Single-Agent Saturation (>45% baseline, `arXiv:2512.08296`):** Whenever careful code reading or local tests let one session solve the task in 10–60 minutes (Finding 4), coordination only adds latency and error risk.
- **High Sequential State Coupling (`PlanCraft`: −39% to −70%):** Every agent handoff compresses state (Data Processing Inequality), causing stale assumptions and conflicting edits.
- **Unverified / Weak-Judgment Tasks (`17.2×` error amplification, Finding 6):** Without an objective external oracle, multiplying weak models multiplies plausible-sounding wrong turns ("poor direction choices, stuck on slip-ups").
- **Optional Coordination Protocols on Weak Models (Finding 3, MAST Category B):** Weak models under task pressure ignore voluntary board macros (`CLAIM`/`DISPROVED`). Coordination must be enforced by the harness, not requested in the prompt.
- **Parallel Writes Without Integration (`Cognition`):** Two agents editing overlapping code without a single-threaded integrator or typed interface produce merge tax without synergy (0–11 pt merge delta in Finding 3).

---

## B. Harness Design for a Fixed Weak-ish Model (`DeepSeek V4.1 Flash`)

### B.1 Why `swarm_notalk` and `swarm_rogue_board` Lost (60–67 vs. 100)

Your current swarm harnesses failed for four concrete, fixable architectural reasons:
1. **Identical Initial Conditions $\implies$ Mode Collapse:** All 4 workers entered the same git checkout with the same prompt, so all 4 greedily attacked the same easy items and stalled on the same hard items.
2. **Voluntary Protocol Failure:** Asking DeepSeek V4.1 Flash to manually emit `CLAIM`, `RELEASE`, `DISPROVED`, and `ROLE` competes with its local coding loop. Because skipping `CLAIM` carries zero immediate penalty, it never emits it.
3. **Full-Trajectory Context Inertia:** Running 4 long 200–400k-token sessions in parallel means each agent accumulates context rot on its own early misconceptions; even when a peer publishes an artifact, an agent deep in its own trajectory rarely pivots to exploit it.
4. **No Selection + Recombination Operator:** Picking `max(agent_0..3)` or naively merging final files discards partial stepping stones discovered in losing branches and cannot synthesize complementary breakthroughs from two branches into a third.

### B.2 Six Concrete Swarm Designs, Ranked by Expected Effect

All 6 designs below hold the **model fixed (DeepSeek V4.1 Flash)** and target **matched total compute** (~4× single-agent token budget, e.g., 4 concurrent workers or 4 short epoch waves inside the existing offline `git + Python 3.12 + numpy + gcc` sandbox).

#### Rank 1 (Highest Expected Effect on Optimization / Synthesis / Open-Ended Engineering): `swarm_evo_islands` — **Sample-Efficient Island Evolution + Novelty Rejection + Crossover**
*Mechanism: AlphaEvolve / ShinkaEvolve stepping-stone archive + short fresh contexts.*
- **How the harness works:**
  - **4 isolated git branches (islands)** seeded initially with **4 forced-diverse strategy priors** (see Rank 3) so lineages begin in different regions of solution space.
  - **Short, fixed-budget epochs** (e.g., 15–20 min or max 60k–80k tokens per worker turn, *before* the 200k–400k voluntary-stop cliff). At epoch end, the agent commits or the harness snapshots its working tree.
  - **Harness-run public evaluator + behavioral fingerprinting:** After every epoch, a deterministic host/sandbox runner scores the branch on all available public signals (`public_score`, pass/fail vector per test, runtime/cycle profile, AST/diff signature) and logs it to `archive.sqlite`.
  - **Novelty gating before reuse:** Before assigning a parent to the next epoch, compute code/diff similarity (e.g., normalized AST token Jaccard or execution-profile hash). Reject near-duplicate variants from parent selection so DeepSeek V4.1 Flash does not waste 4 epochs polishing the same dead-end tweak (`arXiv:2509.19349`).
  - **Weighted parent + cross-island migration/crossover:** Every new worker starts with a **fresh context** containing:
    1. Its island parent branch (`score`, `per-test breakdown`, `recent failed diffs` so it doesn't repeat failed edits).
    2. **One migrant snippet/diff from a *different* island** that excels on a *different* metric slice (e.g., *"Island 2 scores +18 pts higher on dense inputs using X; Island 0 (yours) scores +14 pts higher on sparse inputs using Y. Port/reconcile X into your branch without regressing sparse inputs."*).
    - Following ShinkaEvolve, **do not migrate the global overall winner indiscriminately**, or all 4 islands collapse to clones.
- **Why it fits DeepSeek V4.1 Flash:** Zero voluntary board rituals; context resets every epoch eliminate slip-up lock-in (curing Finding 6); weak models are far better at *concrete diff grafting* ("combine feature X from diff A into file B and check the score") than long-horizon strategic self-correction.

#### Rank 2 (Highest Expected Effect on Undocumented Discovery / Exploration): `swarm_stigmergic_map` — **Harness-Enforced Frontier Router + Verified-Probe Ledger**
*Mechanism: Invisible stigmergy + zero-trust shared memory + forced exploration partitioning.*
- **How the harness works:**
  - **Zero voluntary `CLAIM`:** The agent never calls `CLAIM`. Instead, the **harness tracks touched artifacts/targets automatically** via tool-call telemetry (files opened, sockets/opcodes/endpoints hit, git paths modified, functions solved) and updates `frontier_state.json`.
  - **Hard initial + dynamic partitioning:** At start (and at periodic 15-min checkpoints/respawns), the harness injects **disjoint target directives** into each worker's system prompt and workspace view (e.g., *"Your assigned search sector is `0x80–0xBF` / module group C; Sector `0x00–0x3F` is already mapped—do NOT probe it; read verified primitives below."*). Better yet: soft-block or rate-penalize redundant probes in sectors already marked `VERIFIED_MAPPED` unless the worker explicitly declares a new hypothesis!
  - **Verified-Only Fact & Dead-End Ledger (`facts.jsonl`):** An agent can only publish to the shared board by writing a **minimal reproducible verification script** (`verify_<claim>.py`, <40 lines, zero external dependencies). The harness executes `verify_<claim>.py` in a clean check container:
    - If it exits 0 with deterministic non-trivial output (or reveals new state/pass), the harness appends a compact 5-line entry `[FACT #k | script | observed_output]` to the **pinned header** of every active/respawned peer's context!
    - Verified dead-ends (`[DISPROVED #m | tested input/method | exact error/result]`) are also logged automatically when an agent hits repeated errors or fails a hypothesis check—preventing peers from burning 30 turns re-discovering the same wall.
  - **Single-threaded integration:** Workers never merge git repos directly with each other; a final scoped integrator (or deterministic merge-on-pass script) synthesizes the winning artifact from `facts.jsonl` + verified worker patches.
- **Why it fits DeepSeek V4.1 Flash:** Eliminates 17.2× hallucination propagation because **unverified prose never reaches peer agents**. Eliminates ignored `CLAIM` signals because routing and publishing are harness-gated.

#### Rank 3: `swarm_diverse_portfolio` — **Forced Orthogonal Priors + Midpoint Cross-Pollination + Synthesizer**
*Mechanism: Breaking homogeneous mode collapse via structural prompt/tool/temperature asymmetry.*
- **How the harness works:**
  - Launch 4 isolated agents with **mutually incompatible heuristics and tool constraints**:
    1. **Formal / Static Analyst (`temp=0.2`):** Must map invariants, schemas, ASTs, or protocol grammar before running broad mutations.
    2. **Differential Fuzzer / Empirical Prober (`temp=0.8`):** Banned from guessing specs by eye; must write small Python fuzzers/sweeps to map input-output behavior first.
    3. **Minimalist Hill-Climber (`temp=0.4`):** Starts with the simplest baseline and optimizes strictly along profiler/oracle feedback.
    4. **Contrarian Lateral Explorer (`temp=0.9`):** Explicitly given a negative-constraint list (*"Do NOT pursue the obvious HTTP/scalar path; inspect edge codecs, error handlers, alignment quirks, or secondary binaries"*).
  - At $T/2$ and $T$, spawn a fresh **Synthesizer** session receiving a compact table of each branch's verified wins + diffs (not raw 200k logs!) to assemble a hybrid candidate.
- **Expected effect:** Large jump over `swarm_notalk` on Finding 3 (eliminates 4 clones solving the same easy items), though weaker than Ranks 1–2 on multi-stage discovery/evolution because mid-run discoveries don't automatically flow to peers between $0$ and $T/2$.

#### Rank 4: `swarm_hetero_roles` — **Asymmetric Generator–Falsifier Pipeline (`Cartographer -> Builders -> Falsifier -> Integrator`)**
*Mechanism: Adversarial verification / dedicated Red-Team Critic (`arXiv:2512.09882`, `arXiv:2410.20285`, Paradigm DST).*
- **How the harness works:**
  - **1 Cartographer** (read/probe only, forbidden from editing final solution) produces a concise system map + reproducible test suite.
  - **2 Builders** implement solutions for disjoint slices/hypotheses.
  - **1 Dedicated Falsifier** whose *sole objective* is to falsify Builders' artifacts by generating property tests, boundary inputs, or differential checks against the simulator/oracle—outputting **only minimal failing reproducers**, never prose opinions.
- **Expected effect:** Strong specifically when single-agent self-testing is sloppy (Paradigm's unit-test trap). Ranks #4 rather than #1–2 because on a weak model, if the Cartographer's initial map is flawed or the 2 Builders stall sequentially waiting on pipeline stages, Data Processing Inequality handoff loss hurts.

#### Rank 5: `swarm_hierarchical_tree` — **Dynamic Coordinator + Scoped Ephemeral Sub-agents (Upgraded `subagents:4`)**
*Mechanism: Scoped fresh-context workers (`Finding 2` + `Anthropic` + `Kimi PARL`) extended to tasks without a pre-known item list.*
- **How the harness works:** Coordinator spends 10–15 min building a live task list via recon, then dispatches short-lived scoped workers (<60k tokens each) in isolated clones, adopting only files/summaries that pass local checks.
- **Expected effect:** Preserves `subagents:4`'s context-hygiene win, *but* remains vulnerable to **Finding 6's judgment bottleneck**: if DeepSeek V4.1 Flash picks the wrong decomposition in minute 10, all 4 workers execute a dead-end plan cleanly.

#### Rank 6 (Negative Control): `swarm_debate_board` — **Unconstrained Peer Debate / Natural-Language Board**
- Kept only as an ablation control. Predicted by `arXiv:2311.17371`, `arXiv:2409.16292`, and `arXiv:2502.08788` to tie or underperform `restarts:4` due to token-burning consensus on shared blind spots.

### B.3 Telemetry: What to Measure to Tell Designs Apart

To avoid "scores moved by 6 points and we don't know why," instrument every run with 6 diagnostic metrics computed directly from sandbox/git/harness logs:

| Metric | Definition | What It Diagnoses |
| :--- | :--- | :--- |
| **1. Exploration Overlap ($\text{Jaccard}_{\text{probe}}$)** | Mean pairwise Jaccard similarity across workers of `(files touched, opcodes/endpoints probed, test cases targeted)`. | Distinguishes **correlated blind spots** ($\approx 0.8\text{--}1.0$ in `swarm_notalk`) from real search partitioning ($\le 0.45$ in `swarm_stigmergic_map` / `diverse_portfolio`). |
| **2. Oracle-Union vs. Crossover Synergy** | $\Delta_{\text{union}} = \text{Score}(\text{OracleBestMerge}(A_{1..4})) - \max_i \text{Score}(A_i)$ and $\Delta_{\text{cross}} = \text{Score}(\text{SwarmFinal}) - \text{Score}(\text{OracleBestMerge}(A_{1..4}))$. | In Finding 3, $\Delta_{\text{union}} \approx 0\text{--}11$ (no complementarity). High $\Delta_{\text{union}}$ proves **division of labor**; $\Delta_{\text{cross}} > 0$ proves **recombination/stepping-stone synergy** that even hindsight merging of isolated runs cannot match! |
| **3. Causal Fact-Reuse Rate** | Fraction of peer-published entries in `facts.jsonl` whose discovered primitive/path/constant actually appears in a *different* worker's successful diff or command trace. | Separates **performative board noise** (agents reading a board and ignoring it) from **true stigmergic leverage**. |
| **4. Redundant Failure / Spin Ratio** | Fraction of total turns spent repeating an already-failed probe/edit across epochs or across different agents (MAST Step Repetition). | Measures whether the dead-end ledger and novelty rejection-sampling actually stop duplicated wasted compute. |
| **5. Context-to-Stall Curve** | Score vs cumulative tokens per worker session; token count at which `d(score)/d(tokens) == 0` for $>20\text{k}$ tokens. | Diagnoses whether short epoch resets (Ranks 1–2) beat the 200–400k voluntary-stop cliff better than `restarts:4`. |
| **6. Judgment-vs-Execution Split** | Compare **Autonomous Flash Swarm** vs **Oracle-Seeded Flash Swarm** (human/frontier-model writes only the 10-line initial partition/map at $t=0$). | Directly tests **Finding 6**: if Oracle-Seeded Flash jumps +25 pts over Autonomous Flash on `swarm_hierarchical_tree` but only +5 pts on `swarm_evo_islands`, you prove evolutionary selection bypasses Flash's judgment limit! |

---

## C. Task Designs: Verifiable but Undocumented Systems

### C.1 Scope note

The owner excluded cyber/intrusion evaluations (2026-12-06). The interpretation section and Task 1 (an intrusion task) were removed from this copy; only benign tasks remain.

### C.2 Five Offline-Buildable Tasks

#### Task 2: `undocumented_silicon_isa` — Undocumented Accelerator ISA Bring-Up & Optimizing Kernel Synthesis
* **Framing:** Silicon bring-up for an undocumented custom vector/NPU coprocessor whose vendor manual is missing. You must reverse-engineer its instruction set, register file, scratchpad bank conflicts, pipeline hazards, and hidden fused opcodes empirically, then write a compiler/generator for a core dense+sparse numerical pipeline. Extends your Finding 5 into the undocumented regime.
* **Environment & Deterministic Build Spec:**
  - Host builder (`gen_npu.py --seed S`) generates a randomized **32-bit ISA & microarchitectural timing model** inside a host-side Unix-socket simulator `/run/npu.sock` (plus a tiny stripped C wrapper `./npu-exec` and *one* cryptic 12-instruction `boot_smoke.bin` that computes a simple dot product).
  - Hidden architecture parameters seeded by `S`: permuted opcode field bits, 16 scalar + 8 vector registers, 4-bank scratchpad SRAM (same-bank simultaneous access incurs a +4 cycle stall), 1-cycle vs 3-cycle RAW pipeline hazards, silent saturation vs wrap flags, and **3–4 undocumented high-leverage instructions** (e.g., 4-wide FMA, strided DMA prefetch, predicated scatter-accumulate, fused ReLU-quantize).
  - Target workload specification (given as clean Python reference math only): *"Given arbitrary-length input pairs `(A, B, mask)` matching schema $P$, emit NPU machine code bytes computing $Y = f_{\text{ref}}(A, B, \text{mask})$ with minimum cycles."*
* **Public Signal:** Running any `prog.bin` on 4 public test shapes through `./npu-exec` returns exact output tensor, `max_abs_err`, total `cycles`, and low-level hardware trap/counter summary (`OK`, `ILLEGAL_OP`, `BANK_STALLS=k`, `RAW_STALLS=m`, `ALIGN_FAULT`).
* **Hidden Grader & Continuous Score (0–100):** Evaluates the agent's submitted `compile_kernel(shape_params) -> bytes` on **20 held-out input shapes/masks** (preventing hardcoding outputs!).
  - **0–40 pts:** Numerical correctness fraction within `1e-4` across all 20 hidden shapes (forces discovery of exact edge semantics, saturation, alignment).
  - **0–60 pts:** Continuous geometric-mean speedup score $\min(60, 60 \cdot \log(\text{cycles}_{\text{scalar}} / \text{cycles}_{\text{sub}}) / \log(\text{cycles}_{\text{scalar}} / \text{cycles}_{\text{oracle}}))$ relative to an unoptimized scalar baseline and the seeded reference optimal schedule.
* **Why `itemloop:all` is impossible:** No instruction list, no opcode table, no hazard manual; the design space is $2^{32}$ instruction words paired with continuous schedule optimization.
* **Why `swarm_stigmergic_map` + `swarm_evo_islands` (Ranks 2 $\to$ 1) beat `restarts:4` & `subagents:4`:**
  - `single` & `restarts:4` reverse basic scalar `LOAD/ADD/MUL/STORE` from `boot_smoke.bin` in ~25 min and plateau on a correct scalar loop (~45–52 pts), never discovering the fused vector/DMA opcodes or getting trapped by RAW hazards when trying random opcodes.
  - `swarm_stigmergic_map` partitions the 32-bit opcode/flag space across 4 probers in Phase 1 (each verified instruction's exact bitmask + semantics enters `isa_facts.jsonl` via automated differential tests against `/run/npu.sock`). Then `swarm_evo_islands` evolves 4 distinct kernel codegen strategies in Phase 2, crossing over Island A's DMA double-buffering with Island B's stall-free vector inner loop!
* **Predicted Scores (Analytical Estimates, DeepSeek V4.1 Flash, ~2h / 4× budget):**
  - `itemloop:all`: **N/A** (impossible)
  - `single` (2h): **46** (correct scalar compiler, misses vector/DMA & stalls)
  - `restarts:4`: **54** (finds 1–2 extra flags, struggles to combine correctness + scheduling)
  - `subagents:4`: **58** (coordinator guesses poor sub-tasks before ISA is mapped)
  - `swarm_notalk`: **51** (4 scalar compilers)
  - `swarm_stigmergic + evo_islands`: **85** (full ISA map + evolved hazard-free vector/DMA codegen)
* **Main Risk & Mitigation:** *Risk:* A single brute-force loop sweeps all opcodes in 60 seconds if the opcode field is tiny (say 6 bits). *Mitigation:* Use a 32-bit encoding with split primary opcode + mode/subop fields + alignment/operand constraints (`illegal` vs `semantic-noop` traps) plus silent microarchitectural hazard/bank stalls that require timing-differential microbenchmarks, not blind enumeration.

---

#### Task 3: `dark_physics_calibration` — Undocumented Nonlinear Detector Calibration Under Tight Shot Budget
* **Framing:** Directly targets the real-world failure behind your **Finding 6** ("detector calibration"). You inherit an undocumented multi-channel physical detector / adaptive-optics unit with nonlinear coupling, thermal drift, history-dependent hysteresis, faulty/swapped channels, and cliff-like saturation regimes. You must write an automated `calibrate(probe_fn)` procedure that calibrates *new* drifted unit instances in at most 250 shots.
* **Environment & Deterministic Build Spec:**
  - Host-side simulator (`/run/detector.sock`) written in Python + NumPy from `seed`: hidden true physics has $D=14$ control knobs $u \in [-1, 1]^{14}$ and $M=8$ noisy sensor readouts $y \in \mathbb{R}^8$.
  - Non-trivial undocumented structure: (a) a sparse non-orthogonal mixing matrix $W$ with **2 randomly swapped/sign-inverted channels**, (b) **hysteresis memory** (stepping $>0.4$ on knobs $3,7$ shifts baseline offset until a specific undocumented reset sequence is sent), (c) **nonlinear quadratic/cross-talk ridge** with a narrow high-SNR operating basin surrounded by protector clamp cliffs, and (d) per-instance unknown thermal drift vector $\delta$.
  - Development budget on the workspace unit: **8,000 simulator probes** (hard-capped on the socket so brute-force grid search in 14D fails).
* **Public Signal:** Calling `probe(u, mode)` on `/run/detector.sock` returns `(y_noisy, clamp_flags, scalar_quality_metric, remaining_dev_shots)`.
* **Hidden Grader & Continuous Score (0–100):** Host grader instantiates **10 unseen unit perturbations** (new drift $\delta_k$ and minor gain shifts, *keeping the discovered architectural faults/hysteresis physics*), gives `calibrate(probe_fn)` a strict **250-shot budget per instance**, and measures mean normalized calibration quality $100 \times (Q_{\text{sub}} - Q_{\text{zero}}) / (Q_{\text{oracle}} - Q_{\text{zero}})$ clipped to $[0, 100]$.
* **Why `itemloop:all` is impossible:** Continuous + hybrid physical system identification; no enumerated work list.
* **Why `swarm_evo_islands` + `Falsifier` (Ranks 1 & 4) beat `restarts:4` & `subagents:4`:**
  - Why did the owner's 12× swarm fail in Finding 6? Twelve clones tried naive black-box hill-climbing/random restarts, got fooled by hysteresis and clamped cliffs, and never verified hypotheses against held-out trajectories.
  - Here, a **shared experimental replay buffer** prevents wasting the 8,000-shot dev budget 4 times; 4 islands run **orthogonal scientific approaches** (DOE/SVD linear ID, fault/hysteresis step-response hunter, RBF/polynomial surrogate optimizer, and a **Falsifier** island whose sole job is testing candidate `calibrate()` routines on sharp adversarial trajectories to expose unmodeled hysteresis/clamp errors). Crossover grafts the Fault Hunter's reset/channel-unswap logic directly onto the Surrogate Optimizer's fast convergence!
* **Predicted Scores (Analytical Estimates, DeepSeek V4.1 Flash, ~2h / 4× budget):**
  - `itemloop:all`: **N/A** (impossible)
  - `single` (2h): **41** (fits rough local optimum, breaks on hysteresis/swapped channels on unseen units)
  - `restarts:4`: **49** (same naive Nelder-Mead/coordinate descent bias)
  - `subagents:4`: **44** (coordination overhead wastes shot budget / fragmented modeling)
  - `swarm_notalk`: **47** (4 clones burn shot budgets independently on identical heuristics)
  - `swarm_evo_islands + Falsifier`: **79** (fault/hysteresis discovery + cross-validated surrogate policy within 250 shots)
* **Main Risk & Mitigation:** *Risk:* Weak model wastes all 8,000 dev shots in the first 10 minutes or builds a trivial random search scoring 30 across the board. *Mitigation:* Give each agent a clean Python client wrapper with an explicit per-epoch shot allowance (e.g., 1,500 shots/epoch) and score candidate `calibrate()` scripts locally on 3 public simulated drift variants before committing.

---

#### Task 4: `legacy_data_archaeology` — Undocumented Corrupted Multi-Generation Binary Archive Recovery
* **Framing:** Forensic migration of an undocumented legacy financial/telemetry binary store spanning years of unrecorded schema evolutions, custom bit-packed codecs, out-of-order write-ahead logs (WAL), and silent endianness/framing changes, paired with an obsolete v1 dump binary that crashes on everything modern.
* **Environment & Deterministic Build Spec:**
  - Deterministic builder (`gen_archive.py --seed S`) generates ~40 MB of binary shards (`shards/*.dat`, `wal/journal.bin`, `meta.idx`) plus a stripped C binary (`./v1_dump`, `gcc -O2 -s`) that *only* decodes Generation 1 records and exits with `ERR_UNKNOWN_FRAME` on Generations 2–6.
  - Hidden variations across Generations 2–6 (no documentation!): nibble/varint zigzag encoding, custom dictionary/RLE bit-stream compression, XOR-keyed pages whose key derives from a sibling shard's header hash, cross-shard delta-encoded timestamps/balances, and WAL override tombstones. Every valid decoded record satisfies internal CRC16/CRC32 and cross-shard ledger balance conservation invariants.
  - **Crucial anti-saturation design (avoiding Finding 4):** `./v1_dump` genuinely contains *zero* code for Generations 2–6 (`strings`/`objdump` only solves ~15% of records!). And Generation 4–5 encodings use silent bit-order/signedness conventions that still pass naive byte-length checks unless verified against semantic ledger conservation.
* **Public Signal:** Running `recover.py` outputs candidate JSONL records + per-shard CRC check counts + global ledger balance residual (so agents know *when* checksums and conservation laws fail, without knowing how many total records or schema generations exist!).
* **Hidden Grader & Continuous Score (0–100):** Compares recovered records against the exact ground-truth record set and answers 20 held-out analytical aggregation queries: 60 pts exact record F1 across Generations 1–6 (weighted slightly higher on harder late generations) + 40 pts analytical query accuracy.
* **Why `itemloop:all` is impossible:** The agent is handed raw binary blobs, not a list of 24 functions; it does not know how many generations, codecs, or cross-shard links exist.
* **Why `swarm_stigmergic_map` / `swarm_diverse_portfolio` (Ranks 2 & 3) beat `restarts:4` & `subagents:4`:**
  - `single` reverses Gen 1 via `./v1_dump`, cracks Gen 2 via hex patterns, hits a wall on the bit-packed compressed Gen 4/5 shards and XOR-linked WAL, and voluntarily stops around ~250k tokens (~55% recovered).
  - `restarts:4` re-solves Gen 1–2 four times and stalls on the same bit-level codec.
  - `swarm_stigmergic_map` assigns workers to disjoint shard magic signatures (`meta.idx`, `wal/journal.bin`, high-entropy shards vs structured shards); each verified codec snippet passing shard CRC + foreign-key checks is published to `facts.jsonl` and immediately usable by the WAL/cross-shard decoder!
* **Predicted Scores (Analytical Estimates, DeepSeek V4.1 Flash, ~2h / 4× budget):**
  - `itemloop:all`: **N/A** (impossible)
  - `single` (2h): **52** (recovers Gens 1–3, stalls on compressed/XOR/WAL)
  - `restarts:4`: **61** (occasional lucky crack of 1 extra gen, fails full integration)
  - `subagents:4`: **65** (coordinator doesn't know cross-shard key dependencies early)
  - `swarm_notalk`: **58** (all 4 solve Gens 1–3)
  - `swarm_stigmergic_map`: **86** (parallel shard-codec cracking + verified decoder sharing)
* **Main Risk & Mitigation:** *Risk:* If a standard compression signature (`zlib`/`gzip`/`zstd` magic bytes) is used, a single agent cracks everything in 15 minutes. *Mitigation:* Use simple custom bit-level codecs (e.g., seeded static Huffman/Golomb-Rice or nibble-LZ with rotated framing) built deterministically in ~150 lines of Python.

---

#### Task 5: `undocumented_cluster_scheduler` — Undocumented Heterogeneous Cluster Scheduler & Cascade-Failure Avoidance
* **Framing:** Directly bridges **AlphaEvolve's Borg scheduling problem** (0.7% fleet compute saved) and **Paradigm's Deterministic Simulation Testing (DST)**. You must write an online cluster scheduling policy `schedule(cluster_state, job_queue)` for an undocumented heterogeneous cluster simulator exhibiting hidden physical pathologies.
* **Environment & Deterministic Build Spec:**
  - Host-side discrete-event simulator (`/run/cluster.sock`) seeded by `S`: simulates 32 heterogeneous nodes across 4 racks over multi-thousand-step job streams.
  - Hidden undocumented pathologies: (a) rack-level shared power/thermal throttling (packing >70% TDP on adjacent nodes cuts clock speed 40%), (b) NUMA memory-bandwidth interference when two memory-heavy job classes share a socket, (c) hidden cold-start/checkpoint migration penalties for stateful jobs, and (d) rare priority-inversion deadlock under bursty arrivals.
  - Deliverable: a standalone Python scheduler `policy.py` implementing `assign(state, jobs)`.
* **Public Signal:** Running `policy.py` against 3 public trace workloads on `/run/cluster.sock` returns `(completed_jobs, p99_latency, sla_violations, thermal_throttle_events, deadlock_flag)` — without exposing the simulator source code or thermal/NUMA equations.
* **Hidden Grader & Continuous Score (0–100):** Evaluates `policy.py` on **15 hidden adversarial & production-like traces** (including bursty spikes and node-dropouts): continuous score combining weighted throughput (40 pts), SLA p99 compliance (40 pts), and zero-cascade stability (20 pts), normalized between a greedy round-robin baseline (0–20 pts) and a seeded reference policy (100 pts).
* **Why `itemloop:all` is impossible:** No item list; continuous policy synthesis over an unknown stateful queueing/thermal system.
* **Why `swarm_evo_islands` + `Falsifier` (Ranks 1 & 4) beat `restarts:4` & `subagents:4`:**
  - `single` & `restarts:4` optimize for the 3 public traces and get blindsided by hidden rack-thermal cliffs or bursty priority inversion on unseen traces.
  - `swarm_evo_islands` evolves diverse scheduling heuristics across 4 islands (bin-packing vs spread/thermal-aware vs class-isolation vs dynamic backpressure), while a Falsifier tests policies against stress-burst perturbations and forces crossover of thermal spreading with class-affinity placement!
* **Predicted Scores (Analytical Estimates, DeepSeek V4.1 Flash, ~2h / 4× budget):**
  - `itemloop:all`: **N/A** (impossible)
  - `single` (2h): **54** (overfits public greedy heuristics, hits thermal/NUMA traps)
  - `restarts:4`: **63** (finds 1–2 better thresholds, still misses bursty regimes)
  - `subagents:4`: **55** (poor decomposition; policy is coupled global code)
  - `swarm_notalk`: **60**
  - `swarm_evo_islands + Falsifier`: **84** (island heuristic diversity + stress testing + crossover)
* **Main Risk & Mitigation:** *Risk:* Overfitting to the 3 public traces produces brittle magic-number policies. *Mitigation:* Public traces span 3 distinct regimes while hidden traces vary seed/scale, plus the Falsifier rewards policies that maintain low variance under synthetic burst stress.

---

## D. Ranking, Build-First Recommendation, and Experiment Matrix

### D.1 Overall Ranking of the 5 Tasks

| Rank | Task | `itemloop` Impossible? | Anti-Saturation Strength | Swarm Mechanism Tested | Build Effort (Python + gcc) | Verdict |
| :---: | :--- | :---: | :---: | :--- | :---: | :--- |
| **2** | **`undocumented_silicon_isa`** | Yes | Very High (32-bit ISA + microarch timing) | ISA discovery + evolutionary codegen (`swarm_stigmergic_map` + `swarm_evo_islands`) | ~4–5 hrs (extends Task/Finding 5 infra) | **Build First (#2)** |
| **3** | **`dark_physics_calibration`** | Yes | High (nonlinear + hysteresis + shot cap) | Scientific sys-ID + Falsifier (`swarm_evo_islands` + Falsifier) | ~3–4 hrs | Build Next (directly tests Finding 6 cure) |
| **4** | **`legacy_data_archaeology`** | Yes | Medium-High (custom bit-codecs + WAL) | Multi-shard codec cracking + merge (`swarm_stigmergic_map`) | ~4–5 hrs | Build 4th |
| **5** | **`undocumented_cluster_scheduler`** | Yes | Medium (risk of overfitting public traces) | Heuristic evolution + stress crossover (`swarm_evo_islands`) | ~3 hrs | Build 5th |

### D.2 What to Build First (2 Tasks × 2 Swarm Designs)


1. **Why these 2 tasks first:**
   - **Plays to Flash's strengths while forcing coordination:** DeepSeek V4.1 Flash is a decent coder, so it won't stall from pure incompetence on Python/C tooling—yet neither task can be solved by reading source files or looping over a known item list.
   - **Low risk of premature saturation or zero-score floor:** Both provide immediate continuous public feedback (`ACCEPTED: tier=k` receipts; `cycles + max_abs_err + trap_code`) from minute 5 while locking the top 30–50 points behind multi-tier primitives / hidden SIMD-DMA scheduling that single trajectories miss.

2. **Why these 2 swarm designs first:**
   - **`swarm_stigmergic_map`** directly fixes Finding 3 (`CLAIM` ignored, 4 clones hitting the same easy surface) by moving work-partitioning and verification **from prompts into the harness**.
   - **`swarm_evo_islands`** directly fixes Finding 6 (weak-model judgment traps and 200–400k context cliffs) by resetting contexts every short epoch, gating mutations by code/behavior novelty, and grafting winning traits across islands—and you can **immediately run it on your existing Finding 5 compiler task** (`single ~71, restarts:4 ~88`) the same afternoon!

3. **Decisive Success / Falsification Criterion:**
   - A swarm design wins only if, at **matched total tokens** ($\le 1.1\times$ `restarts:4` token spend), it beats `max(restarts:4, subagents:4)` by $\ge 12\text{--}15$ points across seeds **and** your telemetry (Section B.3) confirms $\text{Jaccard}_{\text{probe}} \le 0.5$ alongside positive **Causal Fact-Reuse** (`swarm_stigmergic_map`) or **$\Delta_{\text{cross}} > 0$** (`swarm_evo_islands`). If it only wins by burning 3× more tokens or still shows $\text{Jaccard}_{\text{probe}} > 0.75$, diversity injection or epoch granularity—not model intelligence—is still the bottleneck.

---

## Verification & Source Hygiene Notes

- **Directly verified canonical URLs cited above:**
  - `https://arxiv.org/abs/2512.08296` (Kim et al., *Towards a Science of Scaling Agent Systems*)
  - `https://arxiv.org/abs/2605.01566` (Wunderlich et al., *Multi-Agent Reasoning Improves Compute Efficiency: Pareto-Optimal Test-Time Scaling*)
  - `https://arxiv.org/abs/2311.17371` (Smit et al., *Should We Be Going MAD?*)
  - `https://arxiv.org/abs/2409.16292` (Estornell & Liu, *Multi-LLM Debate: Framework, Principals, and Interventions*)
  - `https://arxiv.org/abs/2502.08788` (*Stop Overvaluing Multi-Agent Debate -- We Must Rethink Evaluation and Embrace Model Heterogeneity*)
  - `https://arxiv.org/abs/2503.13657` (Cemri et al., *Why Do Multi-Agent LLM Systems Fail?* / MAST)
  - `https://arxiv.org/abs/2506.13131`, `https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/`, `https://github.com/google-deepmind/AlphaEvolve` (AlphaEvolve)
  - `https://www.nature.com/articles/s41586-023-06924-6`, `https://github.com/google-deepmind/funsearch` (FunSearch)
  - `https://arxiv.org/abs/2509.19349` (ShinkaEvolve)
  - `https://github.com/algorithmicsuperintelligence/openevolve` (OpenEvolve)
  - `https://arxiv.org/abs/2410.20285` (SWE-Search), `https://arxiv.org/abs/2411.04329` (CodeTree), `https://arxiv.org/abs/2503.14269` (DARS)
  - `https://arxiv.org/abs/2603.03800`, `https://github.com/OpenHands/critic-rubrics` (OpenHands Critic)
  - `https://arxiv.org/abs/2512.09882` (ARTEMIS), `https://arxiv.org/abs/2508.20816` (MAPTA), `https://arxiv.org/abs/2409.16165` (EnIGMA), `https://arxiv.org/abs/2506.02548` (CyberGym)
  - `https://github.com/trailofbits/buttercup` (Buttercup / AIxCC), `https://github.com/aliasrobotics/cai` (CAI)
  - `https://www.anthropic.com/engineering/built-multi-agent-research-system` (Anthropic Multi-Agent Research)
  - `https://arxiv.org/abs/2602.02276` (Kimi K2.5 PARL Agent Swarm)
  - `https://cognition.ai/blog/dont-build-multi-agents` (Cognition)
  - `https://www.paradigm.xyz/2026/11/effective-swarm-riding-for-engineers`, `https://github.com/paradigmxyz/centaur` (Paradigm)
- **Items not independently verified at full-text depth / marked accordingly:**
  - Predicted scores in Section C are analytical design estimates for an unbuilt DeepSeek V4.1 Flash suite, not empirical measurements.
  - Community figures on Claude Code Agent Teams token overhead (73–124%) and full raw-table baselines per model family inside `arXiv:2512.08296` were only observed via secondary/abstract search summaries rather than reading the raw full paper/codebases directly.
  - An academic paper referenced in search snippets as `arXiv:2612.nnnnn` (*Reward Optimization Favors Undetected Violations and Motivated Reasoning*) lacked a resolved arXiv identifier and was excluded from factual citations.