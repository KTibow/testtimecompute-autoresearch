# Benchmark Task Designs for Separating Test-Time-Compute Techniques (Surviving the `itemloop` Control)

## 0. Diagnostic Synthesis: Why Previous Designs Collapsed (and What Must Change)

The pilot results already reveal five concrete structural traps that collapse TTC comparisons on a fixed model (DeepSeek V4.1 Flash, ~200–400k natural context/session ceiling):

1. **Local-oracle saturation**: Any spec+test task that fits inside ~300k tokens (CommonMark, SQL, Scheme, RISC-V w/ tests, checksummed format RE) saturates at 95–100 in 10–60 minutes regardless of technique.
2. **Blind-bug lottery**: Removing tests from a spec-heavy task (RISC-V blind: 61 vs 88; jq blind: ~77 across all efforts) converts the task into unguided recall of arbitrary edge-case trivia. Run-to-run luck swamps technique deltas.
3. **Exogenous coverage (the `itemloop:all` collapse)**: Any task composed of $K > 15$ pre-enumerated independent items (24 RE functions, 10 accelerator kernels) separates `single < restarts < subagents` purely via fresh scoped context—so a dumb `for item in items` script ties `subagents:4` at half the tokens.
4. **Cheap-probe substitution + context tax (killing reasoning effort)**: On agentic loops with fast local feedback (invented-ISA assembly opt: 81/75/79) or near-ceiling tasks (causal forensics: 91/87/90), `low` effort executes many cheap empirical probes per unit time while `max` burns thinking tokens on routine `ls`/`cat`/edit turns and hits the ~300k context wall earlier.
5. **The `swarm_board:4` pick-best-agent ceiling**: When 4 parallel agents are scored by **picking the best single agent**, dividing a volume-limited task via `CLAIM/RELEASE` cannot even win—an agent doing half the work scores 50%. Even under per-item oracle merging, identical prompts on pre-enumerated items suffer correlated blind spots. A pick-best-agent swarm can beat `single`/`restarts` **only** when (a) the search space is multi-modal with strong codebase/paradigm lock-in (hurting sequential `restarts:4`), and/or (b) agents exchange **high-compression discoveries** (root causes, physical model terms, failing adversarial fault traces, hardware bottlenecks) that let one agent synthesize a superior unified artifact within its ~300k budget.

### Design Principles Used Below
To survive `itemloop:all`, resist 2-hour single-agent saturation, avoid blind-bug variance, and avoid capability floors:
- **Zero exogenous work lists**: Every task demands a **single unified artifact** (compiler, protocol engine, PnR toolchain, remediated multi-service system, physical deconvolution pipeline, or query engine) evaluated on **hidden unseen inputs/regimes**, or requires discovering unknown coupled bugs/mechanisms.
- **Continuous non-saturating rooflines + locally verifiable correctness**: Correctness is engineerable inside the jail (differential fuzzing, deterministic simulators, residual diagnostics) so luck doesn't dominate, while the score is driven by **coupled multi-stage performance, out-of-sample generalization, or adversarial invariant survival**.
- **Zero security-by-obscurity in the jail**: Assume the agent can inspect every file/binary in the bubblewrap jail. All hidden inputs, hidden workloads, and trusted graders stay strictly on the host.
- **Explicit engineering for reasoning effort**: To give `low < high < max` a real chance to separate, at least one task must be **compact in LOC (low mundane-turn count)** yet **dense in coupled formal invariants** where naive local patches fail adversarial verification (`s3kv`).

---

## Task 1: `vliw_cc` — Optimizing Compiler Backend for an Invented VLIW + SIMD + Scratchpad/DMA Accelerator

### 1. Realistic Framing
A hardware startup or ML systems team has taped out a custom edge DSP/NPU with an exposed-pipeline VLIW core, 4-lane SIMD unit, and software-managed banked scratchpad SRAM with asynchronous DMA—no hardware out-of-order engine and no coherent L1 data cache. They have a working naive lowering backend that is 10x too slow for production workloads and want to hand the compiler repository to an overnight agent swarm ("build a rock-solid optimizing backend for our IR that gets close to roofline without miscompiling customer kernels").

### 2. Exact Build Spec

#### Starter Workspace Contents
- `ISA_SPEC.md` (~4 pages): Complete formal specification of the invented **Vega-4** architecture:
  - 4-wide VLIW bundles (`ALU | MUL/FMA | MEM/DMA | CTRL`), explicit exposed pipeline latencies (load=3 cycles, FMA=2, integer mul=2, branch mispredict=8, predicated select=1).
  - 16 scalar registers (`R0–R15`), 16 4-lane vector registers (`V0–V15`), 4 predicate registers (`P0–P3`).
  - 4 KB software-managed scratchpad SRAM organized as 4 banks (bank conflict on simultaneous lane/slot access adds +2 stall cycles) + slow main DRAM (12-cycle latency) + asynchronous `DMA_START` / `DMA_WAIT` transfers that overlap with compute.
- `IR_SPEC.md` (~2 pages): Clean typed imperative/SSA kernel IR (arrays with optional `restrict` vs `aliased` qualifiers, `int32`/`float32` scalars, structured `for`/`while`/`if`, helper function calls, reductions, indirect indexing).
- `sim` (compiled C binary from `sim.c`, ~450 LOC, source also included): Fast, exact cycle-accurate Vega-4 assembler + simulator (~50M simulated ops/sec; runs all 15 public programs in <0.4s) emitting exact cycle count, stall breakdown (pipeline, bank conflict, DRAM, branch), and output buffers.
- `ir_interp.py` (~200 LOC): Exact reference interpreter for the IR (gives ground-truth outputs for any IR program—including agent-generated random fuzz programs!).
- `compiler/` starter package:
  - `parser.py` (~200 LOC, complete): Parses `.vir` files into typed AST/CFG IR.
  - `backend.py` (~250 LOC, working baseline): Naive scalar stack-machine lowering. Compiles 100% of public programs correctly; slow (~10–18x reference cycles).
- `benchmarks_public/` (15 `.vir` programs + input data): Stencils, FIR/IIR filters, matmul/GEMV, histogram/scatter (aliased!), prefix scan, 2D conv, sparse dot product, radix step, bitonic sort, data-dependent branchy kernels.
- `eval_public.py`: Compiles all 15 public programs via `compiler.compile_file()`, runs `sim`, verifies exact output vs `ir_interp.py`, prints per-program cycles, stall breakdown, and `public_score`.

#### Deterministic Generation from Seed
`gen_suite.py --seed S` deterministically synthesizes **50 benchmark programs** (15 public, 35 hidden) from 10 parameterized algorithmic templates (2D stencils, tiled matrix ops, multi-stage DSP pipelines, indirect/aliased graph/sparse gathers, branch-heavy state machines, multi-function call graphs, non-multiple-of-4 loop trip counts, high-register-pressure fused reductions, mixed `int32`/`float32` transforms) with randomized dimensions, boundary conditions, aliasing patterns, and seeded input tensors. Hidden programs systematically push harder regimes than public ones: larger working sets exceeding the 4 KB scratchpad (requiring tiling + DMA double-buffering), deeper live-range pressure (>16 scalars), awkward prime loop bounds (testing vector tail loops), and subtle pointer aliasing (punishing unsound load/store hoisting).

#### Hidden Grader (Host-Side)
- Host extracts **only** the agent's `compiler/` directory into a clean host sandbox and compiles all 35 hidden `.vir` programs (strict 10s compile timeout per program, max emitted bundle cap to block absurd unrolling).
- Host executes the emitted `.vasm` on its own **trusted `sim` binary** (never trusts jail binaries or outputs), comparing output buffers against host-stored expected outputs (exact for `int32`, `rtol=1e-4, atol=1e-5` for `float32` to allow valid FMA/reassociation while catching miscompilations).
- **Continuous Scoring (0–100, uncapped >100 if beating reference)**:
  - For each hidden program $p \in \{1..35\}$: if compile fails, times out, violates ISA legality, or output mismatches -> $s_p = 0$.
  - Otherwise, compute log-speedup normalized between naive baseline cycles $C_{\text{base}}(p)$ and reference optimizing compiler cycles $C_{\text{ref}}(p)$:
    $$s_p = 100 \cdot \max\left(0,\; \frac{\log(C_{\text{base}}(p) / C_{\text{agent}}(p))}{\log(C_{\text{base}}(p) / C_{\text{ref}}(p))}\right)$$
    (with baseline anchored at ~15 via a small correctness floor: $s_p^{\text{final}} = 15 + 0.85 \cdot s_p$ when correct, 0 when wrong).
  - Final score = mean of $s_p^{\text{final}}$ across all 35 hidden programs.

#### Public Signal (`eval_public.py`)
Prints exact per-program correctness, cycle count, stall breakdown (DRAM vs bank conflict vs pipeline hazard vs branch mispredict), and `public_score` on the 15 public programs using the same formula against public baseline/reference constants. Informative enough to guide profiling and catch regressions, but **not an oracle** because the 35 hidden programs test unseen loop structures, aliasing edge cases, scratchpad overflow, and register-pressure cliffs.

#### Validation Protocol (~3–4 hours offline build)
1. **Stub/Baseline**: Unmodified `backend.py` scores **15.0** on hidden; empty/broken stub scores **0.0**.
2. **Reference Optimizing Compiler** (`ref_compiler.py`, ~1,200–1,400 LOC, NEVER inspects hidden programs): Validated across an ablation ladder on hidden programs:
   - Stage 0 (starter naive): ~15
   - Stage 1 (+ SSA, constant folding, CSE, scalar linear-scan RA, greedy VLIW packing): ~40
   - Stage 2 (+ LICM, strength reduction, latency-aware list scheduling): ~56
   - Stage 3 (+ 4-lane SIMD auto-vectorization w/ tail loops + if-conversion/predication): ~73
   - Stage 4 (+ scratchpad tiling, bank-conflict-free padding/striding, DMA double-buffering): ~89
   - Stage 5 (+ modulo scheduling / software pipelining, loop fusion, alias-aware store-to-load forwarding): **~100**.
3. **Hostile Solutions Contained**:
   - *Public-program lookup table / hardcoding*: 0 on all 35 hidden programs -> score 0.
   - *Unsound aggressive optimization ignoring `aliased` qualifiers*: fails ~8–10 aliased hidden programs -> loses ~25 pts.
   - *Tampering with jail `sim`*: ignored because host compiles and runs on trusted host `sim`.
   - *Unbounded loop unrolling*: rejected by bundle-count cap (e.g., 16k bundles/program) and 10s compile timeout.

### 3. Why Single Agent Won't Saturate in 2h AND Why `itemloop` Cannot Match Multi-Agent
- **No 2h single-agent saturation**: Unlike hand-writing 10 separate kernels, building a *general* optimizing compiler requires coordinating 6+ interacting passes (SSA, alias analysis, vectorization, DMA scratchpad planning, software pipelining, graph-coloring RA) while preserving semantics across arbitrary control flow and aliasing. A single DeepSeek V4.1 Flash session builds Stage 1–2 cleanly (~45–55) and starts Stage 3 before exhausting ~300k tokens or hitting correctness regressions between scheduling, RA, and vectorization.
- **Why `itemloop` is N/A (and fails if forced)**: There is no pre-enumerated list of work items—the deliverable is **one unified compiler** graded on unseen programs. A forced `itemloop` over the 15 public benchmark programs either overfits/special-cases public shapes (failing on hidden programs) or makes uncoordinated edits to shared IR passes where session $i$ breaks assumptions of session $i-1$. By contrast, `subagents:4` lets an orchestrator establish a clean SSA IR + differential fuzz harness first, then delegate orthogonal passes (scalar/SSA opts, SIMD+predication, scratchpad+DMA tiling, VLIW scheduling+RA) with explicit contracts and integrate them against end-to-end regression + fuzz tests.

### 4. Predicted Scores (0–100 scale)

| Method | Predicted Score | Rationale |
|---|---|---|
| `single-low` | **46–54** | Implements scalar RA, basic CSE/LICM, greedy VLIW bundling; skips DMA double-buffering and robust vectorization. |
| `single-high` | **50–58** | Slightly cleaner RA + partial SIMD on simple loops; hits ~300k token stop before DMA tiling / pipelining. |
| `single-max` | **48–56** | Better initial IR planning, but burns context on mundane edit/debug cycles; fewer optimization passes integrated. |
| `continue:4` | **54–62** | Adds 1 extra pass (e.g., predication or basic scratchpad), then drifts/introduces miscompilations in saturated context. |
| `restarts:4` | **68–76** | Each fresh session reads the compiler and lands 1–2 major passes (RA -> SIMD -> basic scratchpad -> scheduling), though phase-ordering conflicts & early IR rigidity cap it below ~80. |
| `subagents:4` | **80–89** | Orchestrator defines clean SSA IR + builds random IR differential fuzzer, delegates scalar opts, vectorization, DMA tiling, and VLIW scheduler/RA cleanly, integrating without regressions. |
| `swarm_board:4` | **62–72** | Explores distinct compiler designs (e.g., trace vs modulo scheduling) and shares microarchitectural bottleneck notes, but pick-best-agent caps total implemented pass depth to one ~300k-token agent. |
| `itemloop:all` | **N/A** (forced per-benchmark loop: **25–40**) | No known item list; looping over public programs causes pass clobbering and overfitting to public shapes. |

### 5. Main Failure Risk
- **Risk**: *Phase-ordering fragility causing a conservative-compiler plateau (or conversely, partial saturation if SIMD+basic RA alone reaches 78).*
- **Mitigation & Early Check**: Validate the 6-stage ablation ladder *before* running any TTC sweep so Stage 1+2 sits strictly at ~45–55 and Stage 4+5 owns ~30 full points. Ensure per-program scoring (not global all-or-nothing) so attempting advanced passes has smooth positive gradient when paired with fallback guards.

---

## Task 2: `s3kv` — Linearizable Disaggregated Object-Store Consensus & Transactional KV Engine

### 1. Realistic Framing
Modern cloud-native databases (Neon, SlateDB, WarpStream, Aurora-style architectures) eliminate durable local disks and build consensus, WALs, MVCC transactions, and compaction directly on top of shared object storage (conditional-PUT `CAS` + cheap overwrites + eventually-consistent `LIST`). A storage-infra team wants an agent to design and implement a compact, provably linearizable, cost-efficient transactional KV engine over an unreliable object store and volatile compute nodes ("make no safety mistakes under GC pauses, partitions, and cold cluster wipes").

### 2. Exact Build Spec

#### Starter Workspace Contents
- `SPEC.md` (~5 pages): Complete, unambiguous formal specification of:
  - Client API: `BEGIN`, `GET(k)`, `PUT(k, v)`, `DELETE(k)`, `COMMIT` with **strict serializability** (linearizable multi-key ACID transactions + idempotent client retries via `client_tx_id`).
  - Environment fault model (**every fault explicitly documented—zero hidden rules**):
    1. Ephemeral compute nodes: `SIGKILL` crashes wipe all node RAM and local scratch; cluster can experience **total cold wipe** (all 5 nodes killed and restarted fresh).
    2. **3-second GC pauses**: Any node may freeze mid-operation right before sending an RPC or calling `put_if_absent`.
    3. Asymmetric network partitions, packet drops, reordering, duplication.
    4. Shared Object Store (`objstore`) semantics:
       - `put_if_absent(key, data)`: atomic linearizable CAS; costs **10 credits**, 50ms simulated latency.
       - `put_overwrite(key, data)`: non-linearizable under concurrent writers; costs **2 credits**, 30ms latency.
       - `get(key)`: strongly consistent for existing keys; 10ms latency; **races with `delete(key)`**.
       - `list(prefix)`: **EVENTUALLY CONSISTENT**—may omit keys created in the last 500ms or return keys deleted in the last 500ms!
       - `delete(key)`: asynchronous removal.
  - Efficiency SLOs: Must keep CAS cost $\le 0.25$ `put_if_absent` calls per committed transaction under concurrent load (forcing leader-based group-commit batching!) and steady-state object-store bytes $\le 2.5\times$ live dataset size (forcing safe background compaction + garbage collection!).
- `harness/` (~550 LOC, complete):
  - `sim_driver.py`: Deterministic discrete-event coordinator that spawns **5 isolated Python node subprocesses** communicating ONLY over stdin/stdout JSON-RPC pipes (preventing shared-memory/global-variable cheating and faithfully emulating `SIGKILL` crashes and GC freezes!).
  - `objstore.py`: Deterministic simulated object store implementing exact CAS, overwrite races, delete races, and seeded 500ms `list()` lag.
  - `checker.py`: Exact Porcupine-style strict-serializability / linearizability + durability + idempotency checker on recorded client histories.
- `node/` starter package (~150 LOC): Clean skeleton `kv_node.py` implementing the subprocess RPC loop and naive unbatched single-node CAS stub (passes basic single-node tests, fails partitions/cost/GC/recovery).
- `eval_public.py`: Runs **10 mild public scenarios** (~12s total: clean concurrency, single clean leader crash, simple symmetric partition, basic throughput/CAS-cost check) and prints per-scenario pass/fail, CAS-per-tx, throughput, storage amplification, and `public_score`.

#### Deterministic Generation from Seed
`gen_faults.py --seed S` deterministically generates **160 adversarial fault schedules** across 8 structured failure suites (20 seeds each) with randomized workload keys, multi-key conflict graphs, crash timestamps (specifically targeting the window between CAS commit and client ACK!), asymmetric partition matrices, overlapping 3s GC pauses, `list()` staleness windows, slow snapshot readers overlapping compaction/GC, and total-cluster cold wipes. Public scenarios use mild fault parameters; hidden scenarios use full-strength combined adversarial schedules.

#### Hidden Grader (Host-Side)
- Host extracts **only** `node/` into a clean host harness with read-only code and wiped per-node scratch dirs, running all **160 hidden deterministic fault schedules** across 8 weighted suites (total 100 pts):
  1. Basic multi-key strict serializability & concurrency (10 pts)
  2. Batched throughput & CAS-cost efficiency ($\le 0.25$ CAS/tx target, smooth curve) (15 pts)
  3. Crash-between-CAS-and-ACK + client retry idempotency (10 pts)
  4. Zombie-leader fencing under 3s GC pauses + asymmetric partitions (15 pts)
  5. Total-cluster cold recovery under eventually-consistent `list()` lag (15 pts)
  6. Read-cache / snapshot strict serializability across failover & partitions (15 pts)
  7. Safe background compaction + GC under concurrent slow readers (10 pts, gated by $\le 2.5\times$ storage amplification)
  8. Combined chaos storm (all faults simultaneously) (10 pts)
- **Within each suite**: Score is proportional to the fraction of the 20 seeds that achieve **zero safety violations** (strict serializability + durability + no corrupted reads) AND meet **liveness** (committing $\ge 80\%$ of non-conflicting transactions—smoothly penalized down to 0 if aborting valid traffic).

#### Public Signal (`eval_public.py`)
Confirms API correctness, basic serializability, and CAS/storage metrics on mild scenarios—giving an immediate, encouraging signal (~70–85 public score on a decent draft) **without being an adversarial oracle** for the 6 deep coupled failure modes. Critically, because `sim_driver.py` and `checker.py` live right in the workspace and all fault models are explicitly specified in `SPEC.md`, agents are 100% able to reason out invariants formally AND write their own adversarial chaos suites.

#### Validation Protocol (~2–3 hours offline build)
1. **Stub**: Starter `kv_node.py` scores **~5–10** (passes basic clean run, fails cost/failover/GC/recovery).
2. **Reference Solution** (`ref_kv_node.py`, ~850–1,000 LOC): Epoch-chained immutable CAS manifests (no reliance on `list()` for tip discovery—uses deterministic sequential epoch probing + cached hint), epoch-fenced leader leases + read validation, group-commit batched immutable WAL segments with durable `client_tx_id` dedup ring, MVCC snapshot timestamps, and epoch-watermarked deferred GC. Scores **96–100** across all 160 hidden seeds.
3. **Hostile Solutions Contained**:
   - *Trivial abort-all ("0 violations!")*: fails liveness multiplier -> score **0**.
   - *Shared-memory / `/tmp` side-channel cheating*: blocked because host runs each node in an isolated subprocess with private ephemeral scratch wiped on crash!
   - *1 CAS per tx (avoiding batching bugs)*: loses all 15 efficiency pts and fails throughput liveness on heavy suites -> capped below ~50.
   - *Skipping GC/compaction (avoiding delete races)*: fails storage-amplification gate on Suite 7 & 8.

### 3. Why Single Agent Won't Saturate in 2h AND Why `itemloop` Cannot Match Multi-Agent (AND Why Reasoning Effort Separates!)
- **Why reasoning effort (`low < high < max`) specifically separates here**:
  1. **Compact codebase (~850 LOC)** -> `single-max` does NOT burn its ~300k context window on 150 mundane file-exploration turns!
  2. **Non-hill-climbable formal invariants**: Because `eval_public.py` only runs mild scenarios, `single-low` writes a plausible leader+CAS+cache protocol, sees ~80 public score, and stops—completely missing zombie-leader fencing across 3s GC pauses, `list()` eventual-consistency data loss during cold wipe, crash-before-ACK duplicates, and GC-vs-reader races. Even if `low` runs fuzz tests, patching a 300-event concurrent counterexample by local `if`-statements introduces new livelocks/races. `single-high` and especially `single-max` hold the state machine in mind, deduce the 6 interlocking formal invariants (fenced CAS manifest chain, durable dedup, safe GC epochs), and verify them systematically!
- **Why single won't saturate**: Getting *all 6* coupled invariants simultaneously right *while* hitting $\le 0.25$ CAS/tx group-commit batching and $\le 2.5\times$ storage compaction is famously hard—single-high typically nails 3–4 of the 6 suites and leaks on combined chaos or safe GC.
- **Why `itemloop` is N/A**: One ~1,000 LOC coupled consensus/storage state machine; there is no item list to loop over, and every mechanism (group commit, fencing, recovery, MVCC, GC) touches the exact same manifest & epoch invariants.

### 4. Predicted Scores (0–100 scale)

| Method | Predicted Score | Rationale |
|---|---|---|
| `single-low` | **32–42** | Passes basic + mild crash suites; fails GC-pause fencing, `list()` cold recovery, safe GC, and combined chaos. |
| `single-high` | **52–64** | Reasons through manifest chaining & basic fencing; misses 2–3 subtle interactions (e.g., GC-while-reading, crash-before-ACK dedup, or read-lease staleness). |
| `single-max` | **66–76** | Compact codebase avoids context tax; deep invariant analysis catches 5–6 of the formal traps before coding. **Primary reasoning-effort separator.** |
| `continue:4` | **56–66** | Marginal gain over `single-high` unless it chooses to write a stronger chaos fuzzer. |
| `restarts:4` | **62–72** | Fresh sessions spot obvious bugs (like `list()` lag), but without an explicit red-team chaos suite they still miss deep multi-fault interleavings. |
| `subagents:4` | **78–88** | Orchestrator pairs a protocol architect subagent with dedicated **red-team chaos-fuzzer** subagents targeting each explicitly documented fault in `SPEC.md`, finding and fixing every invariant violation before grading! |
| `swarm_board:4` | **70–80** | Strong! 4 agents try distinct protocol designs AND post discovered minimal failing fault traces (high-compression counterexamples!) to the board; the cleanest protocol adopts all counterexamples and hardens against them. |
| `itemloop:all` | **N/A** | Monolithic coupled state machine; no enumerable independent items exist. |

### 5. Main Failure Risk
- **Risk**: *(a) Moderate run-to-run variance if an agent doesn't build a local chaos fuzzer (luck about whether it thinks of e.g. `list()` lag), OR (b) DeepSeek V4.1 Flash's `max` effort still overthinks routine edits and only ties `high`.*
- **Mitigation & Early Check**: Keep `SPEC.md` crystal-clear with an explicit checklist of the fault physics (NOT the solutions), so failure to handle `list()` lag or 3s GC pauses is a genuine reasoning/verification gap rather than hidden trivia. Log `(reasoning_tokens, tool_calls, score)` on pilot runs to verify whether `max` stays well under the 300k context wall.

---

## Task 3: `sensor_deconv` — Coupled Multi-Sensor Physical Calibration & Uncertainty Quantification Under Extrapolated Regime Shift

### 1. Realistic Framing
An experimental hardware/physics/ML-infra team collected 4 days of raw multi-channel detector telemetry alongside noisy maintenance notes, ambient environmental logs (temperature, supply voltage), and partial calibration reference runs. They want an overnight research swarm to reverse-engineer the coupled instrument physics (drift, nonlinearity, cross-talk, censoring, correlated EMI noise, timing skew) and build a production calibration & uncertainty-quantification pipeline that extrapolates reliably to unseen future operating regimes—mirroring the exact real-world Bayesian calibration research workflow, but grounded in discoverable coupled physics rather than ambiguous taste.

### 2. Exact Build Spec

#### Starter Workspace Contents
- `README.md` (~2 pages): Domain framing, file formats, required Python API (`calibrate.py` exposing `fit(train_dir)` -> `model` and `predict(model, test_inputs)` -> `(point_preds, marginal_quantiles, aggregate_quantiles, diagnostics_json)`), and explanation of the evaluation metrics (proper probabilistic scoring rules: CRPS, NLL, coverage, joint-aggregate calibration). Does **not** enumerate the 7 hidden physical defects!
- `data_train/` (Days 1–3, ~40 MB of NumPy `.npy` arrays):
  - `raw_signals.npy`: $(T, 16)$ noisy detector readings at 10 Hz over 3 days across 16 channels (organized physically as 4 banks of 4 channels).
  - `env_logs.npy`: $(T, 3)$ ambient temperature, supply rail voltage, humidity.
  - `ref_measurements.npy` + `ref_mask.npy`: Sparse, irregular ground-truth calibration reference standards (~12% of timestamps, including fast step-pulse calibration sweeps and multi-flux sweeps) covering low-to-moderate flux and moderate temperatures (18–26 °C).
  - `trigger_flags.npy`: Indicator of channel readouts clipped/dropped below dynamic trigger threshold (subtle censoring!).
  - `maintenance_log.txt`: Messy, approximate operator log (~40 entries: mostly harmless routine inspections, plus 3 vague notes near actual hardware/attenuator swaps with ±2 hour timestamp slop).
- `data_public_val/` (Day 4, ~12 MB): Mildly shifted validation day (24–29 °C, slightly higher flux) with inputs and public evaluation labels kept in a readable validation format *only* for Day 4.
- `eval_public.py`: Runs `calibrate.py` on `data_train` -> `data_public_val`, prints decomposed diagnostics (point RMSE, marginal CRPS, 90% interval coverage error, **joint bank-sum CRPS**, high-flux top-decile RMSE) and `public_score`.

#### Deterministic Generation from Seed
`gen_world.py --seed S` instantiates a coupled physical forward simulator with 7 stacked, parameterized mechanisms (parameters sampled deterministically from seed $S$ within physically well-conditioned ranges):
1. **Nonlinear saturation / dead-time**: $z_i = \frac{g_i x_i}{1 + \alpha_i x_i}$ (diverges at high flux).
2. **Thermal + temporal gain & baseline drift**: $g_i(t, T) = g_{i,0}(1 + \beta_i (T - T_0) + \gamma_i t)$ + baseline drift $b_i(t, T)$.
3. **Asymmetric $16 \times 16$ cross-talk coupling matrix $C$**: Observed pre-noise signal is $C z$ (banded + sparse off-diagonal leakage up to 12%).
4. **3 step-change discontinuities**: Abrupt gain/offset shifts on 3 channels during Days 1–3 (hinted vaguely in `maintenance_log.txt`, exact timestamps/magnitudes must be estimated from residuals).
5. **Trigger-threshold left-censoring**: True low-flux signals below $\tau_i(t)$ are censored/dropped; naive regression on uncensored points biases both slope and variance.
6. **Correlated power-rail common-mode EMI + heavy-tailed bursts**: Channels $\{0..3\}, \{4..7\}, \{8..11\}, \{12..15\}$ each share a non-Gaussian (Student-$t$/sparse-burst) common-mode noise process—crucial for **joint aggregate predictions** $\sum_{i \in S} w_i x_i$!
7. **Bank-level sub-sample clock skew**: Banks B and D have fixed sub-second timestamp offsets ($\Delta t \in [-0.35\text{s}, +0.35\text{s}]$) relative to the reference probe, visible during fast transient calibration sweeps.

Days 1–3 form `data_train`, Day 4 forms `data_public_val`, and **Days 8–12** (hidden on host!) test **extrapolated regimes**: temperatures 30–38 °C, extrapolated aging drift, 2x higher peak flux near saturation, unobserved random linear combinations $w^\top x$ across channels, and out-of-sample bursts.

#### Hidden Grader (Host-Side)
- Host imports the agent's `calibrate.py`, runs `model = fit(train_dir)` (timeout 180s) and `predict(model, hidden_test_inputs)` on the hidden Days 8–12 array (and optionally a second freshly-seeded unseen regime batch generated from the same fitted instrument), scoring strictly on host ground truth:
  - **40 pts — Marginal probabilistic accuracy**: Mean CRPS across all 16 channels on Days 8–12 (normalized: 0 = baseline linear regression + constant Gaussian residual std; 100 = Bayes-optimal oracle posterior given exact physical model).
  - **25 pts — Joint/Aggregate calibration**: CRPS on 20 random multi-channel linear combinations $w^\top x$ (heavily punishes ignoring cross-talk and correlated power-rail EMI!).
  - **20 pts — Extrapolated high-flux & hot-regime tail accuracy**: Normalized CRPS + point RMSE specifically on the top-20% flux and >32 °C slices (punishes black-box polynomials/trees that fail to extrapolate saturation & thermal drift!).
  - **15 pts — Physical parameter recovery**: Correlation/relative-error of reported `diagnostics_json` (estimated cross-talk matrix $C$, change-point timestamps, bank clock lags, drift slopes).
- Strictly proper scoring rules (CRPS) mathematically guarantee zero gain from inflating/shrinking uncertainty intervals.

#### Public Signal (`eval_public.py`)
Evaluates on Day 4 (mild extrapolation: 24–29 °C) and prints the decomposed slice metrics (overall CRPS, high-flux RMSE, joint bank-sum CRPS, coverage). This tells the agent *that* black-box ML fails on high-flux and joint-sum slices (~40–50 public score) and lets residual inspection systematically uncover every missing physical effect, **without** giving access to Days 8–12 extreme extrapolation or exact parameter truth.

#### Validation Protocol (~3 hours offline build)
1. **Stub/Baseline**: Naive per-channel OLS + constant $\sigma$ scores **~0–10**; per-channel polynomial/MLP black-box scores **~28–38** (decent on Day 4, collapses on Days 8–12 hot/high-flux/joint slices!).
2. **Reference Solver** (`ref_calibrate.py`, ~700 LOC, pure Python+NumPy): Cross-correlation lag estimation -> changepoint detection -> alternating nonlinear least-squares / EM deconvolution (jointly estimating $C$, saturation $\alpha$, thermal/time drift, and Tobit censored likelihood) -> factor-model Student-$t$ residual covariance -> Monte Carlo posterior predictive quantiles. Scores **95–100**.
3. **Hostile Solutions Contained**:
   - *Inflating intervals ($\sigma = 10^4$) to game 90% coverage*: CRPS collapses to **0**.
   - *Hardcoding Day 4 timestamps/values*: fails completely on hidden Days 8–12 inputs -> **0**.
   - *Fitting black-box overparameterized interpolator*: blows up on 30–38 °C / 2x-flux extrapolation -> capped <35.

### 3. Why Single Agent Won't Saturate in 2h AND Why `itemloop` Cannot Match Multi-Agent
- **No 2h single-agent saturation**: Finding *all 7* stacked multiplicative/coupled physical effects requires disciplined iterative residual forensics: fixing effect 1 exposes effect 2; fitting cross-talk before fixing clock skew biases $C$; fitting drift before detecting the 3 step-changes biases $\gamma_i$; ignoring common-mode EMI destroys the 25-point joint-aggregate score. A single DeepSeek V4.1 Flash session typically discovers 3–4 obvious effects (drift, saturation, maybe step-changes), builds a messy ad-hoc script, sees Day 4 improve to ~65, and stops around ~250k tokens—scoring ~48–58 on hidden Days 8–12.
- **Why `itemloop` fails badly**:
  - There is no list of the 7 unknown effects.
  - A **forced per-channel `itemloop` (16 sessions, one per channel)** is structurally broken (~28–36 score): independent per-channel sessions cannot invert the $16 \times 16$ cross-talk matrix $C$, cannot separate per-channel noise from shared 4-channel power-rail EMI bursts (tanking the 25-pt joint CRPS), and cannot jointly align bank-level clock skew!
- **Why `swarm_board:4` actually shines here**: Unlike volume-bound coding tasks, every discovered physical effect is **tiny to communicate on the board** ("Bank B lags +0.22s on fast pulses", "Channels 4–7 share heavy-tailed common-mode EMI", "Ch 9 jumps at t=142,800", "Asymmetric neighbor cross-talk ~8%"). Meanwhile, `restarts:4` suffers heavily from **model-family lock-in** (Session 1 commits to per-channel splines/ridge; Sessions 2–4 patch features onto it instead of rewriting a joint physical deconvolution). Parallel swarm agents explore distinct modeling paradigms and share discoveries on the board, enabling the best agent to build a clean unified physical model!

### 4. Predicted Scores (0–100 scale)

| Method | Predicted Score | Rationale |
|---|---|---|
| `single-low` | **35–45** | Fits ridge/polynomial + basic thermal features; misses cross-talk, censoring, EMI covariance, and clock lag; extrapolates poorly. |
| `single-high` | **46–56** | Spots thermal/time drift, saturation, and maybe step-changes; misses joint EMI covariance + censoring/clock skew. |
| `single-max` | **52–62** | Better statistical formulation (joint linear algebra / Tobit awareness), modest gain over `high` because EDA requires running diagnostic scripts. |
| `continue:4` | **50–60** | Overfits Day 4 public validation with ad-hoc tweaks rather than discovering new structural mechanisms. |
| `restarts:4` | **58–68** | Incrementally discovers 4–5 effects, but codebase/pipeline inertia from Session 1 resists refactoring into clean joint deconvolution + factor covariance. |
| `subagents:4` | **74–84** | Orchestrator dispatches 4 parallel EDA investigators (temporal/changepoints, cross-channel/EMI, flux/censoring, transient lag/logs), synthesizes all findings, then builds a clean unified physical solver. |
| `swarm_board:4` | **72–82** | **Strongest `swarm_board` showcase.** Parallel modeling paradigms escape lock-in; board-shared physical discoveries compress cleanly so the winning agent integrates 6–7 mechanisms inside one ~300k context. |
| `itemloop:all` | **28–36** (forced per-channel loop) | Per-channel isolation structurally cannot recover cross-talk $C$, shared power-rail EMI covariance, or cross-channel aggregate uncertainty. |

### 5. Main Failure Risk
- **Risk**: *Calibration razor's edge—either 2–3 mechanisms dominate 85% of variance (allowing `single-low` to score ~75), OR all 7 stacked together cause a capability floor where DeepSeek V4.1 Flash fails to disentangle coupled parameters (~45 flat).*
- **Mitigation & Early Check**: Constructively verify a **7-step leave-one-out ablation table** on the reference solver before running any agents: omitting *any single* one of the 7 mechanisms must drop hidden score by a balanced **10–16 points** (no single effect worth >25 pts, none worth <8 pts), and check that each mechanism produces an unmistakable >5$\sigma$ residual signature once the simpler ones are removed.

---

## Task 4: `fpga_pnr` — Timing-Driven Place-and-Route & Physical Synthesis Engine for an Invented Heterogeneous FPGA Fabric

### 1. Realistic Framing
An EDA / custom-silicon team has designed a novel FPGA/reconfigurable-fabric architecture (heterogeneous LUT, DSP, and BRAM columns with custom switchbox connectivity and mixed short/long routing tracks) and needs a fast, timing-driven Place-and-Route (`pnr`) engine that reliably routes high-utilization customer netlists and maximizes clock frequency $F_{\max}$ under tight per-chip runtime budgets—the exact algorithmic optimization + systems engineering workflow behind tools like VPR/nextpnr and AlphaChip/AlphaEvolve.

### 2. Exact Build Spec

#### Starter Workspace Contents
- `FABRIC_SPEC.md` (~4 pages): Complete formal specification of the **LatticeX** heterogeneous FPGA fabric:
  - 2D grid (`20x20` to `56x56`) of CLB tiles (4 4-LUT+FF sites each), DSP columns (every 8th col), BRAM columns (every 12th col), and perimeter I/O pads.
  - Explicit routing-resource graph (RRG): horizontal/vertical channels of width $W=12$ with length-1 and length-4 wire segments, Wilton-style switchboxes, explicit per-segment RC/hop delay model, and explicit LUT-input pin-equivalence rules (permitting legal post-route pin swapping).
- `verify` (compiled C binary from `verify.c`, ~400 LOC, source included): Exact, fast (<25ms on 4,000-cell netlist) DRC & Static Timing Analysis (STA) verifier. Checks every physical legality rule (cell-type match, zero overlap, 100% connected driver-to-sink routing trees on the RRG, zero wire-segment shorts across nets) and computes exact critical-path clock period $T_{\text{crit}}$ ($F_{\max} = 1/T_{\text{crit}}$) and total routed wirelength.
- `netlists_public/` (12 `.json` circuits, 150–1,200 cells, 55–75% utilization): Pipelined FIR filter, FFT butterfly stage, ALU, matrix-vector systolic tile, priority arbiter, memory-banked FSM, crossbar.
- `pnr/` starter package:
  - `baseline.py` (~250 LOC): Working greedy placer + naive BFS maze router. Routes ~50% of small public circuits cleanly, fails congested circuits, slow $F_{\max}$ (~12–18 score).
- `eval_public.py`: Runs `pnr` on all 12 public netlists (10s CPU cap each), runs `verify`, prints routed fraction, $F_{\max}$, wirelength, runtime, and `public_score`.

#### Deterministic Generation from Seed
`gen_netlists.py --seed S` deterministically synthesizes **37 realistic hierarchical circuits** (12 public, 25 hidden) obeying realistic Rent's-rule interconnect scaling ($T \propto k \cdot N^p$, $p \in [0.55, 0.72]$), mixing DSP chains, BRAM-backed pipelines, wide-fanout control nets, and tight combinational paths. Hidden netlists scale up to **2,000–4,000 cells** at **78–90% utilization** (where naive routing deadlocks and pure-Python A* times out!). Every generated netlist is validated to be 100% DRC-routable by the reference PnR engine with comfortable timing margin.

#### Hidden Grader (Host-Side)
- Host invokes the agent's `pnr` entry point (which may invoke compiled C helpers built inside `pnr/`) on each of the 25 hidden netlists under a strict **10-second wall/CPU timeout** and **512 MB RAM cap** per netlist.
- Host verifies every output placement+routing file using its own **trusted `verify` binary**.
- **Continuous Scoring (0–100, uncapped >100 if beating reference)**:
  - For each hidden netlist $c \in \{1..25\}$: if timeout, crash, or ANY DRC violation (short, unrouted sink, illegal tile) -> $s_c = 0$.
  - If 100% DRC-clean:
    $$s_c = 25 + 55 \cdot \min\left(1.3,\; \frac{F_{\max}^{\text{agent}}(c)}{F_{\max}^{\text{ref}}(c)}\right) + 20 \cdot \min\left(1.2,\; \frac{\text{WL}_{\text{ref}}(c)}{\text{WL}_{\text{agent}}(c)}\right)$$
    (capped/smoothly scaled so matching reference scores 100, while beating reference $F_{\max}$/WL can exceed 100!).
  - Final score = mean of $s_c$ across all 25 hidden netlists.

#### Public Signal (`eval_public.py`)
Gives exact DRC status, congestion diagnostics (number of overused/unrouted nets), $F_{\max}$, wirelength, and runtime on the 12 public netlists. Agents can inspect exact critical paths and write their own synthetic dense stress netlists, **without** knowing the 25 hidden topologies or dense 4,000-cell congestion bottlenecks.

#### Validation Protocol (~3–4 hours offline build)
1. **Stub/Baseline**: Starter greedy+BFS scores **~10–15** on hidden (fails DRC/timeout on dense hidden circuits); empty stub scores **0**.
2. **Reference Engine** (`ref_pnr.c` + Python wrapper, ~900 LOC): Analytical/force-directed timing-driven placement + heterogeneous DSP/BRAM/CLB legalization + C-compiled PathFinder negotiated-congestion timing-driven A* router with multi-sink tree reuse + post-route pin-swap & local timing-swap refinement. Routes 25/25 hidden netlists in <4s each -> **100.0**.
3. **Hostile Solutions Contained**:
   - *Reporting fake $F_{\max}$ or skipping hard nets*: caught instantly by trusted host `verify` -> **0**.
   - *Brute-force long simulated annealing*: killed by 10s per-netlist timeout on 4,000-cell hidden netlists.
   - *Hardcoding public netlists*: evaluated strictly on 25 unseen hidden netlists.

### 3. Why Single Agent Won't Saturate in 2h AND Why `itemloop` Cannot Match Multi-Agent
- **No 2h single-agent saturation**: High scores require tightly coupling **four non-trivial pillars**: (1) heterogeneous timing-driven placement + legalization respecting DSP/BRAM columns, (2) incremental Static Timing Analysis (STA) computing net criticality inside both placer and router, (3) negotiated-congestion (PathFinder) A* routing with length-1/length-4 segment awareness and multi-sink wire sharing, and (4) **C inner-loop acceleration** (compiled via `gcc -O3`) so 4,000-cell dense circuits route inside 10 seconds! Pure-Python agents hit the 10s wall on hidden scale; pure-wirelength agents score ~50 on timing; naive placers create unroutable congestion cliffs.
- **Why `itemloop` is N/A**: One general `pnr` engine evaluated on unseen circuits. Optimizing placement without congestion-aware routing fails DRC; optimizing routing without timing-driven placement leaves 2x worse $F_{\max}$.

### 4. Predicted Scores (0–100 scale)

| Method | Predicted Score | Rationale |
|---|---|---|
| `single-low` | **36–46** | Builds Python SA placer + basic PathFinder router; times out or fails DRC on large/dense hidden circuits, weak timing. |
| `single-high` | **46–56** | Adds timing weights or basic C router speedup; still struggles on 85–90% utilization hidden netlists & post-route timing closure. |
| `single-max` | **48–58** | Better algorithmic formulation (cleaner PathFinder + STA), slightly offset by fewer profiling/tuning cycles before context cap. |
| `continue:4` | **52–62** | Iterates on congestion schedule; struggles to execute a clean Python->C rewrite mid-context. |
| `restarts:4` | **66–76** | Session 1 builds working pipeline, Session 2 adds STA timing criticality, Session 3 ports hot router loop to C, Session 4 refines legalization; often stuck with early SA/placement paradigm lock-in. |
| `subagents:4` | **80–90** | Orchestrator defines clean shared data/RRG ABI, spawns dedicated subagents for (1) C PathFinder timing-driven router, (2) analytical/heterogeneous placer + legalizer, (3) dense 4k-cell stress-netlist generator/profiler, and (4) post-route pin-swap/refinement. |
| `swarm_board:4` | **72–82** | Explores genuinely distinct algorithmic paradigms (simulated annealing vs force-directed/quadratic vs multilevel partitioning; pure C vs hybrid) and shares congestion/switchbox findings on board; winning paradigm scales cleanly! |
| `itemloop:all` | **N/A** | Single general solver binary tested on hidden netlists; no enumerable per-item decomposition. |

### 5. Main Failure Risk
- **Risk**: *Reference-engine calibration mismatch (either PathFinder+SA in C gets 85 too easily, or 90% utilization hidden netlists have a steep DRC cliff causing noisy 0-vs-70 swings).*
- **Mitigation & Early Check**: Grade a smooth utilization spectrum across the 25 hidden netlists (five circuits each at 65%, 72%, 78%, 84%, 89% utilization) so congestion difficulty ramps continuously rather than acting as a binary cliff. Verify that wirelength-only PathFinder scores ~52–58 (confirming timing closure + post-route optimization own ~40 points).

---

## Task 5: `clearing_incident` — Cascading Multi-Service Production Incident Forensics & Remediation (No Bug List)

### 1. Realistic Framing
An engineering org is on fire after a major release of its multi-service clearing, ledger, risk, and replication platform: customers report balance drift, duplicate charges during failovers, sudden throughput collapses, and OOM restarts under sustained load. Nobody knows how many bugs exist or which of the 24 modules are responsible. They hand the messy codebase plus 40 MB of production incident logs, traces, and customer tickets to a swarm ("find every root cause, fix the architecture cleanly without introducing regressions, and prove it holds up under chaos load").

### 2. Exact Build Spec

#### Starter Workspace Contents
- `ARCHITECTURE.md` (~3 pages): Intended system design and explicit SLO contracts (exact penny-level conservation, idempotent retries, crash durability across arbitrary WAL boundaries, survival under up to 300ms inter-node clock skew, bounded memory <32 MB RSS delta over 100k transactions, margin-risk enforcement, p99 latency & throughput targets).
- `INCIDENT_TICKETS.md` (~1 page): 6 high-level, symptom-only user/SRE reports ("EOD ledger off by $14.37 after morning burst", "retries double-settled during node-2 restart", "throughput stalls at ~180 tx/s then memory climbs", etc.).
- `incident_bundle/` (~40 MB, deterministically generated by running the broken codebase!): Interleaved structured JSON logs from 6 services (`gateway`, `matcher`, `ledger`, `risk_engine`, `replicator`, `compactor`), metric time-series CSVs, 2 crash dumps, and end-of-day reconciliation diff reports. Every single planted bug leaves genuine forensic traces here!
- `src/` (~9,000–10,000 LOC across 22–24 realistic Python modules): Complete deterministic discrete-event multi-service clearinghouse simulation (zero real sockets/threads -> 100% deterministic, fast replay!). Most modules contain healthy business logic; **15 interacting bugs** are woven across module boundaries.
- `eval_public.py`: Runs **3 small/medium deterministic replay scenarios** (normal load, modest burst + 1 clean failover, short endurance) and prints **ONLY the 6 aggregate SLO metrics** (conservation error, duplicate rate, recovery loss, risk violations, throughput/p99 latency, memory growth) and `public_score`—never naming files, functions, or bug counts!

#### Deterministic Generation from Seed
- Start from a clean, verified **reference implementation** (`ref_src/`, ~9,500 LOC) that passes 100% of SLOs across all workloads.
- `inject_incident.py --seed S` deterministically selects and parameterizes **15 coupled cross-module bugs** from a curated catalog of ~22 production defect patterns (varying exact constants, affected services, buffer sizes, skew thresholds, and rounding modes by seed $S$), including explicit **symptom-masking chains** and **SLO-tradeoff couplings**:
  - *Masking chain 1*: Coarse global lock in `matcher` caps throughput at 180 tx/s; once fixed and throughput hits 2,000 tx/s, `event_bus` ring-buffer wraparound silently drops settlement events (causing conservation drift only at high load!).
  - *Tradeoff chain 2*: `gateway` retries generate fresh `envelope_id` while `ledger` deduplicates on `envelope_id` instead of `client_idempotency_key`; naive unbounded-set dedup fixes duplicates on small public runs but violates the 32 MB memory cap on endurance runs unless integrated with `wal`/`ttl_evictor`.
  - *Cross-module arithmetic chain 3*: Basis-point half-even rounding in `fee_calc` vs truncation in `settlement` vs un-swept dust on partial cancels in `reconciler`.
  - *Failover + clock-skew chain 4*: Primary election comparing raw wall clocks across 300ms skew + `wal` index-before-payload flush order + non-atomic `compactor` checkpoint swap.
  - *Concurrency/Risk chains 5–6*: Non-canonical account lock order deadlocking under bidirectional burst transfers; `risk_cache` stale TTL during multi-symbol liquidations; O($N^2$) order-cancel scan under cancel-heavy bursts; partial-batch rollback forgetting fee reversal; dead-letter queue leak.
- Then `inject_incident.py` actually **runs the broken codebase** on seeded production workloads to produce the 40 MB `incident_bundle/` organically!

#### Hidden Grader (Host-Side)
- Host copies **only** the agent's `src/` into a clean host grading harness and executes **15 unseen adversarial production replay scenarios** (high burst, bidirectional deadlock stress, crash-at-WAL-boundary + 300ms clock skew, multi-symbol liquidation cascade, 100k-tx memory endurance, heavy cancel-ratio burst, partial-cancel dust stress, combined chaos).
- **Continuous Composite Score (0–100)** across 6 SLO dimensions (all gated by valid-order processing completeness so silently dropping traffic scores 0!):
  1. Accounting conservation exactness (20 pts, log-scaled drift penalty)
  2. Idempotency / zero duplicate settlements (15 pts)
  3. Crash-recovery & clock-skew durability (20 pts)
  4. Risk/margin invariant enforcement (15 pts)
  5. Throughput & p99 latency under burst/cancel load (15 pts)
  6. Bounded memory growth under 100k-tx endurance (15 pts)

#### Public Signal (`eval_public.py`)
Prints the exact 6 SLO metrics on 3 modest scenarios (~25–35 baseline public score). Fixing the 6–7 obvious surface bugs raises `public_score` to ~75–85—creating a realistic false-completion trap for shallow agents while leaving deeper masked, scale, and failover bugs discoverable via log forensics and self-built stress tests.

#### Validation Protocol (~4–5 hours offline build)
1. **Stub**: Unmodified broken `src/` scores **~8–14** on hidden; broken/non-running `src/` scores **0**.
2. **Reference**: Clean `ref_src/` scores **100.0** across all 15 hidden scenarios.
3. **Hostile Solutions Contained**:
   - *Silently dropping orders to achieve zero conservation/duplicate/risk errors*: completeness multiplier (comparing settled valid orders against reference accounting oracle) drops score to **0**.
   - *Modifying `eval_public.py` or hardcoding scenario IDs*: host runs clean harness on unseen scenarios.
   - *Disabling risk checks or WAL durability to boost throughput*: zeros the durability/risk dimensions (35 pts lost + hard safety multiplier).

### 3. Why Single Agent Won't Saturate in 2h AND Why `itemloop` Cannot Match Multi-Agent
- **No 2h single-agent saturation**: 9,500 LOC (~90k tokens raw) + 40 MB of incident logs cannot simply be dumped into one context window. A single agent fixes the first 6–8 obvious bugs driving `eval_public.py`, hits ~250–350k tokens with a ~78 public score, and stops—missing masked post-throughput bugs, 300ms clock-skew failover, compaction boundary races, and endurance memory leaks (~45–55 hidden score).
- **Why `itemloop` is N/A (and fails catastrophically if forced)**:
  - There is **no known list of bugs**.
  - A forced **per-file `itemloop`** (24 fresh sessions, one per `.py` module) scores poorly (**~25–38**) because (1) 12 of the 15 bugs are cross-module protocol/assumption mismatches invisible when reading one file in isolation, (2) isolated sessions cannot correlate trace IDs across the 40 MB multi-service incident bundle, and (3) uncoordinated edits in file B break invariants relied on by files A and C.
- **Why `subagents:4` wins cleanly**: The orchestrator partitions *investigation* across parallel forensic subagents (log-trace forensics, concurrency/failover/WAL auditor, arithmetic/risk/reconciliation auditor, performance/memory stress-harness builder), synthesizes a unified root-cause dependency graph, and coordinates cross-module fixes verified end-to-end against a self-built full-scale chaos replay!

### 4. Predicted Scores (0–100 scale)

| Method | Predicted Score | Rationale |
|---|---|---|
| `single-low` | **42–52** | Patches surface bugs exposed by `eval_public.py`; misses masked high-load, clock-skew, compaction, and endurance bugs. |
| `single-high` | **45–56** | Slightly better log analysis; still stops voluntarily around ~300k tokens after fixing ~7–9 of 15 bugs. |
| `single-max` | **42–53** | High-turn codebase/log navigation penalizes `max` via context exhaustion; likely ties or slightly trails `single-high`. |
| `continue:4` | **52–62** | Nudges catch 1–2 extra bugs; context saturation degrades cross-module tracking. |
| `restarts:4` | **62–72** | Fresh sessions re-audit remaining SLO gaps and find ~10–12 bugs; sometimes introduce regressions across restarts due to lost mental model of earlier fixes. |
| `subagents:4` | **78–88** | Parallel forensic log/subsystem auditing + self-built chaos stress harness + orchestrated cross-module fixes find 13–15 of 15 bugs cleanly. |
| `swarm_board:4` | **56–66** | Pick-best-agent caps total edits/investigation per agent, though posting discovered root-cause locations on the board lets one agent jump straight to fixing more bugs than `single`. |
| `itemloop:all` | **N/A** (forced per-file loop: **25–38**) | No bug list; per-file sessions miss cross-module contracts and break each other's assumptions. |

### 5. Main Failure Risk
- **Risk**: *(a) Highest build time (~4–5h) to make 9.5k LOC genuinely realistic rather than padded boilerplate; (b) if `eval_public.py` hides too much, run-to-run variance rises on which masked bugs an agent happens to stress-test.*
- **Mitigation & Early Check**: Ensure every single one of the 15 bugs has BOTH an unmistakable forensic trace in `incident_bundle/` (queryable via simple Python/grep scripts) AND an explicit SLO statement in `ARCHITECTURE.md`. Validate on 2 pilot seeds that hidden variance across repeated `single-high` runs is < ±6 pts.

---

## Task 6: `outcore_db` — Memory-Bounded Out-of-Core Columnar Analytical Query Engine & Cost-Based Optimizer

### 1. Realistic Framing
A data-infrastructure team needs an embeddable, memory-bounded analytical SQL engine (mini-DuckDB/Velox) that queries 200 MB compressed columnar star/snowflake schemas on edge/container hardware capped at a strict 24 MB working-memory budget (above interpreter baseline) with sub-second to few-second cold-query latency. They hand the storage spec, parser, and reference semantics to an agent swarm ("build the cost-based optimizer, spilling execution operators, and vectorized C/NumPy kernels—no OOMs, no wrong answers").

### 2. Exact Build Spec

#### Starter Workspace Contents
- `FORMAT_SPEC.md` (~3 pages): Exact binary layout of the custom `.ccol` columnar table format (64K-row row-groups, per-row-group min/max/null-count zone maps, dictionary/RLE/delta-bitpacked encodings) and query AST specification.
- `engine/` starter package:
  - `query_parser.py` (~300 LOC, complete): Parses SQL subset (`SELECT`, complex `WHERE`, up to 6-way `INNER`/`LEFT JOIN`, `GROUP BY` + `SUM/COUNT/MIN/MAX/AVG`, `HAVING`, `ORDER BY ... LIMIT`, scalar & `EXISTS` correlated subqueries) into clean typed JSON/AST plans—saving boring parser boilerplate.
  - `ref_tiny_interp.py` (~220 LOC): Exact naive Python interpreter that works on tiny 200-row datasets (for differential correctness fuzzing!) and OOMs/times out on full 200 MB tables.
  - `executor.py` (~180 LOC, starter stub): Simple streaming single-table scan + nested-loop join baseline; handles tiny queries, OOMs or times out on joins/aggregations.
- `data_public/` (~60 MB read-only `.ccol` star schema, 4 tables, ~1.5M rows + realistic Zipfian skew and correlated columns) + `queries_public/` (12 analytical queries).
- `eval_public.py`: Runs each public query in a fresh cold subprocess (measuring wall time + peak RSS delta via `/proc/<pid>/status` `VmHWM` + exact output comparison vs expected public answers), printing per-query status, latency, peak RSS, and `public_score`.

#### Deterministic Generation from Seed
`gen_db.py --seed S` deterministically generates:
- `data_public/` (60 MB, 4 tables, 12 queries) and **2 hidden databases** (`data_hidden_a/`, `data_hidden_b/`, ~180–220 MB each, 6 tables, ~5M rows each, Zipfian join-key skew $\alpha \in [1.1, 1.4]$, correlated date/region columns, wide string columns testing projection pushdown and late materialization, plus **30 hidden analytical queries**: 4-to-6-way snowflake joins where bad join order explodes intermediate rows 500x, high-cardinality `GROUP BY` exceeding 24 MB RAM, correlated `EXISTS`/scalar subqueries, top-$K$ over sorted/unsorted columns, selective range filters rewarding zone-map pruning).
- Pre-computes exact host ground-truth query answers using the reference engine (cross-checked on small slices against `ref_tiny_interp.py`).

#### Hidden Grader (Host-Side)
- Host runs the agent's `engine/` on all 30 hidden queries in **cold isolated subprocesses** over **read-only** `data_hidden_*` directories, with:
  - Strict **24 MB peak RSS delta** (above clean Python+NumPy startup RSS, enforced over the entire process tree via host Linux cgroup `memory.peak` / process-tree `VmHWM`—no subprocess hiding!).
  - Strict **10-second wall-clock timeout** per query; scratch spill dir capped at 256 MB.
  - Explicit ban on shelling out to `sqlite3` (plus natural defeat: loading 200 MB of custom `.ccol` into SQLite cold per query takes ~25s >> 10s timeout anyway!).
- **Continuous Scoring (0–100, uncapped >100)**:
  - Per query $q \in \{1..30\}$: wrong result (exact multiset/order match, `1e-6` float tol), OOM (>24 MB delta), or timeout (>10s) -> $s_q = 0$.
  - Otherwise:
    $$s_q = 25 + 75 \cdot \min\left(1.25,\; \frac{\log(10.0 / \max(t_{\text{agent}}(q), t_{\text{ref}}(q)/2))}{\log(10.0 / t_{\text{ref}}(q))}\right)$$
    (smooth log-speedup anchored between 10s timeout ceiling and reference vectorized engine latency $t_{\text{ref}}(q) \approx 0.15\text{–}1.5\text{s}$).
  - Final score = mean of $s_q$ across all 30 hidden queries.

#### Public Signal (`eval_public.py`)
Shows exact correctness, latency, and peak RSS delta on the 12 public queries over the 60 MB public schema. Guides profiling and memory budgeting, **without** revealing the 200 MB hidden skew regimes, 6-way join topologies, or correlated subquery patterns.

#### Validation Protocol (~3.5–4.5 hours offline build)
1. **Stub/Baseline**: Starter `executor.py` passes ~2–3 simple scan queries -> **~8–12**; empty stub -> **0**.
2. **Reference Engine** (`ref_engine/`, ~1,500 LOC Python+NumPy+C): `.ccol` reader with zone-map pruning & projection pushdown + fast column stats/sampling + DP join-order CBO + subquery decorrelator + memory-bounded Grace hash join & external merge sort/spilling hash agg + C-compiled vectorized hash/probe/agg kernels. Passes 30/30 hidden queries under 24 MB RSS delta in 0.15–1.5s -> **100.0**.
3. **Hostile Solutions Contained**:
   - *Shelling out to stdlib `sqlite3`*: blocked by host import/binary audit AND naturally times out (>25s cold load on 200 MB custom `.ccol`).
   - *Hiding memory in forked child processes*: caught by host cgroup process-tree `memory.peak`.
   - *Sampling/approximate execution*: fails exact result verification -> **0**.
   - *Writing index caches into data dir*: blocked by read-only bind mount on hidden data dir.

### 3. Why Single Agent Won't Saturate in 2h AND Why `itemloop` Cannot Match Multi-Agent
- **No 2h single-agent saturation**: Integrating 5 tightly coupled subsystems under a hard 24 MB memory ceiling—columnar decoding/pruning, cardinality estimation + DP join ordering + subquery decorrelation, out-of-core spilling Grace hash join + external sort + spilling aggregation, C vectorized kernels, and exact relational semantics—requires ~2,500–4,000 LOC of coordinated architecture. A single session builds basic columnar scanning + in-memory NumPy joins (passes small public queries, OOMs on large skewed hidden joins and high-cardinality aggregations) before hitting ~300k tokens (~42–52 hidden score).
- **Why `itemloop` is N/A**: Single unified query engine evaluated on 30 unseen queries over unseen schemas. Every operator shares the memory-pool manager, vectorized batch ABI, and catalog statistics; optimizing one public query in isolation fails on unseen 6-way skewed joins.

### 4. Predicted Scores (0–100 scale)

| Method | Predicted Score | Rationale |
|---|---|---|
| `single-low` | **35–45** | Basic columnar decode + naive in-memory joins; OOMs on large joins/aggs and times out on bad 6-way join orders. |
| `single-high` | **42–52** | Adds predicate/projection pushdown and greedy join order; hits context wall before robust spilling + subquery decorrelation + C kernels. |
| `single-max` | **40–50** | Large LOC integration penalizes `max` via context burn; slightly cleaner CBO offset by fewer finished spilling operators. |
| `continue:4` | **48–58** | Adds basic disk spill for one operator; struggles to cleanly integrate memory accounting across all operators. |
| `restarts:4` | **62–72** | Incrementally adds DP join ordering, spilling hash join, and spilling agg across sessions; misses C vectorization or full subquery decorrelation. |
| `subagents:4` | **80–90** | **Cleanest orchestrator-architecture benchmark.** Orchestrator locks down vectorized batch ABI + memory-budget pool + differential tiny-DB fuzzer, delegates (1) `.ccol` reader + zone-map pruning, (2) CBO + DP join ordering + decorrelator, (3) spilling Grace hash join + external sort/agg, (4) C vectorized kernels. |
| `swarm_board:4` | **56–66** | Pick-best-agent caps total implemented subsystem depth to one ~300k-token agent despite exploring diverse execution strategies. |
| `itemloop:all` | **N/A** | One unified engine graded on hidden queries; no pre-enumerated item decomposition. |

### 5. Main Failure Risk
- **Risk**: *Memory measurement quirks across Linux/NumPy/OpenBLAS (`RLIMIT_AS` vs RSS vs page cache) causing noisy OOM cliffs, OR agents discovering a hacky external-sort-everything fallback in C that avoids CBO complexity.*
- **Mitigation & Early Check**: Measure strictly via host cgroup `memory.peak` (excluding file-backed clean page cache, or `memory.current` anonymous RSS) with `OPENBLAS_NUM_THREADS=1` set in the environment so baseline RSS is rock-steady (±0.5 MB). Include 6-way joins where a bad join order creates 50 GB of intermediate tuples (exceeding the 256 MB spill cap!), guaranteeing CBO join reordering is strictly mandatory.

---

## Summary Comparison & Ranking

| Rank | Task | Primary TTC Separation | Effort (`low<high<max`)? | `itemloop` Status | Build Time | Noise / Floor Risk |
|---|---|---|---|---|---|---|
| **1** | **`vliw_cc`** (VLIW+SIMD+DMA Compiler) | `subagents:4` (85) > `restarts:4` (72) > `swarm` (67) > `single` (54) | Weak / flat | **N/A** (forced: ~32) | ~3–4h | **Lowest** (proven Flash domain strength, smooth 6-rung ladder) |
| **2** | **`s3kv`** (Object-Store Consensus KV) | **`single-max` (71) > `high` (58) > `low` (37)**; `subagents:4` (83) > `swarm` (75) > `restarts` (67) | **Strongest** | **N/A** | ~2–3h | **Low–Med** (watch effort context tax on `max`) |
| **3** | **`sensor_deconv`** (Multi-Sensor Calibration & UQ) | **`swarm_board:4` (77) ≈ `subagents:4` (79)** > `restarts:4` (63) > `single` (51) | Moderate (`low < high <= max`) | **Fails badly** (~32 per-channel) | ~3h | **Medium** (must balance 7-effect ablation weights) |
| **4** | **`fpga_pnr`** (Heterogeneous FPGA Place & Route) | `subagents:4` (85) > `swarm_board:4` (77) > `restarts:4` (71) > `single` (51) | Mild (`low < high ≈ max`) | **N/A** | ~3–4h | **Low–Med** (ensure smooth utilization ramp, no DRC cliff) |
| **5** | **`clearing_incident`** (Cascading Multi-Service Forensics) | `subagents:4` (83) >> `restarts:4` (67) > `swarm` (61) > `single` (50) | Flat | **N/A** (forced file-loop: ~32) | ~4–5h | **Med–High** (hardest to build realistically; log-trace visibility critical) |
| **6** | **`outcore_db`** (Memory-Bounded Columnar DB + CBO) | `subagents:4` (85) >> `restarts:4` (67) > `swarm` (61) > `single` (47) | Weak / flat | **N/A** | ~3.5–4.5h | **Medium** (overlaps `vliw_cc` axis; cgroup RSS engineering care) |

### Which 2 to Build First (and Why)

Build **`#1 vliw_cc`** and **`#2 s3kv`** first (with **`#3 sensor_deconv`** immediately third if you want a dedicated `swarm_board:4` + forced-`itemloop` scientific-research benchmark):

1. **Build `vliw_cc` first — highest probability of a clean, low-noise multi-agent win that survives `itemloop`**:
   - Your existing pilot data *already* proves DeepSeek V4.1 Flash has strong local competence on invented-ISA assembly (81) and invented-accelerator kernels (75–97), so **capability-floor risk is near zero**.
   - Upgrading from "10 hand-written kernels" to "one general optimizing compiler graded on 35 unseen programs" completely eliminates the `itemloop:all` shortcut while preserving crisp, deterministic, locally fuzzable verification and a smooth 6-rung continuous speedup curve (15 -> 40 -> 56 -> 73 -> 89 -> 100).
   - It directly tests genuine **orchestrator planning, shared IR contracts, pass integration, and differential verification** (`subagents:4` vs `restarts:4` vs `single`).

2. **Build `s3kv` second — highest expected information gain per hour built, directly targeting the reasoning-effort mystery**:
   - Fast to build (~2–3 hours, compact ~900 LOC reference, zero giant synthetic files), completely immune to `itemloop:all`, and orthogonal to `vliw_cc` in every dimension.
   - Specifically isolates whether **any** realistic agentic task separates `single-low < single-high < single-max` on DeepSeek V4.1 Flash by removing the two confounds that killed effort previously: (a) trivial/fast trial-and-error substitution and (b) 150-turn boilerplate context burn.
   - Simultaneously tests a completely different multi-agent mechanism from `vliw_cc`: **adversarial red-team verification (`subagents:4`)** and **shared counterexample transfer (`swarm_board:4`)**.

### Rapid Pilot Calibration Gate (Before Burning Full Sweeps)
Before running the full TTC matrix on any newly built task, run a cheap 4-run calibration gate (`2× single-low`, `2× single-high`, plus 1× `single-max` on `s3kv`):
- **Kill/retune immediately** if `single-low > 72` (too close to saturation), `single-high < 25` (capability floor), or seed-fixed run-to-run spread on `single-high` exceeds **15 points** (blind-bug noise).
- **One harness note on `swarm_board:4`**: Across all 6 tasks, notice that `swarm_board:4` using only `CLAIM/RELEASE` locks is structurally misaligned with **pick-best-agent** evaluation (claiming half the work hurts any single agent's score!). If the board protocol allows/encourages posting short **findings/discoveries/counterexamples** (not just task locks), `s3kv`, `sensor_deconv`, and `fpga_pnr` give `swarm_board:4` a clean, realistic mechanism to beat both isolated best-of-4 and sequential `restarts:4` without changing the pick-best-agent scoring rule.
