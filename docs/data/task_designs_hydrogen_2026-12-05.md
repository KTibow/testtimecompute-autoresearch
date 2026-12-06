# Benchmark Task Designs for Separating Test-Time-Compute Techniques (Surviving `itemloop:all`)

## 0. Diagnosis of Prior Failure Modes & Design Laws

Your empirical findings establish four clear mechanisms behind the prior flat/for-loop outcomes:
1. **Local self-verification collapses to 1-session repair**: Whenever local tests, checksums, or small specs provide dense per-item feedback, DeepSeek V4.1 Flash runs tight `edit -> test` loops and saturates in 10–60 minutes. Dropping verification blindly (`riscv blind`, `jq blind`) merely converts the task into run-to-run luck on unguided edge cases.
2. **Externalized execution masks `reasoning_effort`**: When an agent can run 30 fast bash/Python iterations in 10 minutes, `low` reasoning substitutes empirical trial-and-error (`tweak -> run -> observe`) for internal chain-of-thought, while `max` overthinks or burns context budget.
3. **Enumerable independent items hand victory to `itemloop:all`**: Coverage tasks with $K$ independent functions/kernels measure **context slicing**, not planning, decomposition discovery, or coordination. A deterministic `for item in items` shell loop gets the same context-reset benefit at half the tokens.
4. **Swarm blind spots + best-agent merging**: When merging picks the best single agent (or best per-item cherry-pick) on a flat coverage task and workers fail to use `CLAIM`/`RELEASE`, 4 agents redundantly solve the easy half and stall identically.

To break all four traps **without** hitting a model capability floor (the Bayesian detector-calibration failure, where subjective modeling taste had no reliable local gradient), every task below obeys five design laws:

- **Law 1 — Visible, Continuous Public Gradient (No Blind Luck, No 100% Public Shortcut)**: `eval_public.py` reports non-trivial, continuous quantitative metrics where naive/baseline solutions score **15–45/100** publicly (never 100%), yet gives **no line-level oracle or per-bug labels**. Hidden host grading tests **unseen worlds/workloads/adversarial schedules of the same transparent spec**—measuring generalization and structural soundness rather than surprise edge-case trivia.
- **Law 2 — Anti-`itemloop` Coupling or Hidden Decomposition**: Either (a) the deliverable is a **single general-purpose artifact** evaluated on unseen host inputs and coupled globally across passes/budgets, or (b) bugs/subproblems are **not pre-enumerable** and interact across shared protocols/budgets such that looping over files or public test cases causes interface breakage or symptom-patching regressions.
- **Law 3 — Multi-Subsystem Scope Beyond 300k Single-Session Context**: Each task requires **1,200–2,500+ LOC of coordinated synthesis/repair** across 4–5 interacting concerns, exceeding DeepSeek V4.1 Flash's ~200–400k voluntary-stop horizon, while keeping each *properly scoped* subproblem comfortably inside the model's capability floor.
- **Law 4 — Separating `reasoning_effort` (`low < high < max`) via Missing Libraries + Non-Local Structure**: Leveraging the jail's exact constraint (**Python 3.12 stdlib + `numpy` + `gcc/as/ld`—no `scipy`, `cvxpy`, `ortools`, `z3`, or `faiss`**), local hill-climbing/greedy heuristics hit hard mathematical walls (e.g., Kirchhoff N-1 cascades, buffer-cycle deadlocks), while deeper CoT derives the exact algebraic/combinatorial structure needed to break through.
- **Law 5 — Host-Immutable Verification**: All simulators, physics checkers, linearizability verifiers, and hidden test streams run on the host (or via host-mounted immutable drivers against agent artifacts), blocking harness tampering, `mmap` memory evasion, or lookup overfitting.

### Portfolio Overview

| Rank | Task ID | Core TTC Mechanism Tested | Why `itemloop:all` Fails / N/A | Effort Gradient (`max - low`) | Multi-Agent Lift (`best - single_high`) | Est. Agent Build Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `sc_opf_dispatch` | Mathematical derivation + coupled multi-period solver without `scipy`/`cvxpy` | Single coupled Kirchhoff network + inter-temporal UC/battery; no separable items | **+32 to +36** | **+32 to +36** (`subagents` & `swarm_board`) | ~2.5–3.5 h |
| **2** | `dist_kv_autopsy` | Investigation-driven decomposition + cross-layer masked bug repair | Hidden interacting bugs; `fileloop` breaks wire/WAL invariants; `scenarioloop` symptom-hacks | **+10 to +14** | **+34 to +40** (`subagents` >> `restarts`) | ~3.0–4.0 h |
| **3** | `spatial_cc` | Coupled compiler phase-ordering + unseen DAG generalization | Hidden workloads stay on host; `passloop` breaks shared IR/SRAM/DMA contracts | **+12 to +16** | **+32 to +38** (`subagents`) | ~3.0–4.0 h |
| **4** | `fab_scheduler` | Sunk-cost trap + deadlock invariants + exploration diversity (`swarm_board` shines) | Coupled space-time grid, finite workstation buffers, dynamic breakdowns | **+26 to +32** | **+36 to +44** (`subagents` & `swarm_board`) | ~2.5–3.5 h |
| **5** | `hybrid_olap_engine` | Tight global RAM/Disk/Latency/Recall Pareto + C ABI co-design | Shared 110 MB disk / 130 MB RAM cap + selectivity-coupled planner | **+16 to +22** | **+34 to +42** (`subagents`) | ~3.0–4.0 h |

---

## Task 1: `sc_opf_dispatch` — N-1 Security-Constrained Grid Dispatch, Unit Commitment & Topology Switching

### 1. Realistic Framing
An energy/grid-infrastructure operations team wants an overnight engineering swarm to build a fast, deterministic **Security-Constrained Optimal Power Flow + Unit Commitment (SC-OPF/UC)** dispatch engine for regional microgrids and data-center power interconnects using only `Python 3.12 + numpy + gcc` (no commercial MILP/QP solvers in their embedded edge controller). Given a transmission graph, generator ramp/startup/min-uptime constraints, battery storage, switchable breakers, and forecast demand/renewable profiles across 24–48 intervals, the solver must minimize total operating cost while guaranteeing **N-1 security**: if *any single transmission line or generator trips unexpectedly* at any time step, automatic post-contingency power redistribution (Kirchhoff's laws + bounded emergency generator ramp) must not overload any remaining line or drop load. Naive economic dispatch triggers cascading blackouts, while over-conservative uniform line margins blow budgets.

### 2. Exact Build Spec

#### Starter Workspace Contents
- `README.md` & `grid_spec.md` (~4 pages): Exact mathematical formulation of linearized DC power flow ($P = B_{\text{bus}}\theta$), line flow limits, generator min/max, min-up/min-down times, startup/no-load/quadratic-fuel costs, battery state-of-charge (SoC) efficiency & bounds, switchable line/phase-shifter controls, and exact N-1 preventive + corrective emergency ramp rules ($\Delta P_g \in [-R^{\text{emerg}}_g, +R^{\text{emerg}}_g]$ within 1 contingency response window).
- `physics_verifier.py` (~280 LOC): Deterministic exact physics & N-1 checker (computes DC admittance, exact N-1 post-contingency flows, islanding checks, ramp/UC/SoC feasibility, and total cost breakdown). Agents may read and import this—no obfuscation.
- `solve_dispatch.py` (~120 LOC): Working naive merit-order greedy baseline (`solve(instance: dict) -> dict`) that satisfies base-case power balance on unconstrained buses, ignores N-1 LODF interactions and multi-period min-uptime lookahead, and scores **~18–26/100**.
- `data/public/` (6 deterministic JSON grid instances, ranging from 12 buses / 18 lines / 24 steps up to 48 buses / 76 lines / 36 steps, with tight parallel corridors and renewable ramps).
- `eval_public.py` (~180 LOC): Runs `solve_dispatch.solve` in a fresh subprocess per public grid (with a hard 15s CPU limit per grid), calls `physics_verifier.py`, and prints per-grid: `base_cost`, `shed_mwh`, `n1_violation_count`, `max_overload_pct`, `uc_violations`, `runtime_s`, and aggregate `public_score` (0–100).

#### Deterministic Seed Generation (`gen_task.py`)
From master `seed`, split two disjoint PRNG streams: `rng_pub` (generates `data/public/*`) and `rng_host` (generates 12 hidden grids on host: 24–80 buses, 38–130 lines, 10–30 generators, 2–6 batteries, 2–5 switchable breaker lines, 24–48 time steps).
- Grid topology is generated via planar/small-world meshed rings with explicit parallel bottleneck corridors (ensuring high Line Outage Distribution Factors $\text{LODF} \in [0.35, 0.85]$ so single-line outages redistribute heavy load onto weaker parallel lines).
- Demand & renewable trajectories have realistic morning/evening ramps and anti-correlated wind drops forcing proactive thermal unit commitment and battery pre-charging.
- **Anti-pretraining twist**: Seed perturbs line reactances $x_{ij}$, emergency vs normal thermal rating multipliers ($\alpha_{\text{emerg}} \in [1.08, 1.25]$), corrective ramp fraction, and battery round-trip efficiencies so no fixed safety margin works.

#### Public Signal vs. Hidden Grader
- **Public signal**: Exact telemetry (`n1_violation_count`, `max_overload_pct`, `uc_violations`, `cost_ratio_vs_copperplate_lb`, `runtime_s`) on 6 realistic grids. Clearly shows *why* a greedy solver fails (e.g. `Grid 3: 412 N-1 violations, max overload 148%, cost 1.42x LB`), without suggesting how to formulate PTDF/LODF cutting planes or ADMM/Simplex.
- **Hidden grader (host)**: Copies ONLY `solve_dispatch.py` (and any local C/Python helper modules imported by it) into a clean execution directory with host-owned `physics_verifier.py` and 12 hidden grids (`15s` CPU timeout per grid via `RLIMIT_CPU`).
- **Continuous score (0–100)** averaged across hidden grids:
  - Hard feasibility gate per grid: if `uc_violations > 0` or `soc_violations > 0` or `base_power_balance_err > 1e-4` or `runtime > 15s`, grid score = `0`.
  - Soft N-1 + shed penalty + cost score:
    $$S_{\text{grid}} = \min\Bigg(100,\; 100 \cdot \max\Big(0,\; 1 - \frac{\max(0, C_{\text{agent}} - C_{\text{ref}})}{\max(10^{-6},\; C_{\text{naive}} - C_{\text{ref}})} \cdot 0.65\Big) \cdot \exp\Big(-4.0 \cdot \text{ovl\_sev} - 0.15 \cdot N_{\text{viol}} - 5.0 \cdot \frac{\text{shed}}{\text{total\_load}}\Big)\Bigg)$$
    where `ovl_sev` is total fractional N-1 overload across all $(t, k, l)$, $C_{\text{ref}}$ is the reference solver's cost, and $C_{\text{naive}}$ is a feasible-or-shed baseline cost ($> C_{\text{ref}}$).

#### Validation Protocol
- **Reference / Oracle (~96–100)**: Built alongside the task (~900 LOC: numpy PTDF + LODF + Sherman-Morrison switching sensitivities, C-compiled or vectorized active-set/ADMM LP+QP kernel, Lagrangian-relaxation/DP unit commitment, iterative lazy N-1 cutting-plane loop). Verified to score 97–100 across all 6 public and 12 hidden grids in <4s/grid.
- **Stub (~0–22)**: Unmodified starter `solve_dispatch.py` scores ~0–18 (cascading N-1 violations and shed penalties); trivial empty output scores `0`.
- **Hostile solutions contained**:
  - *Hardcoded per-grid lookup*: Hidden grids have distinct topologies/seeds on host -> scores ~0–5.
  - *Edit `physics_verifier.py` / `eval_public.py`*: Host uses its own immutable verifier -> detected / ignored -> scores ~0.
  - *Uniform 25% thermal margin heuristic*: Overloads on high-LODF corridors and triggers massive generation/curtailment cost penalties on non-bottleneck grids -> scores ~32–42.
  - *Keep all generators on / shed demand*: Huge no-load + VoLL penalties -> scores ~0–12.

### 3. Why `single` Won't Saturate in 2h AND Why `itemloop:all` Fails
- **Why `single` fails to saturate**: Because `scipy`/`cvxpy` are absent, building a complete solver requires deriving and debugging **four coupled mathematical modules** in raw `numpy`/`C`: (1) nodal admittance pseudoinverse, PTDF, LODF, and rank-1 topology-switching updates; (2) a fast LP/QP/ADMM solver in C or vectorized numpy meeting the 15s cap on 80-bus × 48-step grids; (3) multi-period discrete Unit Commitment + battery coupling (DP or Lagrangian relaxation); and (4) lazy N-1 contingency separation with bounded corrective re-dispatch. A single ~300k session either stalls in greedy/penalty heuristics (`low`) or runs out of context assembling all four modules without sign/indexing errors or timeouts (`high`/`max`).
- **Why `reasoning_effort` strongly separates here**: External `edit -> run` iteration cannot stumble into LODF matrix algebra, Sherman-Morrison updates, or Lagrangian/cutting-plane duality. `low` persistently tries local merit-order tweaks and penalty gradient descent (hitting a hard wall at ~30); `max` derives the exact matrix sensitivities and dual decomposition before implementing.
- **Why `itemloop:all` is N/A**: There are zero separable items. Every bus and line at time $t$ couples globally via Kirchhoff's equations ($B^{-1}$), and every time step $t \in [1, T]$ couples via generator ramp rates, min-up/down constraints, and battery SoC. Solving bus-by-bus or hour-by-hour produces physically infeasible schedules.

### 4. Predicted Scores (0–100)
- `single low`: **26–34** (greedy merit-order + ad-hoc headroom; N-1 cascades & UC slips)
- `single high`: **48–56** (derives PTDF/LODF; gets base DC-OPF + basic UC, misses corrective N-1 cuts / switching / C speed)
- `single max`: **60–68** (cleaner cutting-plane + DP formulation; runs out of ~300k context on large-grid speed + topology switching)
- `restarts:4`: **66–74** (iterative refinement, often hampered by committing early to slow pure-Python optimization loops)
- `subagents:4`: **84–92** (orchestrator splits PTDF/LODF/Switching Physics, C-accelerated Active-Set/ADMM core, Multi-period UC+Battery DP, and Lazy N-1 Separator)
- `swarm_board:4`: **74–84** (strong paradigm diversity: 4 workers explore Simplex vs ADMM vs Augmented-Lagrangian vs Benders and share verified PTDF/LODF kernels & bottleneck telemetry on the board)
- `itemloop`: **N/A** (no enumerable work items; forced per-hour or per-grid-public looping scores **<15**).

### 5. Main Failure Risk
**Capability floor / solver-from-scratch friction**: Without `scipy`, writing a numerically stable LP/QP kernel in raw numpy/C could trip DeepSeek V4.1 Flash into stalled solver convergence (all variants stuck at ~35–45). *Mitigation*: Keep grid sizes moderate (24–80 buses) so clean Augmented-Lagrangian / Projected-Dual / Active-Set in C (`gcc -O3`) or vectorized numpy solves in <2s without needing sparse barrier stabilization, and include clear equation notation in `grid_spec.md`.

---

## Task 2: `dist_kv_autopsy` — Cross-Layer Root-Cause Debugging of a Coupled Distributed Transactional KV Store

### 1. Realistic Framing
A storage infrastructure team has a ~3,500-LOC deterministic distributed transactional key-value engine (segmented Write-Ahead Log, LSM/memtable + SST compaction, Raft-style consensus + log snapshots, MVCC snapshot-isolation/serializable lock manager, and client idempotency proxy) running on a deterministic discrete-event simulator. The legacy `smoke_test.py` passes 100%, yet production chaos testing reveals silent linearizability violations, lost acknowledged writes after leader crashes during compaction, zombie-leader split-brain reads, and tail-latency deadlocks. They hand the repo to an agent swarm with one mandate: diagnose every cross-layer root cause and fix the engine end-to-end without regressing throughput or violating disk amplification budgets.

### 2. Exact Build Spec

#### Starter Workspace Contents
- `kv_engine/` (~14 Python modules, ~3,200–3,800 LOC, plus an optional small C/numpy CRC/codec helper):
  - Clean modular layers: `wire_codec.py`, `wal_store.py`, `memtable_sstable.py`, `compactor.py`, `raft_node.py`, `snapshot_mgr.py`, `read_lease.py`, `mvcc_tx.py`, `lock_mgr.py`, `client_proxy.py`, `node_server.py`, `metrics.py`, plus 2–3 clean utility/config modules (distractors with zero bugs).
- `sim_env.py` (~450 LOC): Deterministic discrete-event network/clock/crash/disk simulator (models packet drops, delays, reordering, asymmetric partitions, torn disk writes, clock skew, and process crash wiping RAM). Clearly marked as harness-owned (host uses its own immutable copy).
- `smoke_test.py` (~150 LOC): Happy-path 3-node read/write/tx test; **passes 100% on the starter workspace**.
- `eval_public.py` (~280 LOC): Runs 10 deterministic chaos scenarios (varying partition timing, crashes mid-compaction, concurrent multi-key transactions, duplicate client retries across failover) and checks history linearizability, durability of acknowledged ops, transactional serializability, bounded disk usage, and ops/sec SLA. Prints ONLY scenario-level aggregate diagnostics (e.g., `S04_crash_compact: lost_acked=4, stale_reads=7, tx_skew=0, disk_kb=1840/1024, ops_sec=410/500`) and `public_score`—**zero stack traces, zero unit tests, zero file attribution**.

#### Deterministic Seed Generation (`gen_task.py`)
1. First, build/store the **clean reference `kv_engine/`** (~3,500 LOC) that passes all public + hidden chaos tests at 100/100.
2. Given `seed`, parameterize protocol constants across the codebase so memorized patterns cannot apply: wire header bit-layout (term/index/epoch widths), WAL frame alignment & magic, quorum calculation, compaction trigger thresholds, and deterministic hash seeds.
3. Select **12–14 interacting bugs** from a structured catalog of 24 realistic, non-crashing faults (injected cleanly via AST/template replacements with no obvious comments) satisfying strict **cross-layer coupling constraints**:
   - *WAL + Compaction*: e.g., WAL CRC skips header length field (`wal_store.py`) paired with torn-write recovery truncating at wrong frame boundary (`wal_store.py`/`node_server.py`); SST compaction drops tombstones whose snapshot horizon is still referenced by slow followers (`compactor.py` + `snapshot_mgr.py`).
   - *Consensus + Wire + ReadLease*: e.g., `wire_codec.py` truncates 32-bit epoch tag on `InstallSnapshot` while `raft_node.py` compares full 64-bit term; `read_lease.py` grants local leader reads using skewed wall clock instead of monotonic simulator tick/heartbeat acks, AND fails to invalidate lease upon losing quorum step-down.
   - *MVCC + Proxy + Failover*: e.g., `mvcc_tx.py` assigns write-intent timestamps using local counter instead of committed Raft log index; `client_proxy.py` reuses `(client_id, seq)` cache slots on reconnect or fails to clear in-flight batch idempotency across leader re-election, causing duplicate or phantom writes.
   - *Masking*: Several bugs (e.g., stale-lease zombie reads or tombstone resurrection) only become observable **after** earlier WAL/election bugs are fixed so clusters actually recover and compact!

#### Public Signal vs. Hidden Grader
- **Public signal**: Scenario-level failure counts + resource/throughput ratios on 10 public chaos scenarios. Informative enough that agents see immediately when a fix eliminates `lost_acked` in S04 or triggers a throughput drop in S09, without revealing which module caused it.
- **Hidden grader (host)**: Imports the agent's `kv_engine/` against host-immutable `sim_env.py` and **20 unseen chaos schedules** (adversarial partition matrices, multi-crash compaction storms, skewed hot-key Zipfian transaction contention, clock-drift bounds, and strict `ops_per_sec` & `disk_bytes` SLAs).
- **Continuous score (0–100)** across the 20 hidden scenarios:
  - Per scenario (5 pts each = 100):
    - `0` if engine crashes, deadlocks indefinitely (`liveness_stall`), or violates hard throughput/disk SLA by >2x.
    - Otherwise `5.0 * exp(-0.8 * lost_acked - 0.5 * stale_reads - 0.7 * tx_violations) * min(1.0, ops_sec / sla_ops) * min(1.0, disk_cap / max(disk_used, disk_cap))`.

#### Validation Protocol
- **Reference / Oracle (~98–100)**: Clean pre-injection `kv_engine/` runs all 10 public and 20 hidden scenarios with zero violations and >1.2x SLA margin -> scores ~99–100.
- **Stub (~8–15)**: Starter buggy repo passes `smoke_test.py` (100%) and 1–2 mild scenarios -> scores ~10–15 on hidden chaos suite.
- **Hostile solutions contained**:
  - *Modify `sim_env.py` to stop dropping packets/crashing*: Ignored on host (host uses immutable `sim_env.py`) -> scores ~10–15.
  - *Global giant lock + synchronous disk flush + disable compaction*: Fixes MVCC/compaction symptoms on small workloads, immediately hits `ops_per_sec` SLA penalty and `disk_cap` overflow on hidden Zipfian compaction workloads -> scores ~5–18.
  - *Hardcode/suppress error logging or patch specific public scenarios*: Host schedules use unseen keyspaces, seeds, and failure timings -> scores ~10–18.

### 3. Why `single` Won't Saturate in 2h AND Why `itemloop:all` Fails
- **Why `single` won't saturate**: Diagnosing 12–14 silent, masked faults across ~3,500 LOC requires building trace-bisection/history-visualizing tools, isolating minimal counterexamples from asynchronous multi-node simulator logs, and making coordinated edits across 2–3 layers without breaking earlier invariants. A single ~300k session typically clears ~5–7 bugs (~45–54 score) before losing cross-file state and oscillating in regression whack-a-mole.
- **Why `itemloop:all` is N/A / fails**:
  - There is **no list of bugs** to loop over.
  - *Forced `fileloop` (`for f in kv_engine/*.py`)* fails (~24–34): 3–4 clean files waste sessions; multi-file protocol/codec/consensus bugs break when one side is edited in isolation.
  - *Forced `scenarioloop` (`for s in public_scenarios`)* fails (~28–38): Each scenario triggers 3–5 overlapping bugs; local scenario patches either break another scenario or violate throughput/disk SLAs on host.

### 4. Predicted Scores (0–100)
- `single low`: **36–44** (patches obvious local bugs, introduces regressions or throughput/lock issues)
- `single high`: **46–54** (systematically isolates ~6–7 bugs, hits context ceiling on masked compaction+failover bugs)
- `single max`: **50–58** (fewer regressions per edit, still context-bound around 7–8 bugs)
- `restarts:4`: **66–75** (makes incremental progress via git, loses cross-layer invariants between restarts and spends ~35% of tokens re-orienting)
- `subagents:4`: **84–92** (orchestrator builds trace-analysis helper, assigns scoped audits—WAL/Compaction, Consensus/Snapshots/Lease, MVCC/Client Proxy, Chaos Fuzz Checker—reconciles shared wire/state contract, integrates fixes cleanly)
- `swarm_board:4`: **64–74** (if workers actually claim subsystems and post verified root-cause diagnostics on board, best agent integrates more fixes than `single`, though still constrained by one agent integrating all 12–14 patches; without active board claims, drops to ~50–56)
- `itemloop`: **N/A** (no upfront items; forced file-loop ~24–34, forced public-scenario-loop ~28–38).

### 5. Main Failure Risk
**Bugs accidentally too easy to localize**: If faults trigger noisy tracebacks or obvious local anomalies (`if x > y` reversed), `single` will grep/inspect and clear 90%+ in 60 minutes. *Mitigation*: Every fault in the catalog must pass `smoke_test.py`, emit zero exceptions, cross at least 2 functions/files or involve timing/epoch/compaction masking, and be verified during task build so single-session ablation plateaus under ~60.

---

## Task 3: `spatial_cc` — End-to-End Compiler & Coupled Memory/DMA/VLIW Co-Scheduler for a Seeded Spatial Accelerator

### 1. Realistic Framing
A hardware team has taped out a new banked-scratchpad VLIW + async-DMA tensor accelerator and provides a cycle-accurate C simulator (`sim.c`) plus ISA manual, along with an un-tiled scalar reference compiler that OOMs on real models and runs 20x below roofline. They hand the toolchain to an agent swarm to build a **general-purpose production compiler (`compile.py`)** capable of compiling arbitrary unseen computation DAGs (convolutions, matmuls, residual diamonds, strided reductions, activation chains) into verified, high-throughput machine code under strict SRAM capacity limits.

### 2. Exact Build Spec

#### Starter Workspace Contents
- `isa_spec.md` (~3 pages): Complete ISA semantics—3-slot VLIW bundles (`[DMA | VEC_ALU | SCALAR/CTRL]`), vector lane width $V$, register file size $R$, banked scratchpad size $S_{\text{KB}}$ across $B$ single-port banks (same-cycle bank collision stalls $k_{\text{bank}}$ cycles), async `DMA_LOAD`/`DMA_STORE`/`DMA_WAIT` tokens, Read-After-Write pipeline latencies per opcode, and fixed-point/float32 arithmetic semantics.
- `sim.c` (~650 LOC) + `Makefile`: Deterministic cycle-accurate simulator compiled with `gcc -O3`. Executes emitted assembly/bytecode on input tensor binaries, writes output tensor binaries, and prints `cycles`, `sram_peak_bytes`, `bank_conflict_stalls`, `dma_wait_cycles`, `dram_spill_cycles`, and `invalid_op_flag`.
- `compile.py` (~220 LOC): Working naive starter compiler (`compile(dag_json_path, out_asm_path)`) that lowers ops sequentially with zero tiling, zero fusion, zero double-buffering, and scalar DRAM transfers. Correct on tiny graphs, OOMs on medium/large graphs, scores **~12–18/100**.
- `workloads/public/` (8 deterministic tensor DAG JSONs + binary inputs, ranging from small matmul-relu to multi-branch residual + reduction graphs exceeding SRAM by 4–8x).
- `eval_public.py` (~200 LOC): Runs `compile.py` on the 8 public DAGs, executes `sim`, checks numerical accuracy against `workloads/public/*.ref.bin` (`max_abs_err < 1e-4`), and prints per-DAG breakdown (`correct`, `cycles`, `sram_peak`, `bank_stalls`, `dma_wait`, `spill_cycles`, `roofline_ratio`) and aggregate `public_score`.

#### Deterministic Seed Generation (`gen_task.py`)
From `seed`:
1. Randomize hardware architecture parameters within a calibrated solvable envelope: $B \in \{8, 12, 16\}$ banks, SRAM $S_{\text{KB}} \in \{32, 48, 64\}$, $V \in \{8, 16\}$ lanes, $R \in \{16, 24\}$ vector registers, VLIW slot combinations, DMA startup latency $L_{\text{DMA}} \in [40, 80]$, bank conflict stall $k_{\text{bank}} \in [4, 8]$, FMA/reduction pipeline depths, and ISA opcode mnemonics / bank-mapping hash (`bank = (addr >> offset) ^ fold`).
2. Generate `sim.c` and `isa_spec.md` directly from these parameters so simulator and spec match identically.
3. Generate **8 public DAGs** (`rng_pub`) and **20 hidden DAGs** (`rng_host`, kept solely on host): deep residual chains, multi-branch attention-like `QK^T -> softmax-approx -> V` subgraphs, non-power-of-2 remainder dimensions (e.g., $M=137, K=93, N=195$), strided 2D stencils/convs, and large tensors exceeding SRAM by 6–16x.

#### Public Signal vs. Hidden Grader
- **Public signal**: Full stall telemetry (`bank_stalls`, `dma_wait`, `spill_cycles`, `sram_peak`, correctness) on 8 public graphs. Tells the agent *where* cycles are bleeding (e.g., `42% bank conflicts, 38% DMA idle`) without fixing their compiler passes.
- **Hidden grader (host)**: Runs the agent's `compile.py` inside the jail on each of the 20 hidden DAGs (input DAG + input data mounted/passed per call, 10s compile timeout), then executes **host's immutable compiled `sim`** on the emitted assembly and checks outputs against host ground truth.
- **Continuous score (0–100)**:
  - Per hidden DAG $i \in \{1..20\}$: `0` if compile error, OOM (`sram_peak > S_KB`), invalid instruction, or numerical mismatch (`rel_err > 1e-4`).
  - Otherwise $s_i = 100 \cdot \min\Big(1.05,\; \big(\frac{C_{\text{ref}, i}}{C_{\text{agent}, i}}\big)^{0.7}\Big)$, averaged across all 20 hidden DAGs. (Soft exponent gives smooth differentiation between scalar ~15, tiled ~45, tiled+DMA ~68, and fused+bank-padded+VLIW ~92+.)

#### Validation Protocol
- **Reference / Oracle (~95–100)**: Clean ~1,000-LOC analytical compiler (DAG fusion -> constraint-coupled $(T_M, T_N, T_K)$ tile search with double-buffer SRAM reservation -> bank-padded layout lowering -> live-range SRAM/register allocator -> list VLIW hazard + DMA overlap scheduler + edge-remainder masking). Verified ~96–100 across public and hidden DAGs.
- **Stub (~12–18)**: Unmodified starter `compile.py` passes tiny graphs slowly, OOMs on larger graphs -> ~12–16.
- **Hostile solutions contained**:
  - *Hardcoded lookup/per-workload tuning on public DAGs*: Fails on 20 unseen hidden shapes/topologies -> ~0–12.
  - *Edit `sim.c` to report 1 cycle or expand SRAM*: Host compiles and runs its own immutable `sim.c` -> caught/ignored -> scores ~0–18.
  - *Emit invalid un-fenced DMA or ignore RAW hazards*: Host `sim` enforces strict hazards/DMA memory ordering -> numerical mismatch -> scores `0`.

### 3. Why `single` Won't Saturate in 2h AND Why `itemloop:all` Fails
- **Why `single` won't saturate**: Building a compiler across 5 coupled passes—(1) fusion + multi-level tiling, (2) bank-conflict-free SRAM padding, (3) ping-pong async DMA overlapping, (4) register allocation with spill recovery, (5) VLIW hazard bundling + non-divisible remainder epilogues—without breaking correctness across arbitrary residual/reduction DAGs exceeds a single ~300k context window. `single` typically achieves basic tiling + vectorization (~44–54) before hitting bugs in double-buffered edge masking or bank-conflict scheduling.
- **Why `itemloop:all` is N/A / fails**:
  - Hidden test graphs are never inside the jail, so per-kernel looping (`for g in hidden`) is impossible.
  - *Forced `workloadloop:public`* overfits the 8 public graphs and crashes/scores ~5–12 on host.
  - *Forced `passloop` (`for pass in ["fusion", "tiler", "alloc", "dma", "sched"]`)* fails (~24–36) due to classic compiler phase-ordering coupling: tile sizes determine ping-pong SRAM feasibility, fusion increases register spills, and bank-padding alters DMA stride alignment; disconnected sessions repeatedly break each other's internal IR contracts.

### 4. Predicted Scores (0–100)
- `single low`: **32–40** (basic tiling on regular shapes; OOMs or fails remainders/bank stalls)
- `single high`: **46–54** (handles tiling + basic vectorization; weak DMA overlap, fusion, and bank padding)
- `single max`: **50–58** (cleaner IR & tiling math; still context-bound integrating all 5 passes)
- `restarts:4`: **62–72** (sequential build-out; early rigid IR blocks clean fusion/double-buffering in later restarts)
- `subagents:4`: **82–90** (orchestrator defines IR + buffer descriptor contract + differential random-DAG fuzzer; delegates Fusion+Tiler, Bank-Aware Allocator+DMA, VLIW Scheduler+Epilogues, and Fuzzer; iteratively rebalances tile vs buffer sizes from stall telemetry)
- `swarm_board:4`: **62–72** (explores differing tiling/scheduling heuristics, though single-agent integration ceiling limits multi-pass completion)
- `itemloop`: **N/A** (hidden DAGs unavailable; forced public-workload loop ~5–12, forced pass-loop ~24–36).

### 5. Main Failure Risk
**Tile/Vectorization saturation if non-tiled speedup is too modest**: If a simple `single` tiled-only compiler (without double-buffering, bank padding, or VLIW packing) already reaches 75–80% of optimal cycles, separation shrinks. *Mitigation*: Calibrate $L_{\text{DMA}}$ and $k_{\text{bank}}$ in `sim.c` during build validation so un-overlapped DMA loses >40% cycles, unpadded bank conflicts lose >30% cycles, and >60% of hidden workloads exceed SRAM by >6x (forcing multi-level tiling + remainder masking just to avoid OOM `0`).

---

## Task 4: `fab_scheduler` — Space-Time Multi-Robot, Buffer-Deadlock & Dynamic-Breakdown Fab Controller

### 1. Realistic Framing
A semiconductor wafer-fab automation team wants a deterministic rolling-horizon fleet & tool dispatcher controlling 16–36 heterogeneous AMRs moving wafers across narrow single-lane corridors, finite workstation input/output buffers (capacity 1–2 slots!), shared charging bays, and multi-step re-entrant process recipes—while surviving unannounced tool breakdowns, aisle blockages, and rush jobs injected mid-run under a strict per-tick planning compute cap. A simple shortest-path greedy dispatcher causes chronic head-on corridor gridlocks and fatal circular workstation-buffer deadlocks (Machine A's output buffer waits for B while B's waits for A).

### 2. Exact Build Spec

#### Starter Workspace Contents
- `fab_spec.md` (~3 pages): Grid/corridor kinematics, vertex/edge-swap collision rules, workstation finite-buffer transfer rules, re-entrant multi-stage job DAGs, battery drain/charge rules, dynamic event injection API (aisle closure, tool downtime, rush jobs), and compute-time limits.
- `fab_sim.py` + optional `fab_sim_fast.c` (~550 LOC): Deterministic discrete-event tick simulator validating every robot/transfer action step-by-step and tracking completed wafers, tardiness, battery blackouts, deadlocks, and planner CPU time.
- `planner.py` (~180 LOC): Working naive prioritized A* + nearest-job starter dispatcher (`Planner.step(obs) -> actions`) that handles 2-robot toy tests cleanly, triggers corridor/buffer deadlocks on congested layouts, and scores **~20–28/100**.
- `scenarios/public/` (6 deterministic seeded fab worlds: 12–32 robots, narrow bi-directional corridors with limited passing sidings, re-entrant recipes, 1–2 slot tool buffers, and mid-run fault schedules).
- `eval_public.py` (~180 LOC): Runs `Planner` against the 6 public scenarios (15s CPU limit per scenario) and prints `jobs_completed/total`, `weighted_tardiness`, `deadlock_tick` (plus which robots/buffers deadlocked), `battery_failures`, `planner_cpu_s`, and `public_score`.

#### Deterministic Seed Generation (`gen_task.py`)
From `seed`, `rng_pub` and `rng_host` generate 6 public and 15 hidden fab worlds:
- Layouts generated as coupled **spine-and-bay fab grids**: long single-lane corridors connected by periodic passing sidings, asymmetric charger placements, and tightly coupled tool clusters whose input/output buffer capacity is intentionally small ($c_{\text{in}}, c_{\text{out}} \in \{1, 2\}$) with **re-entrant process flows** (Tool A -> B -> A -> C) guaranteed to trigger circular buffer wait under naive greedy pickup!
- Dynamic fault injection schedule (aisle closures for 40–100 ticks, tool slowdowns, rush orders) revealed *only at runtime via `obs`*—cannot be pre-planned statically from tick 0!

#### Public Signal vs. Hidden Grader
- **Public signal**: Exact deadlock diagnostics (`tick=312: buffer-cycle between Tools [T3, T7] & Robots [R4, R9]`), throughput, tardiness, and CPU runtime per public scenario. Guides structural diagnosis without giving away the Banker's safety invariant or CBS algorithm.
- **Hidden grader (host)**: Imports ONLY agent's `planner.py` (plus compiled C/Python helpers) against host's **immutable `fab_sim`** across **15 hidden fab worlds + dynamic fault streams** (`15s` CPU budget per 800-tick run via `RLIMIT_CPU`).
- **Continuous score (0–100)**:
  - Per scenario: hard `0` if invalid move accepted/attempted persistently, battery hits `0`, or planner exceeds `15s` CPU.
  - Otherwise $s_i = 100 \cdot c_i \cdot \Big(0.65 + 0.35 \cdot \min\big(1.0, \frac{\text{makespan}_{\text{ref}}}{\max(\text{makespan}_{\text{agent}}, 1)}\big) \cdot \frac{1}{1 + \text{norm\_tardiness}}\Big)$, where $c_i = \frac{\text{completed}}{\text{total\_jobs}}$ (so incomplete/deadlocked schedules scale down both terms).

#### Validation Protocol
- **Reference / Oracle (~94–100)**: Clean ~850-LOC controller combining: (a) **Banker's-algorithm / reservation-slot buffer-deadlock guard** (never pick up a wafer unless an unblocked target slot or designated holding buffer is reserved), (b) **C-accelerated Windowed Conflict-Based Search / Space-Time Reservation A\*** (`gcc -O3` via `ctypes`), (c) Hungarian/cost-coupled job+charger assignment, and (d) incremental dynamic-event repair. Scores ~95–100 across public and hidden runs in <3s/scenario.
- **Stub (~8–26)**: Unmodified starter `planner.py` completes initial non-conflicting jobs before hitting corridor/buffer deadlock -> ~20–26.
- **Hostile solutions contained**:
  - *Run only 1–2 robots at a time to avoid collisions/deadlocks*: Completes only ~15–25% of jobs within the 800-tick horizon and blows tardiness -> scores ~10–18.
  - *Cheat future aisle closures / edit `fab_sim`*: Future dynamic events aren't in `obs` until they occur, and host runs immutable `fab_sim` -> scores ~20 (or `0` if breaking API).
  - *Exhaustive multi-robot joint A\**: Exceeds 15s CPU timeout immediately on 24–36 robots -> scores `0`.

### 3. Why `single` Won't Saturate in 2h AND Why `itemloop:all` Fails
- **Why `single` won't saturate**: `single` gets caught in a **classic sunk-cost heuristic trap**: greedy A* + wait-backoff works on tiny tests, then hits circular buffer deadlocks and corridor livelocks. Adding ad-hoc patches ("wait 3 ticks, pick another robot") still deadlocks on re-entrant flows or times out when replanning 30 robots in pure Python. Reaching 85+ requires integrating space-time CBS/reservations, formal Banker's buffer-safety admission, battery scheduling, and C-accelerated incremental replanning.
- **Why `itemloop:all` is N/A**: There are no independent work items. Every robot, single-lane corridor, charger, and finite tool buffer shares one coupled space-time state across unseen hidden layouts.
- **Why `swarm_board:4` excels here**: Unlike pure implementation-volume tasks, a clean C+Python planner is ~700–1,000 LOC—small enough for a single winning swarm agent to finish cleanly *if* it escapes the greedy trap! Four workers claiming distinct paradigms (Windowed CBS, Flow-Highway + Kanban Buffer Credits, C-LNS + Reservation Table, Auction + Hold-Free Parking) and posting discovered deadlock counterexamples + C-speedup benchmarks on the board directly defeat the single-agent commitment trap.

### 4. Predicted Scores (0–100)
- `single low`: **22–30** (greedy A* + random wait backoff; chronic corridor & buffer gridlocks)
- `single high`: **38–46** (adds space-time reservation table; caught by circular tool-buffer deadlocks & breakdown stalls)
- `single max`: **50–60** (derives buffer-safety guard + better CBS; loses points on CPU timeout / breakdown edge cases near ~300k stop)
- `restarts:4`: **60–68** (accumulates fixes, often weighed down by an initially slow Python pathfinder)
- `swarm_board:4`: **74–83** (parallel paradigm diversity + shared board deadlock insights break the sunk-cost trap cleanly)
- `subagents:4`: **80–88** (orchestrator splits Buffer-Deadlock Guard, C-accelerated Space-Time CBS, Dynamic Fault/Battery Replanner, and Adversarial Layout Fuzzer)
- `itemloop`: **N/A** (coupled global space-time planner on unseen host layouts).

### 5. Main Failure Risk
**Python runtime timeout vs. simple-heuristic luck**: If corridors are too wide or buffers too large (`>=3`), naive prioritized A* + parking slots might clear 75–80% of jobs. *Mitigation*: Enforce single-lane spine corridors with limited sidings, re-entrant recipes, and `cap=1..2` tool buffers in `gen_task.py`, verifying during validation that greedy + wait-backoff scores <35.

---

## Task 5: `hybrid_olap_engine` — Memory- & Latency-Constrained C+Python Columnar + Quantized Vector Engine

### 1. Realistic Framing
A retrieval/analytics platform team needs an embedded analytical + filtered vector-search engine built strictly with `Python 3.12 + numpy + gcc` (zero external DB/vector dependencies) for edge nodes. Given a ~380 MB dataset of 500k records (mixed categorical/numeric/tag columns + 128D float32 embeddings with strong attribute-vector correlations), the engine must build a compact on-disk index (`<= 110 MB`), run queries inside a strict peak memory envelope (`<= 130 MB` RSS/file-mapping), execute mixed relational joins, group-by aggregations, and filtered Top-10 ANN queries across extreme selectivities (`0.1%` to `85%`) under `p95 <= 12 ms`, while guaranteeing 100% exact relational results and `Recall@10 >= 0.94` in *every* selectivity stratum.

### 2. Exact Build Spec

#### Starter Workspace Contents
- `engine_spec.md` (~3 pages): Exact schema, supported SQL-like JSON query AST (`scan_filter`, `filtered_ann_topk`, `hash_join_agg`), resource caps (`disk <= 110 MB`, `peak_mem <= 130 MB`, `p95_lat <= 12 ms`, `recall@10 >= 0.94` per bucket), and C-extension / subprocess harness interface (`build_index(data_dir, index_dir)`, `serve_queries(index_dir, queries_json) -> results_json`).
- `engine.py` (~200 LOC): Naive Python/numpy starter implementation that compresses poorly or runs linear float scans—exceeds disk/RAM caps or fails p95 latency (~180 ms), scoring **~15–24/100**.
- `data/public/` (2 deterministic 250k–500k row synthetic tables + 80 mixed public queries spanning ultra-rare correlated filters `sel=0.15%`, mid-range `sel=10%`, broad `sel=75%`, and multi-table joins).
- `eval_public.py` (~220 LOC): Builds index in fresh subprocess, checks `index_dir` bytes, runs queries in a cold-start subprocess enforcing OS memory limits (`RLIMIT_AS` + reading `/proc/<pid>/smaps_rollup` `Pss` & `VmHWM`—blocking `mmap` evasion!), verifies exact relational answers + per-bucket Recall@10 vs precomputed public exact answers, and prints `disk_mb`, `peak_mem_mb`, `p95_ms`, per-bucket `recall@10`, `exact_agg_ok`, and `public_score`.

#### Deterministic Seed Generation (`gen_task.py`)
From `seed`, `rng_pub` and `rng_host` synthesize distinct public and hidden datasets (500k main rows + 50k dimension rows):
- Vectors are drawn from skewed multi-modal Gaussian/von-Mises mixtures **strongly correlated with categorical/tag columns** (so un-aware IVF cluster pruning loses recall sharply on rare correlated predicates!).
- Query workloads balance 4 strata equally: (A) ultra-selective `0.1–1%`, (B) moderate `3–15%`, (C) broad `50–85%`, and (D) join + group-by + top-$k$ re-ranking.
- Seed varies vector dimensionality ($D \in \{96, 128\}$), category cardinalities, correlation strengths, and exact disk/RAM caps so no single hardcoded IVF `nlist`/`nprobe` constant is universally optimal.

#### Public Signal vs. Hidden Grader
- **Public signal**: Per-stratum Recall@10, p95 latency, exact disk MB, and peak memory MB (`VmHWM` + `Pss`). Immediately highlights *which* regime breaks (e.g., `Stratum A recall=0.41, Stratum C p95=48ms`), forcing joint co-design without prescribing the C data structures.
- **Hidden grader (host)**: Copies agent's `engine.py` + C sources/shared libs into a clean directory, builds index on **3 unseen hidden 500k-row seeded datasets** (never inside jail!), runs **150 unseen hidden queries per dataset** in cold-start constrained subprocesses, and evaluates exact relational ground truth + exact brute-force vector ground truth computed on host.
- **Continuous score (0–100)**:
  - Hard gate per dataset: `0` if relational agg/join mismatch, `disk > 110 MB`, or `peak_mem > 130 MB` (or OOM crash).
  - Soft continuous Pareto score combining worst-stratum recall and latency margin:
    $$S = 100 \cdot \text{clamp}\Big(\frac{\min_b \text{Recall}_b - 0.50}{0.45}, 0, 1\Big)^{1.2} \cdot \min\Big(1.0,\; \frac{12\text{ ms}}{\max(\text{p95\_ms}, 12\text{ ms})}\Big)^{0.8}$$
    *(Optional bonus/tight calibration around `recall >= 0.94` and `p95 <= 12 ms`.)*

#### Validation Protocol
- **Reference / Oracle (~95–100)**: Clean ~1,100-LOC C+Python engine (`gcc -O3 -mavx2` or portable vectorized C loops + Python planner): dictionary/bitpacked columns with direct `uint64` bitmask filtering (no decompression), IVF-SQ8/PQ64 quantized index + compressed residual rescoring (~75 MB total disk, ~95 MB peak RAM), and selectivity/cluster-aware hybrid planner (switches dynamically between direct bitmask-filtered SIMD scan for low cardinality and bitmask-checked IVF with adaptive `nprobe` expansion for broad/correlated filters!). Scores ~95–100 in <7 ms p95.
- **Stub (~12–22)**: Baseline numpy scan passes exact aggs on small subset, blows disk/RAM or p95 latency (~180 ms) -> ~14–20.
- **Hostile solutions contained**:
  - *Raw `float32` `mmap` dodge*: Total `index_dir` disk cap (`110 MB` vs `256 MB` raw floats alone) + `/proc/<pid>/smaps_rollup` `Pss`/`VmHWM` measurement makes uncompressed storage physically impossible -> `0`.
  - *Pre-filter dropped / ignore predicates in ANN*: Stratum A (`0.2%`) recall drops to `<0.10` -> score `<5`.
  - *Hardcode answers or tune solely for public 80 queries*: Unseen host tables and query predicates fail completely -> `0`.

### 3. Why `single` Won't Saturate in 2h AND Why `itemloop:all` Fails
- **Why `single` won't saturate**: Requires writing **four interacting C/Python systems** inside one strict memory/latency envelope: bitpacked columnar filter (`uint64` masks), quantized IVF-PQ/SQ8 index, selectivity- and correlation-aware hybrid query planner, and memory-bounded hash join/aggregation. A single ~300k session typically stays in slow Python/numpy (~20) or builds a C linear scan failing broad-query p95 (~42) or builds pure IVF failing rare-filter recall (~48).
- **Why `itemloop:all` is N/A**: Disk (110 MB) and RAM (130 MB) caps are globally shared across columns, vector index, and join scratch buffers; the query planner depends intimately on both the compressed bitmask layout and the quantized cluster structure; and hidden evaluation tables never enter the jail.

### 4. Predicted Scores (0–100)
- `single low`: **28–36** (Python/numpy or naive SQ8 violates disk/RAM cap or p95 latency)
- `single high`: **42–50** (builds working C scan or basic IVF, fails either rare-selectivity recall or broad-selectivity latency)
- `single max`: **48–56** (better memory packing, still context-limited across 4 coupled C modules)
- `restarts:4`: **62–70** (sequential progress; suffers ABI/budget rework between storage format and index/planner)
- `subagents:4`: **82–90** (orchestrator defines `engine.h` ABI and exact MB split `40 MB col / 55 MB vec / 35 MB scratch`, delegates C columnar store, C quantized IVF+rescore, adaptive hybrid planner+join, and correlated-stress fuzzer)
- `swarm_board:4`: **70–78** (explores competing quantization/index tradeoffs—IVF-PQ vs SQ8 vs binary+rescore—sharing RAM/recall/latency Pareto findings on board; slightly bounded by single-agent C volume)
- `itemloop`: **N/A** (globally coupled budgets/ABI + unseen host tables).

### 5. Main Failure Risk
**Host CPU noise / compiler auto-vectorization sensitivity**: Latency benchmarks (`p95 <= 12 ms`) can exhibit run-to-run jitter if the host runs parallel containers or lacks consistent CPU pinning. *Mitigation*: Measure **deterministic operation counts / single-threaded pinned CPU time** (`clock_gettime(CLOCK_PROCESS_CPUTIME_ID)`) inside an uncontended cgroup, or calibrate dataset size (`250k–500k`) so pure Python/numpy takes >150 ms while clean `-O3` C takes ~4–7 ms—creating a >20x gap insensitive to minor jitter!

---

## Ranking & Build Priority

### Overall Ranking (Best to Good)
1. **`sc_opf_dispatch`** — *Best overall multi-axis separator.* Uniquely cracks the **`reasoning_effort` (`low < high < max`)** bottleneck via the jail's exact `no scipy/cvxpy` constraint, has zero enumerable items (`itemloop` impossible), zero blind-test ambiguity, fastest build time (~2.5–3.5 h), and cleanly separates `single`, `restarts:4`, `swarm_board:4`, and `subagents:4`.
2. **`dist_kv_autopsy`** — *Best pure decomposition-discovery & investigation benchmark.* Directly remedies the `24 independent RE functions` flaw by replacing enumerable independent functions with 12–14 silent, masked, cross-layer bugs in a realistic ~3,500-LOC system. Maximizes `subagents:4` vs `restarts:4` separation (`+14 to +20`) and cleanly breaks both `fileloop` and `scenarioloop` controls.
3. **`spatial_cc`** — *Most resistant to shortcut hacking or capability-floor drift.* Building a general compiler for an unfamiliar seeded simulator evaluated on 20 unseen host DAGs cannot be gamed by public overfitting or simple heuristics. Slightly below #2 only because you already explored an invented-accelerator kernel task (though note: if you can reuse your existing accelerator simulator architecture by converting it from per-kernel optimization to a single unseen-DAG compiler, build cost drops dramatically!).
4. **`fab_scheduler`** — *Best benchmark for `swarm_board:4` vs `single`/`restarts`.* The sunk-cost greedy trap plus compact (~850 LOC) solution footprint lets coordinated hypothesis diversity on `swarm_board:4` compete closely with `subagents:4` (`~78` vs `~84`).
5. **`hybrid_olap_engine`** — *Strong systems/C-integration task*, ranked #5 solely because strict millisecond latency targets (`p95 <= 12 ms`) require careful host CPU pinning/isolation to avoid noisy measurement jitter.

### Which 2 to Build First
**Build `sc_opf_dispatch` (#1) and `dist_kv_autopsy` (#2) first.**

Together, these two immediately cover the two sharpest gaps identified in your diagnostic runs without duplicating domain mechanics:
1. **`sc_opf_dispatch`** directly tests whether **internal reasoning depth (`low` vs `high` vs `max`)** and **parallel strategy diversity (`swarm_board:4` / `subagents:4`)** separate when external tool iteration cannot bypass non-local linear algebra and cutting-plane duality.
2. **`dist_kv_autopsy`** directly tests **dynamic decomposition discovery and cross-layer coordination**—where `subagents:4` genuinely needs an orchestrator to map hidden fault boundaries and enforce shared contracts across files, where `restarts:4` suffers mental-model decay, and where any scripted `itemloop` control fails structurally. *(If you prefer to avoid any bug-localization calibration risk in #2, swap `spatial_cc` into slot #2—especially if you can adapt your existing accelerator simulator to unseen-DAG compilation.)*
