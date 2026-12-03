# Scaling Test-Time Compute for Autonomous Research

An empirical benchmark of test-time compute scaling methods on open-ended, verifiable, offline research tasks (reasoning + code only, **no turn caps or hidden token budgets**).

> **Status: Active Research in Progress** — Continuous sweeps running on DeepSeek V4.1 Flash 1017 (`ds/deepseek-flash`), with multi-task, swarm-architecture, and Pareto-frontier cross-model sweeps queued next.

## Methods Benchmarked
Each method scales along its own natural intensity axis, measured continuously along every run on **CAISI weighted tokens**, **actual InferHub spend**, **official list price**, and **active wall-clock time** (excluding host hidden-grading overhead):
1. **Reasoning Effort** (`low`, `high`, `max` under `X-InferHub-Reasoning-Mode: strict`)
2. **Plain `"Continue."`** ($K \in \{1, 2, 4, 8\}$ nudges after natural stopping)
3. **Fresh-Context Restarts** ($R \in \{2, 4, 8\}$ clean sequential sessions sharing only the git repo on disk)
4. **Elo-Ranked Idea Pre-Planning** — **Upfront** (`light`/`medium`/`heavy` Swiss pairwise tournament + crossover evolution) and **As a Tool** (`elo_brainstorm` invoked on demand)
5. **Hierarchical Subagents** (Orchestrator delegating to $N \in \{2, 4, 8\}$ parallel git-cloned worker subagents)
6. **Peer Swarms** ($N \in \{2, 4, 8\}$) across 5 coordination architectures:
   - `notalk` (independent Best-of-$N$ control)
   - `protocol` (Park et al. 2026 shared workspace + disconfirmation)
   - `msgboard` (Paradigm 3 / Codex-style self-organized Slack message board)
   - `rogue_board` (ExploitGym / `PHASEONE`-inspired Verified Artifact Registry + `CLAIM`/`HOLD`/`VETO`/`DISPROVED`/`ROLE` + `[GO]` broadcasts)
   - `rogue_board_rebase` (`rogue_board` + Paradigm 3 fresh-context rebasing onto breakthrough artifacts)

## Four Custom Open-Ended Research Evals (Offline `bwrap` Git Jail)
| Task | Domain | Structural Decomposability | Continuous Metric (0–100+) |
|---|---|---|---|
| `vliw_kernel` | 4-issue VLIW + 8-wide SIMD compiler scheduling | Tightly coupled | Log-speedup vs. scalar baseline & hardware roofline (held-out shapes/seeds) |
| `spectral_compress` | Lossless compression of 4 scientific/symbolic binary streams | Semi-decomposable | Compression gain over `lzma -6` on unseen seeds (no generator code exposed) |
| `circuit_synth` | Bounded-depth Boolean & GF(2) circuit synthesis (`G + 4D`) | Semi-decomposable (3 families) | Log-cost reduction on held-out matrices, S-boxes & arithmetic truth tables |
| `mini_db` | Crash-safe embedded SQL engine (parser, joins/windows, WAL, B+Tree) | Highly decomposable (4 modules) | 65 pts held-out ACID/SQL/torn-WAL tests + 35 pts continuous throughput |

## Preliminary Findings (Updated Live)

### 1. InferHub Route Audit: Interleaved `reasoning_content` Stripping
Before running full sweeps, we audited 19 InferHub routes with a 2-turn secret-code recall + token-delta probe ([`docs/data/reasoning_roundtrip_audit.json`](docs/data/reasoning_roundtrip_audit.json)):
- **`mv/` (Mistral Vibe)** strips `reasoning_content` (and `reasoning`) on multi-turn tool calls across both `mv/deepseek-v4-1-flash-1017` and `mv/zai-glm-5-3`, causing multi-turn amnesia and 158k-token repetitive reasoning loops.
- **`ds/deepseek-flash`** and **`alicn/deepseek-v4.1-flash-1017`** preserve 100% of interleaved reasoning (`recall=True`), as do `zai/glm-5.4` and `mm/MiniMax-M3.1-Flash`.
- **DeepSeek Turn-0 Quirk:** On `ds/deepseek-flash`, omitting `reasoning_content` on a trivial Turn-0 tool call (`reasoning_content=None`) permanently silences thinking for all subsequent turns in that tool chain; echoing `"reasoning_content": ""` keeps thinking active.

### 2. Wave 1 Ultra-Long-Horizon `circuit_synth` Curves (`ds/deepseek-flash`)
![Wave 1 circuit_synth continuous curves](docs/charts/wave1_circuit_synth_curves.png)

- **Textbook Paradigm 3 Speed-vs-Efficiency Flip (Even Under Ideal Collaboration):** In `swarm_rogue_board:4`, 4 peers spontaneously partitioned into orthogonal specialists (GF(2) linear, S-boxes, 8-bit arithmetic, XAG integrator), published 7 verified artifacts (`ART-1` → `ART-7`), caught a real Boolean-algebra bug (`XNOR(a,1)=a`) via a structured `DISPROVED` signal, and merged their modules to reach **78.7 hidden** fastest in wall-clock time (`t=1250s` to `3588s` on the speed frontier) — yet spent **2.05M weighted tokens (`$1.01` actual / `$2.76` list)** vs. single-agent `reasoning:high` replicates (`77.0 ± 1.3` hidden at `406k–722k` weighted tokens, `$0.16–$0.22` actual).
- **Zero Overfitting:** Public and held-out hidden scores track within ~0.5–1.5 points across all thinking methods.
- **Wave 2** is now running across all 4 tasks with neutral natural-stopping prompts (no "keep pushing forever" prompt coercion) so `"Continue."`, `restarts`, `elo`, `subagents`, and all 5 swarm architectures trigger and terminate naturally.
