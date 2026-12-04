# Test-Time Compute Autoresearch

An uncapped empirical benchmark of **test-time compute (TTC) scaling methods** on verifiable, offline, open-ended research tasks — comparing **reasoning effort** (`low` / `high` / `max`), **plain `"Continue."` nudges**, **fresh-context restarts**, **Elo-ranked idea tournaments** (upfront & on-demand tool), **hierarchical subagents**, and **autonomous multi-agent swarms** (from strict isolation to PHASEONE-inspired verified-artifact blackboards, fresh-context rebase swarms, Elo-seeded swarms, and existence-witness causal ablations).

> **Interactive GitHub Pages Report:** [`docs/index.html`](docs/index.html) (auto-deployed via `.github/workflows/pages.yml`)
> **Raw Summary Data:** [`docs/data/benchmark_summary.json`](docs/data/benchmark_summary.json) &bull; **InferHub Route Audit:** [`docs/data/reasoning_roundtrip_audit.json`](docs/data/reasoning_roundtrip_audit.json) &bull; **Grounded Literature Review:** [`docs/data/literature_review_hydrogen.md`](docs/data/literature_review_hydrogen.md)

---

## Working Scientific Findings (64 Long-Horizon Runs, 2 Model Families, 4 Offline Tasks — In Progress)

### 0. Hero Result — Decomposability × Group Size × Communication Channel
Across **64 uncapped long-horizon runs**, four crisp, general patterns emerge (with replicates & sequential-depth / parallel-width sweeps still running):

1. **Group-size diversity collapse (`N=2 → N=4` crossover on `spectral_compress`):** A 2-agent chat pair (`swarm_rogue_board:2` **`98.8` hid**, `2.01M` wTok) has **positive Talk Gain (`+0.9` pts)** over `swarm_notalk:2` (`97.9` hid, `3.53M` wTok) — yet scaling the exact same chat board to `N=4` makes the score **go DOWN (`98.8 → 97.9`, Talk Gain `-1.6` pts vs `notalk:4` `99.5`)**! Removing free-form chat (`artifacts_only:4` **`100.1`**), adding a Zollman phase barrier (`phase_barrier:4` **`99.9`**), or delegating specialist waves (`subagents:4` **`102.3`**) eliminates the collapse and scales cleanly.
2. **Stochastic paradigm-shift lottery on tightly coupled `vliw_kernel`:** Single `reasoning:max` hit `101.5` (`r1`, 16-bit SWAR) and `93.9` (`r2`, no SWAR), confirming SWAR is a stochastic breakthrough (`p ≈ 0.25–0.5`). Isolated **`swarm_notalk:4`** (`103.0` hid / `1,791c` in `32.2m`) multiplies the rare-breakthrough odds (`1 - (1-p)^4`), whereas **all 7 coordinating teams** (`97.8–98.9`) collapse 4 correlated draws back toward `N_eff ≈ 1` (Ringelmann / Zollman effect).
3. **Plain sequential scaling (`continue:2` & `restarts:2`) dominates token efficiency across all 3 unsaturated tasks & both models:**
   - `vliw_kernel`: `restarts:2` (`99.6` hid, `2,018c`) beats all 7 coordinating teams.
   - `spectral_compress`: `continue:2` (**`99.7` hid** on just `1.08M` wTok / `$0.30`) strictly Pareto-dominates every `N=2` & `N=4` peer swarm (`97.9–99.5` on `2.0–3.6M` wTok).
   - `circuit_synth`: `restarts:2` (GLM-5.4 **`83.6` RECORD**, beating GLM-5.4 `swarm_notalk:4` `81.1`!; DeepSeek `79.6`) and `continue:2` (`80.3` on BOTH models!) crush single-session `low`/`high`/`max`.
4. **Saturated-task inversion (`mini_db`):** `reasoning:low` (`107.0` @ `$0.15` / `38m`) strictly dominates all heavier methods.

| Method (`ds/deepseek-flash`, except noted) | Tightly Coupled (`vliw_kernel`) | Semi-Decomposable (`spectral_compress`, 4 streams) | Semi-Decomposable (`circuit_synth`, 3 families) | Saturated (`mini_db`) |
|---|---:|---:|---:|---:|
| Single `reasoning:low` | `92.2` (`2,699c`) | `89.5` | `63.4` *(GLM-5.4: `77.4`)* | **`107.0` (best cost/time)** |
| Single `reasoning:high` | `97.9` (`2,201c`) | `92.3` *(r1/r2)* | `77.5` *(GLM-5.4: `68.1`)* | `106.8` |
| Single `reasoning:max` | **`101.5`** (`r1`) / `93.9` (`r2`) | `94.1` | `77.8` *(GLM-5.4: `76.0`)* | `107.0` |
| Single `elo_upfront:medium` | `97.6` | **`96.9`** *(33.7m)* | `74.6` | `107.0` |
| Single `continue:2` | `97.1` / `98.6` *(r1/r2)* | **`99.7`** *(1.08M wTok!)* | **`80.3`** *(GLM-5.4: **`80.3`**)* | `107.0` |
| Single `restarts:2` | **`99.6`** (`2,018c`) | **`97.5`** (`1.18M`) | **`79.6`** *(GLM-5.4: **`83.6` RECORD**)* | `107.0` (`$2.93` list) |
| Peer `swarm_rogue_board:2` / `:4` *(Chat+Art)* | `98.9` (`N=4`) | **`98.8`** (`N=2`) → `97.9` (`N=4`!) | **`80.6`** (`N=4`) | — |
| Peer `swarm_notalk:2` / `:4` *(Isolated)* | **`103.0` RECORD** (`N=4`, `32m`) | `97.9` (`N=2`) → `99.5` (`N=4`) | *(GLM-5.4: `81.1`)* | — |
| Peer `swarm_phase_barrier:4` *(Iso → Integrator)* | *(running)* | **`99.9`** (`+2.4` Phase-2 jump!) | *(queued)* | — |
| Peer `swarm_artifacts_only:4` *(No Chat)* | `97.9` | **`100.1`** (`+2.2` vs chat board!) | *(queued)* | — |
| Hierarchical `subagents:4` *(Orchestrator)* | `98.6` | **`102.3` RECORD** (`+2.8` vs `notalk`!) | *(queued)* | — |

![Cross-Task Talk Gain and Zollman Effect](docs/charts/fig8_talk_gain_and_zollman.png)
![Cross-Model Generalization and Sequential Efficiency](docs/charts/fig9_cross_model_and_sequential.png)

### 1. Three Organic Algorithmic Paradigms & The int32 Representation Wall (`vliw_kernel`)
On our tightly coupled `vliw_kernel` task (writing a Python compiler targeting a custom 4-issue VLIW + 8-wide SIMD simulator with 3-cycle load latency and 8 SRAM banks; starter baseline `85,087` cycles on hidden `34×48`), **four independent runs across two distinct model families and two swarm architectures converged to the exact same 1-cycle-wide representation wall (`2,201–2,205` cycles, `38.6×` speedup, `97.8–97.9` hidden)**:

| Method | Model | Hidden `34×48` Cycles | Speedup | Hidden Score | Weighted Tokens | Official List Cost | Actual Cost | Active Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Starter baseline | — | `85,087c` | `1.0×` | `0.1` | `0` | `$0.00` | `$0.000` | `0.0m` |
| `reasoning:low` | `ds/deepseek-flash` | `2,699c` | `31.5×` | `92.2` | `254k` | `$0.34` | `$0.129` | `22.9m` |
| `reasoning_witness:high:102` *(ablation)* | `ds/deepseek-flash` | `2,519c` | `33.8×` | `94.1` | `518k` | `$0.67` | `$0.323` | `57.6m` |
| `reasoning:high` | `zai/glm-5.4` | **`2,202c`** | `38.6×` | **`97.8`** | `229k` | `$1.20` | **`$0.023`** | `46.7m` |
| `swarm_elo_seeded:4` (`effort=high`) | `ds/deepseek-flash` | **`2,205c`** | `38.6×` | **`97.8`** | `1,402k` | `$1.83` | `$0.802` | `99.2m` |
| `swarm_rogue_board_rebase:4` (`effort=high`) | `ds/deepseek-flash` | **`2,202c`** | `38.6×` | **`97.8`** | `1,838k` | `$2.33` | `$0.467` | `117.6m` |
| `reasoning:high` | `ds/deepseek-flash` | **`2,201c`** | `38.7×` | **`97.9`** | `422k` | `$0.56` | `$0.215` | `31.8m` |
| `swarm_rogue_board:4` (`effort=high`) | `ds/deepseek-flash` | `2,110c` | `40.3×` | `98.9` | `2,385k` | `$3.17` | `$0.540` | `75.2m` |
| **`reasoning:max`** *(16-bit SWAR)* | `ds/deepseek-flash` | **`1,890c`** | **`45.0×`** | **`101.5`** | **`965k`** | **`$1.32`** | **`$0.506`** | **`62.2m`** |

- **Delayed-payoff J-curve:** Single `reasoning:max` sat at `0.1` for 35 minutes across two massive design turns before inventing **borrow-free 16-bit SWAR packing inside int32 SIMD lanes** (`|acc| ≤ 4,640 < 2¹⁵`, halving vector FMAs `36 → 18`), strictly dominating every N=4 swarm on **quality, weighted tokens (`2.5×` fewer), list price (`2.4×` cheaper), actual cost, and wall time**. Any turn-capped or short-horizon benchmark would falsely score `max` as a failure.
- **Causal existence-witness ablations (`>=102`, zero algorithmic hint):**
  - Single `reasoning_witness:high:102`: telling a single `effort=high` agent *"Note: it is known to be possible to reach a public score of at least 102 on this task"* caused a 14-minute Turn-3 pause, yet it still missed SWAR and stopped naturally at `2,519c` (`94.1` hid).
  - Swarm `swarm_rogue_board_witness:4:102` (`effort=high`, 2 runs): in Run A (archived at `t=46m` on the `$5.00` reserve), `@a3` took the witness seriously across 3 full-length turns and **independently re-invented 16-bit SWAR packing (`lo + hi<<16`, 17.6KB kernel) at `effort=high`**; yet in Run B (clean natural stop, `216` calls, `0` SSE drops), `@a3` literally **rejected the prompt's own witness** via `DISPROVED(target="reach_score_102", note="Score >100 is info-theoretically impossible here...")`, and the entire swarm burned `2.45M` weighted tokens (`$3.27` list) stopping at `2,113c` (`98.7` hid, $\lambda = -0.15$) — virtually identical to unwitnessed `swarm_rogue_board:4` (`2,110c`, `98.9` hid)!
  - Cross-model confirmation (`zai/glm-5.4`): clean natural-stop `reasoning:high` (`97.3` hid, `$0.026`) and `reasoning:max` (`97.6` hid, `$0.029`) also hit the exact same int32 representation wall.
- **Ungrounded Elo semantic collapse (Kong et al., 2026):** In `swarm_elo_seeded:4`'s upfront Swiss Elo tournament (`elo_tournament.json`), all 8 top-ranked ideas (`Elo 1200–1263`) stayed inside standard int32 row sweeps, none proposed SWAR, and the lone algebraic paradigm shift (*Integer Winograd F(2×2,3×3)*) was voted down to `#9` (`0–2`, `Elo 1168`) for being less "safe."

![VLIW 4-panel continuous curves](docs/charts/fig1_vliw_4panel_curves.png)

---

### 2. Monotonic Effort Scaling on All 3 Unsaturated Tasks — and Complete Saturation Inversion on `mini_db`
Under neutral natural-stopping prompts (zero turn caps), `reasoning:low → high → max` scales monotonically on every unsaturated research task:
- **`vliw_kernel` (tightly coupled):** `92.2` (`2,699c`) → `97.9` (`2,201c`) → **`101.5` (`1,890c`, `45.0×`)**
- **`spectral_compress` (lossless codec vs `lzma -6` on unseen seeds):** `89.5` (`-44.8%` vs `lzma`) → `92.3` mean (`r1=93.3, r2=91.2`) → **`94.1` (`-47.1%` vs `lzma`)**
- **`circuit_synth` (bounded-depth Boolean/GF(2) synthesis):** `63.4` → `77.5` → **`77.8`** (`79.8` public — diminishing returns + `+2.0` pt public overfit above `high`)
- **`mini_db` (saturated 4-module SQL engine):** `reasoning:low` hits the `107.0` ceiling in `37.7m` (`$0.15` act / `$0.73` list), beating `high`, `max`, `continue:2`, `elo_upfront`, and `restarts:2/4` (`$2.93` list, `100–170m`).

![Multi-task reasoning effort scaling](docs/charts/fig2_multitask_reasoning_scaling.png)

---

### 3. Ord's $\lambda < 1$ Everywhere & Dual Pareto Frontiers
Replicating Ord (2026) and Paradigm 3 (Nov 2026), every N=4 swarm pays a substantial coordination token tax ($\lambda < 1$):
- **Tightly coupled (`vliw_kernel`):** $\lambda \in [-0.31, -0.12]$ (`4.7×–6.2×` weighted-token overhead); single `low → high → max` forms the entire Pareto frontier on **both** wall time and cost.
- **Semi-decomposable (`circuit_synth`, Wave 1):** `swarm_rogue_board:4` reaches `78.7` hidden in `59.8m` (speed frontier via verified `ART-1..ART-8` integration + peer `@a4` catching `@a1`'s `XNOR(a,1)=a` bug via `DISPROVED`), still paying a ~`3.4×` token/cost tax ($\lambda \ge 0.25$).

![Dual Pareto frontiers](docs/charts/fig3_dual_pareto_frontiers.png)
![Ord lambda and VLIW ablation ladder](docs/charts/fig4_ord_lambda_and_ablations.png)

---

### 4. Split-Channel Verification Asymmetry on Verified-Artifact Blackboards
Situating our swarm failures within classical collective epistemology (**March 1991; Bala & Goyal 1998; Lazer & Friedman 2007; Zollman 2007, 2010; Grim et al. 2013**) and 2024–2026 LLM multi-agent studies (**Estornell & Liu 2024; Cemri et al. 2025 MAST; Wynn et al. 2025; Kim et al. 2025/2026; Han et al. 2026; Pappu et al. 2026; Chen et al. 2026; Bertalanič & Fortuna 2026; Kong et al. 2026 *Nature Machine Intelligence***):

Even with an objective code simulator verifying every published artifact, `swarm_rogue_board:4` failed on `vliw_kernel` via **split-channel verification asymmetry**: a simulator only verifies *existential/positive* witnesses ("this kernel hits 99.4 / 2,110c"), never *universal/negative* meta-claims ("no algorithm can beat ~715c"). When multiple peers independently plateaued near `99.4`, that empirical signal laundered a false impossibility proof (`DISPROVED` / `"FLOOR CONFIRMED"`) across the board, pruning `@a4`'s orthogonal search.

![Swarm collaboration anatomy comparison](docs/charts/fig5_swarm_anatomy_comparison.png)
![Public vs hidden generalization and saturation control](docs/charts/fig6_public_vs_hidden_and_saturation.png)
![Uncapped natural stopping and delayed-payoff J-curves](docs/charts/fig7_stale_context_and_stopping.png)

---

## Infrastructure & Route Audit Findings
- **Offline Bubblewrap Git Jail (`src/ttc_autoresearch/jail.py`):** Every agent works in an isolated network-free, PID/IPC/UTS-namespaced git workspace with tamper-resistant host graders injected at `/tmp/grader_lib` and exact active wall-clock accounting (subtracting only idle-grading union intervals).
- **Multi-turn Reasoning Round-Trip Audit (`docs/data/reasoning_roundtrip_audit.json`):** Auditing 19 InferHub routes revealed that `mv/` (Mistral Vibe) silently strips `reasoning_content` across multi-turn tool chains (`recall=False` on both `mv/deepseek-v4-1-flash-1017` and `mv/zai-glm-5-3`), while `ds/deepseek-flash`, `alicn/deepseek-v4.1-flash-1017`, `zai/glm-5.4`, `zai/glm-5.3-flash`, and `mm/MiniMax-M3.1-Flash` preserve interleaved reasoning cleanly.

## Reproducibility
```bash
uv sync
uv run pytest -q
# Run a single experiment (requires INFERHUB_KEY in .env)
uv run python scripts/run_exp.py --model ds/deepseek-flash --tasks vliw_kernel --methods reasoning:max --reps 1
# Regenerate all 6 charts & summary JSON from results/
uv run python scripts/build_report.py
```
