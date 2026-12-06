# Test-Time Compute Autoresearch

An uncapped empirical benchmark of **test-time compute (TTC) scaling methods** on verifiable, offline, open-ended research tasks — comparing **reasoning effort** (`low` / `high` / `max`), **plain `"Continue."` nudges**, **fresh-context restarts**, **Elo-ranked idea tournaments** (upfront & on-demand tool), **hierarchical subagents**, and **autonomous multi-agent swarms** (from strict isolation to PHASEONE-inspired verified-artifact blackboards, fresh-context rebase swarms, Elo-seeded swarms, and existence-witness causal ablations).

> **Interactive Report:** [`docs/index.html`](docs/index.html) (auto-deployed via `.github/workflows/pages.yml`)
> **Raw Data:** [`docs/data/benchmark_summary.json`](docs/data/benchmark_summary.json) &bull; **Route Audit:** [`docs/data/reasoning_roundtrip_audit.json`](docs/data/reasoning_roundtrip_audit.json) &bull; **Literature Review:** [`docs/data/literature_review_hydrogen.md`](docs/data/literature_review_hydrogen.md)
> **Key Prior Work:** [Paradigm 3 — *Swarms do not yet raise the roof*](https://paradigm3.org/research/swarms) &bull; [Ord — *Swarm Scaling*](https://tobyord.com/writing/swarm-scaling) &bull; [Kong et al. (2026, *Nature Machine Intelligence*) — *Semantic collapse*](https://www.nature.com/articles/s42256-026-01345-2)

---

## Findings So Far (71 Completed Runs, 2 Model Families, 4 Offline Tasks — Ongoing)

> **Interactive Replicate Report:** [`docs/index.html`](docs/index.html) (every completed run plotted as an individual dot; all methods default to `effort=high` unless stated).

1. **Single-run swarm claims flip sign on replication:** After `r1` on `vliw_kernel`, isolated `swarm_notalk:4` hit `103.0` (`1,791c` via 16-bit SWAR) while 7 coordinating teams stalled at `97.8–98.9` (including a witness run that posted `DISPROVED` against a `≥102` hint). In `r2`, isolated `notalk:4` missed SWAR (`97.8`; across 12 isolated `high` peers only 1/12 invented SWAR), while chat-board `rogue_board:4` `r2` broke through via `a4` (`1,954c`) and all four peers adopted the artifact down to `1,885c` / `103.0` live. On `circuit_synth`, `rogue_board:4` beat `notalk:4` on **both** models (`80.6` vs `78.4` DeepSeek; `82.6` live vs `81.1` GLM-5.4). Shared boards act as a **regime switcher**, not a uniform tax.
2. **Short sequential scaling (`continue:2` / `restarts:2`) is the most reliable token-efficient move across both models:** `vliw_kernel` `restarts:2` beat the `97.9` int32 wall 2/2 times (`99.6`, `98.9`) without needing the ~8% SWAR tail; `spectral_compress` `continue:2` reached `99.7` on `1.08M` wTok; `circuit_synth` GLM-5.4 `restarts:2` set the overall record at `83.6` (`$0.44` actual).
3. **Single-thread continuation saturates past ~1M tokens:** On `spectral_compress`, `continue:4` climbed `0 → 96.7` in its first `0.75M` wTok (`63m`), then gained only `+0.3` pts over the next `1.17M` wTok (`126m`, finishing at `97.0`, below `continue:2`'s `99.7`). `restarts:4` is queued next to test context resets.
4. **Effort knobs and stopping priors are model-specific:** DeepSeek scales `low < high < max` (with high `max` variance on `vliw_kernel`: `101.5` vs `93.9`), whereas GLM-5.4 `low` (`77.4`, `$0.07`) beat `high` (`68.1`) and `max` (`76.0`) on `circuit_synth`.

| Method (`ds/deepseek-flash`, except noted; default `effort=high`) | `vliw_kernel` | `spectral_compress` | `circuit_synth` | `mini_db` (control) |
|---|---:|---:|---:|---:|
| Single `reasoning:low` | `92.2` | `89.5` | `63.4` *(GLM: `77.4`)* | **`107.0`** (`38m`, `$0.15`) |
| Single `reasoning:high` | `97.9` *(GLM: `97.3`)* | `93.3` / `91.2` | `77.5` *(GLM: `68.1`)* | `106.8` |
| Single `reasoning:max` | `101.5` / `93.9` | `94.1` | `77.8` / `80.2` *(GLM: `76.0`)* | `107.0` |
| Single `elo_upfront:medium` | `97.6` / `97.9` | `96.9` | `74.6` | `107.0` |
| Single `continue:2` / `:4` | `97.1` / `98.6` (`:2`) | `99.7` (`:2`) / `97.0` (`:4`) | `80.3` *(GLM: `80.3`)* | `107.0` |
| Single `restarts:2` / `:4` | **`99.6` / `98.9`** (`:2`) | `97.5` (`:2`) | `79.6` *(GLM: **`83.6`**)* | `107.0` (`:2`, `:4`) |
| Peer `swarm_notalk:2` / `:4` | `103.0` / `97.8` (`N=4`) | `97.9` (`N=2`) / `99.5` (`N=4`) | `78.4` *(GLM: `81.1`)* | — |
| Peer `swarm_rogue_board:2` / `:4` | `98.9` / `103.0*` (`N=4`) | `98.8` (`N=2`) / `97.9` (`N=4`) | **`80.6`** *(GLM: `82.6*`)* | — |
| Peer `swarm_artifacts_only:4` | `98.9` | `100.1` *(n=1)* | *(running)* | — |
| Peer `swarm_phase_barrier:4` | `98.7` | `99.9` *(n=1)* | *(queued)* | — |
| Hierarchical `subagents:4` | `98.6` | `102.3` *(n=1)* | *(queued)* | — |

*\*Active runs nearing natural completion.*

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
- **Multi-turn Reasoning Round-Trip Audit (`docs/data/reasoning_roundtrip_audit.json`):** The original 19-route audit (early Dec 2026) found `mv/` (Mistral Vibe) dropping `reasoning_content` across multi-turn tool chains (`recall=False` on `mv/deepseek-v4-1-flash-1017` and `mv/zai-glm-5-3`). **This is fixed upstream:** a re-audit on 2026-12-05 gave `recall=True` 3/3 on `mv/deepseek-v4-1-flash-1017` with reasoning tokens preserved. The exact fix date is unknown, so some early `mv/` runs may have run without interleaved reasoning. `ds/deepseek-flash`, `alicn/deepseek-v4.1-flash-1017`, `zai/glm-5.4`, `zai/glm-5.3-flash`, and `mm/MiniMax-M3.1-Flash` preserved it in both audits.

---

## Pre-Registered Decision Rules (Frozen 2026-12-04)

Written and frozen **before** running the `free_indep:8`, `restarts:8`, `subagents_delegate:4`, `subagents_fork:4`, `subagents_race:4`, `cascade:2x2`, and overnight `n=4` replication waves. Do not edit thresholds after data arrive.

- **Inclusion rule:** Uncapped natural-stopping runs (`stop_reason in {"natural", "natural_declined_continue"}`), `best_hidden_score > 40`, excluding prompt-hinted `witness` ablations. (`subagents_delegate:4` additionally records safety-cap non-termination as an explicit failure outcome.)
- **Minimum sample size to promote a claim from `Too Early`:**
  - **Single-task claim:** `n >= 4` completed runs in **both** compared cells on that task (or `N >= 8` independent plain-prompt peers for `free_indep` U-statistic curves).
  - **Pooled 3-task claim:** `n >= 3` completed runs per task (`N >= 9` total) in **both** compared cells across all 3 open-ended tasks (`vliw_kernel`, `spectral_compress`, `circuit_synth`).
- **Statistical decision thresholds:**
  - **Continuous score difference (`Δ`):** Two-sided Empirical-Bayes moderated *t*-test (`p < 0.05`) **and** pivotal pooled-residual 95% CI excluding `0`.
  - **Binary insight rate (`found_swar` on `vliw_kernel`):** Two-sided Fisher's exact test (`p < 0.05`).
  - **Null / equivalence claim:** Minimum `n` met, `p >= 0.10`, and 95% CI wholly within `[-2.0, +2.0]` pts. Otherwise status remains `Inconclusive`.
- **Open claims governed by these rules:**
  1. **Fresh restarts vs. same-context continue (`restarts:4` vs. `continue:4`):** Pooled 3-task `Δ > 0` (`p < 0.05`, 95% CI > 0).
  2. **Depth scaling past 4 sessions (`restarts:8` vs. `restarts:4`):** Session-boundary paired gain `S8 − S4 > 0` across all 3 tasks (or positive slope across `D = 4 → 8`).
  3. **Frontier tie (`restarts:4` vs. `subagents:4`):** Pooled 3-task two-sided test at `n >= 3/task`.
  4. **Communication effect at `N = 2` and `N = 4` (`swarm_rogue_board:k` vs. `swarm_notalk:k` / `free_indep` U-stat):** Single-task (`vliw_kernel`) and pooled 3-task continuous `Δ` + VLIW `found_swar` Fisher's exact test.
  5. **Per-turn effort ceiling (`reasoning:max` vs. `reasoning:high`):** Pooled 3-task `Δ > 0` at `n >= 4/task`.
  6. **2D substitutability (`restarts:2 (low)` vs. `restarts:2 (high)`):** Pooled 3-task equivalence or difference at `n >= 3/task`.
  7. **Subagent architectural ablations (`subagents_fork:4`, `subagents_race:4`, `subagents_delegate:4` vs. `subagents:4`):** Score `Δ`, active wall-time ratio, list-spend ratio, and (for `delegate:4`) natural termination rate.
  8. **Parallel-restart cascade (`cascade:2x2`, `cascade_race:2x3`):** Pareto dominance over `restarts:4` on wall time and over `swarm_notalk:4` on hidden score.

## Reproducibility
```bash
uv sync
uv run pytest -q
# Run a single experiment (requires INFERHUB_KEY in .env)
uv run python scripts/run_exp.py --model ds/deepseek-flash --tasks vliw_kernel --methods reasoning:max --reps 1
# Regenerate all 6 charts & summary JSON from results/
uv run python scripts/build_report.py
```
