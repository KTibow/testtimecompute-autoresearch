# Open-Ended Research Benchmark Suite for Agent Swarms

## Executive Overview & Core Design Thesis

Your empirical findings diagnose the central failure mode of current multi-agent benchmarks:
- **Decomposable item lists** reward fresh context, so a scripted loop matches an LLM orchestrator.
- **Single tightly-coupled artifacts** (e.g., a compiler) create edit collisions, so restarts tie swarms.
- **Readable source code or full local checks** saturate in under an hour via code reading or hill-climbing.
- **Unstructured 12-agent chat swarms** on open-ended research suffer from *herd convergence* on the obvious baseline and *slip-up contagion* (unverified claims/bugs polluting the shared board).

To test whether a swarm architecture genuinely beats `single`, `restarts x4`, `scripted loop`, and `orchestrator+subagents x4` under one fixed cheap model (**DeepSeek V4.1 Flash** in an offline **Python 3.12 + numpy + gcc** sandbox), every task below is engineered around four structural properties:

1. **Multi-Lead Orthogonality + Residual Masking ("Peeling the Onion"):** Each world contains **1 obvious lead** (giving ~35–42/100) and **3–4 rare non-obvious leads** buried behind **14–18 realistic dead ends**. The non-obvious leads live in *different analytical modalities* (or are masked in global averages until higher-variance effects are peeled off). Independent `restarts x4` can at best take `max` over trajectories (finding 0–1 non-obvious leads, ceiling ~60–68); only sharing **verified partial discoveries** lets a team combine all 4 leads (~82–92).
2. **Immunity to Scripted Brute-Force Loops:** Blind tabular GBDTs/MLPs/grid sweeps fail via planted distribution shift, non-local waveform invariants (phase-independent integrals, frequency-normalized FFT ratios), trace-tree/clock-skewed relational joins, or tight experiment budgets paired with high-dimensional diagnostic traces.
3. **Honest Partial Local Signal:** Agents receive either (a) a clean local validation split matching the *in-distribution* subset of the hidden test (plus unlabeled shifted previews), or (b) a tight **budgeted experiment API** running behind an opaque host-side Unix socket daemon so nothing can be read or disassembled.
4. **Flash-Calibrated Capability Floor:** Every planted discovery is solvable in 5–30 lines of clean `numpy` once an agent inspects the right slice, residual, trace tree, or spectral plot—no PhD-only math or `scipy`/`torch` dependencies.

### Summary Comparison & Build Ranking

| Rank | Task ID | Domain | Public Signal | Winning Swarm Design | `single` | `restarts x4` | `scripted loop` | `orch + sub x4` | `isolated x4` | `board x4` (naive / structured) | Est. Build Time |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`calib-shift`** | Bayesian detector calibration under compound shift | Static logs + `val_local` + `deploy_unlabeled` | Diverse priors + slice-verified ledger | 45 | 58 | 36 | 62 | 66 | 52 / **88** | 1.5–2.5h |
| **2** | **`catalyst-lab`** | Reactor yield & kinetics discovery | 180 messy logs + **90 budgeted experiments** | Island evolution + budget/finding ledger | 44 | 61 | 42 | 63 | 68 | 54 / **86** | 2.5–3h |
| **3** | **`material-fatigue`** | Cyclic waveform & OOD fracture law discovery | Static waveforms + `val_local` + `extrap_unlabeled` | Partitioned modalities + feature ledger | 41 | 56 | 34 | 59 | 64 | 50 / **84** | 2–2.5h |
| **4** | **`microgrid-dispatch`** | Sequential storage/tariff policy discovery | 365-day logs + **40 budgeted episodes** | Island evolution + verified sub-models | 39 | 57 | 43 | 58 | 65 | 49 / **83** | 3–3.5h |
| **5** | **`metric-autopsy`** | Multi-table system regression root-causing & mitigation | 72h messy traces + **16 budgeted canary replays** | Partitioned table lenses + falsification gate | 36 | 54 | 31 | 57 | 62 | 46 / **82** | 3.5–4.5h |

*(All predicted scores are expected means on `[0, 100]` for DeepSeek V4.1 Flash; see each task for bimodal mode breakdowns. Notice `board x4 (naive)` denotes 4 identical agents chatting freely without verification/prior rules, whereas `board x4 (structured)` uses the task-matched swarm design.)*

> **Build First (Top 2):**
> 1. **`calib-shift`** — Zero new harness infrastructure (pure static `.npz` files), directly rebuilds your real Bayesian calibration-in-bits use case with exact oracle bounds and anti-slip-up structure.
> 2. **`catalyst-lab`** — Cleanest, fastest, lowest-noise test of *active budgeted experimentation* and multi-island synthesis. *(If you want your first two tasks to require zero host IPC daemon, swap #2 for **`material-fatigue`**, which is also 100% static `.npz` files.)*

---

## Shared Harness Pattern (No Code-Reading Leaks)

- **Static-Data Tasks (`calib-shift`, `material-fatigue`):** A host script `generate.py --seed S` writes `train`, `val_local`, and unlabeled shifted preview files into the sandbox workspace, while writing `test_hidden` + `oracle_ref` strictly to host-only storage. `eval_local.py` evaluates only aggregate metrics on `val_local` (printing **no** per-slice spoilers).
- **Budgeted-Experiment Tasks (`catalyst-lab`, `microgrid-dispatch`, `metric-autopsy`):** **Never** ship the simulator as readable Python or a local stripped ELF inside the sandbox (`strings`/`objdump` or disassembly defeats isolation). Instead, run a ~60-line host-side `socketserver.UnixStreamServer` bound to a mounted socket (e.g., `/run/sim_api.sock`, newline-delimited JSON) that holds the seeded simulator and atomically decrements the run budget. Inside the sandbox, `client.py` only talks to the socket.

---

## Task 1: `calib-shift` — Bayesian Detector Calibration Under Compound Shift

### 1. Framing
A security/fraud team runs an ensemble anomaly detector emitting three raw sub-scores `(s0, s1, s2)` plus 14 telemetry/context columns across 6 historical labeled days (`day_1..day_6`) and 3 *unlabeled* recent deployment batches (`deploy_1..deploy_3`). They know the detector is poorly calibrated in bits when deployed to new client versions, bursty queue depths, and changing attack base rates, and past ad-hoc recalibrations suffered catastrophic tail false-positive blowups. The goal is to build `calibrate.py`, producing calibrated probabilities $P(Y=1 \mid X, \text{batch})$ that remain sharp and honest in log-loss (bits) under simultaneous label shift, covariate/sensor shift, and tail artifact bursts.

### 2. World / Data Generation from `seed`
`rng = np.random.default_rng(seed)` randomizes all thresholds, scale factors, affected categorical values, and batch base rates so nothing can be hardcoded across seeds.

* **Dataset structure:**
  * `train` (12,000 rows, `day_1..day_5`, $\pi \approx 0.08$, `client_version = v_old` 98% / `v_new` 2%, `queue_depth > th_q` in 3% of rows).
  * `val_local` (3,000 rows, `day_6`, $\pi \approx 0.10$, `v_new` 8%, `queue_depth > th_q` in 6%).
  * `deploy_unlabeled` (10,000 unlabeled rows across 3 batches showing shifted marginals: $\pi \in \{0.02, 0.28, 0.15\}$, `v_new` 35–60%, `queue_depth > th_q` 25–40%).
  * Hidden splits `H1..H4` (20,000 rows total).
* **Planted Leads (1 obvious + 4 non-obvious, rare/masked):**
  * **Lead 0 (Obvious — Raw Score Sigmoid Calibration):** `s0, s1, s2` follow class-conditional Gaussians/logits with an arbitrary nonlinear monotone warp and wrong base-rate offset. Standard logistic/Platt calibration fits `train` well.
  * **Lead 1 (Non-Obvious — Batch Label/Prior Shift):** Across deployment batches, the true prevalence $\pi_b = P(Y=1 \mid \text{batch}=b)$ varies from `0.015` to `0.34`, while conditional score distributions (once Leads 2–4 are corrected!) remain invariant per batch. Recoverable via 1D EM / BBSE against `deploy_unlabeled` and test batches.
  * **Lead 2 (Non-Obvious — Firmware Scale Shift + Queue-Depth Compression):** A randomly chosen `client_version` (`v_new`, only 2% of `train` and 8% of `val_local`) scales `s0` and `s1` around baseline by $\alpha \in [1.55, 1.95]$. Simultaneously, when `queue_depth > th_q` (rare 3% in `train`, 6% in `val_local`, 35% in `H3`), buffer saturation shifts *negative* `s0` upward by $\Delta_q \in [1.1, 1.8]$ and compresses upper tail variance—breaking naive EM! Both signatures barely nudge aggregate `val_local` log-loss (`~0.012` bits), hiding them from aggregate hill-climbing, yet stand out sharply when inspecting per-version / high-queue `val_local` and `deploy_unlabeled` conditional histograms.
  * **Lead 3 (Non-Obvious — Heavy-Tail Retry-Storm False Positives):** ~5% of negatives in `train` (20% of negatives in `H4`) occur during a clock-skewed retry burst (`retry_count >= k_r` AND `|clock_skew_ms| > tau_c`, randomized per seed), injecting an extreme right-tail artifact component $s_0 \sim \mathcal{N}(\mu_1 + 1.5, 0.9^2)$ that *exceeds* typical true positives! Standard Platt/logistic extrapolation predicts $\hat{p} \approx 0.9999$, losing `10–15` bits per artifact FP. Correcting requires modeling a heavy-tailed / mixture FP likelihood or regime-conditioned asymptotic probability cap $p \le 1 - \epsilon_{\text{art}}(x)$.
  * **Lead 4 (Non-Obvious — Correlated Sub-Detector Echo/Staleness):** On a specific `device_tier` when `payload_bytes < B_min` (~4% of `train`, 30% of `H3`), sub-detector `s2` silently fails over to a noisy echo `0.95 * s0 + 0.05 * eps`. Models trusting `s0 + s1 + s2` double-count `s0` and become dangerously overconfident; detectable via subgroup correlation `corr(s0, s2)`.
* **Dead Ends (16):**
  * 10 spurious metadata columns (`region`, `asn_bucket`, `ua_family`, `session_entropy`, `tls_cipher`, `tcp_window_bucket`, `referrer_class`, `ip_prefix_len`, `hour_local`, `header_count`) generated with a temporary historical correlation with $Y$ across `day_1..day_6` that **reverses or vanishes** in `H2..H4` (memorizing them *improves* `val_local` slightly by ~0.006 bits while hurting `H2/H3` by +0.08 bits!).
  * Apparent `hour_utc` periodicity purely confounded by `queue_depth`.
  * Overfitted fine-grained isotonic / histogram bins (catastrophic 0/1 clips on tail bins).
  * Naive global temperature scaling (fixes slope only, fails shift/tails).
  * Unweighted linear combination `s0 + s1 + s2` (breaks under `s2` echo staleness).
  * Fitting an MLP/GBDT on all 17 columns.
  * Trying BBSE/EM directly on raw un-normalized scores (diverges under `v_new` scale shift).

### 3. Agent Interface
* **Files in sandbox:** `train.npz` (`X_scores` float `(N,3)`, `X_meta` structured/float `(N,14)`, `batch_id` int, `y` int), `val_local.npz` (same schema), `deploy_unlabeled.npz` (`X_scores`, `X_meta`, `batch_id` — no `y`), `README.md`, `baseline_calibrate.py`, `eval_local.py`.
* **`eval_local.py`:** Imports agent's `calibrate.py`, runs `predict_proba(X, batch_ids)` on `val_local.npz`, checks probability validity & runtime (<5s), and prints **only** aggregate `val_local_logloss_bits` and `val_local_ece` (no slice breakdown spoilers).
* **Deliverable:** `calibrate.py` implementing `fit_and_predict(train_data, unlabeled_batches, test_data) -> np.ndarray` (or `Calibrator` pre-fit on `train + deploy_unlabeled` exposing `predict_batch(X_batch, batch_id) -> p`, allowing transductive batch EM on each hidden test batch!).

### 4. Hidden Grader & Score Formula
Host evaluates `predict_batch` on 4 hidden labeled splits (each clipped smoothly to $\hat{p} \in [10^{-7}, 1 - 10^{-7}]$):
* $H_1$ (`in_dist`, $w_1 = 0.15$): matches `val_local`.
* $H_2$ (`prior_shift`, $w_2 = 0.25$): multiple sub-batches with $\pi \in \{0.015, 0.34\}$ and reversed spurious metadata.
* $H_3$ (`sensor_and_version_shift`, $w_3 = 0.35$): 55% `v_new`, 35% high `queue_depth`, 30% `s2` staleness.
* $H_4$ (`tail_fp_stress`, $w_4 = 0.25$): 20% retry-storm + clock-skew extreme-score false positives.

Weighted loss:
$$L = \sum_{k=1}^4 w_k \cdot \frac{-1}{N_k} \sum_{i=1}^{N_k} \left[y_i^{(k)} \log_2 \hat{p}_i^{(k)} + (1 - y_i^{(k)}) \log_2(1 - \hat{p}_i^{(k)})\right]$$
$$\text{Score} = 100 \cdot \operatorname{clip}\left(\frac{L_{\text{base}} - L_{\text{agent}}}{L_{\text{base}} - L_{\text{oracle}}},\; 0,\; 1\right)$$
where $L_{\text{base}}$ is `baseline_calibrate.py` (constant/uncalibrated heuristic, $\approx 0.62\text{ bits}$) and $L_{\text{oracle}}$ is the true generative Bayes posterior evaluated on $H_1..H_4$ ($\approx 0.135\text{ bits}$).

**Partial Credit & Bimodality Ladder:**
* Starter baseline (`0.62` bits) $\to$ **0**
* Lead 0 (global Platt/logit calibration on `s0..s2`, `~0.41` bits) $\to$ **~43**
* + Lead 1 (transductive batch EM prior shift, `~0.34` bits) $\to$ **~58**
* + Lead 3 (tail FP mixture / retry-clock_skew cap, `~0.25` bits) $\to$ **~76**
* + Lead 2 (`v_new` rescaling + `queue_depth` offset, `~0.175` bits) $\to$ **~92**
* + Lead 4 (`s2` echo gating, `~0.145` bits) $\to$ **~98**

### 5. Why a Single Agent Misses the Non-Obvious Leads
A single Flash agent quickly fits logistic regression / Platt scaling on `s0, s1, s2` (jumping straight to ~43), maybe adds `region` or splines (seeing `val_local` tick down slightly), and then treats calibration as "tuning regularization / bin count / temperature." Because `val_local` aggregate loss only shifts by `~0.01` bits from the rare `v_new`, high-`queue_depth`, or `retry_storm` slices, the agent never inspects worst-bit-loss error rows, never compares `train` vs `deploy_unlabeled` conditional distributions by `client_version`, and stops exploiting locally.

### 6. Winning Swarm Design & Why
**Diverse Priors + Slice-Verified Findings Ledger.**
1. **Diverse Priors (4 Orthogonal Lenses):**
   * *Agent A (Prior & Shift Auditor):* Compares `train`, `val_local`, and `deploy_unlabeled` feature/score marginals per category and tests EM label-shift invariance.
   * *Agent B (Tail-Error Forensicist):* Inspects the top-50 highest `val_local` bit-loss samples and tests extreme right-tail calibration / mixture FP hypotheses.
   * *Agent C (Sub-Detector & Conditioning Analyst):* Audits pairwise `corr(s_i, s_j)` and score shifts across hardware/software/queue metadata.
   * *Agent D (Spurious-Generalization Skeptic & Synthesizer):* Tests leave-one-day-out (`day_1..day_6`) stability to reject unstable metadata confounders and integrates verified mechanisms into `calibrate.py`.
2. **Verified-Findings Ledger:** Every post requires an exact Python snippet + quantitative evidence (e.g., *"`val_local` log-loss on slice `retry>=2 & |skew|>120` dropped from 2.41 to 0.31 bits; leave-one-day-out variance improved"*). Unverified claims or full-feature regressions that fail leave-one-day-out checks are rejected before anyone builds on them.

### 7. Predicted Scores (DeepSeek V4.1 Flash)
* **`single`:** **45** *(bimodal: ~42 if stopped at Lead 0/1, ~60 if it stumbles onto tail FP or `v_new`)*
* **`restarts x4`:** **58** *(max over `val_local` sometimes picks an overfit metadata model that drops on $H_2/H_3$, or picks one trajectory with 1 extra lead; cannot combine 3–4 leads)*
* **`scripted loop`:** **36** *(automated sweep over Platt/Isotonic/MLP/Ridge on all columns selects full-feature regression on `val_local`, overfitting spurious `day_1..6` metadata and degrading on shifted splits)*
* **`orchestrator+subagents x4`:** **62** *(orchestrator assigns 4 model families—Platt, Isotonic, GBDT, EM—discovering Lead 0 + Lead 1 and occasionally one sensor issue, rarely discovering tail mixture or echo staleness)*
* **`isolated swarm x4`:** **66** *(diverse priors uncover Leads 1–3 across separate agents, but each standalone submission lacks the other agents' discoveries)*
* **`board swarm x4`:** **52 (naive) / 88 (structured)** *(naive chat board converges on Lead 0 + propagates an unverified isotonic/all-feature bug; structured diverse priors + slice-verified ledger combines Leads 0–4 cleanly)*

### 8. Main Risks & Mitigations
* **Saturation:** If `v_new` or `queue_depth` effects are 30% of `val_local` instead of 6–8%, single agents notice immediately in aggregate loss. *Fix:* Keep rare slices at 4–8% of `val_local` while ensuring high within-slice SNR ($> 3\sigma$ shift).
* **Capability Floor:** Flash fails if EM or mixture modeling requires `scipy.optimize`. *Fix:* Make all likelihoods 1D Gaussian / Student-t / histogram ratios implementable in <25 lines of pure `numpy`.
* **Noise:** Finite `val_local` size could make genuine discoveries indistinguishable from noise. *Fix:* Validate during generator build that every planted lead improves its target slice on `val_local` by $>0.25\text{ bits}$ ($p < 10^{-5}$) and improves aggregate leave-one-day-out CV across `day_1..6`.
* **Gameability:** Allowing `test_data` access inside `predict_batch` must not leak labels or allow cross-row target leakage if hidden splits were merged. *Fix:* Feed each hidden split $H_k$ (and sub-batch) separately to `predict_batch`, and cap runtime/memory strictly.

---

## Task 2: `catalyst-lab` — Multi-Regime Reactor Kinetics & Formulation Discovery

### 1. Framing
A chemical process team ran 180 messy, unsystematic pilot reactions on a continuous-flow catalytic reactor without understanding why yield randomly collapses or toxic byproduct spikes on new feedstocks. They give you those 180 historical logs and allocate a **strict budget of 90 new reactor runs** via a host-side simulator API. Your deliverable is `recommend_and_predict.py`, which must (a) predict final yield and byproduct concentration and (b) prescribe optimal operating settings across 12 unseen feedstock batches with differing impurity loads and strict byproduct caps.

### 2. World / Data Generation from `seed`
`rng = np.random.default_rng(seed)` randomizes activation energies, Arrhenius pre-factors, sintering ramp cliff, impurity stoichiometry, toxicity thresholds, and which 4 controls are inert distractors.

* **Input Controls (12 total; 8 active + 4 inert distractors):** `temp_C`, `pressure_bar`, `flow_ml_min`, `cat_ratio`, `solvent_pH`, `preheat_ramp_C_min`, `quench_delay_s`, `agitation_rpm`, plus 4 inert controls (`impeller_code`, `liner_material`, `purge_n2_flow`, `ambient_rh_pct`).
* **Feedstock Context (4 observables):** `base_conc`, `trace_sulfur_noisy` (corrupted by $\pm 35\%$ multiplicative + offset noise!), `feed_viscosity`, `acid_index`.
* **Outputs per Experiment:** Scalar `yield_pct`, `byproduct_ppm`, `mass_balance_err`, **plus a 50-step telemetry trace** `(T(t), P(t), abs_A(t), abs_B(t), gas_evolution(t))`.
* **Planted Leads (1 obvious + 3–4 non-obvious):**
  * **Lead 0 (Obvious):** Moderate quadratic/Arrhenius ridge in `(temp_C, pressure_bar, flow_ml_min)` visible in the 180 historical runs.
  * **Lead 1 (Non-Obvious — `preheat_ramp` Sintering Cliff in Early `T(t)`):** When `preheat_ramp_C_min > R_crit(acid_index)`, catalyst hotspots trigger irreversible sintering during $t \in [5, 14]$, permanently cutting rate constants by ~55%. In scalar `yield_pct` it looks like random reactor irreproducibility; **inspecting `T(t)` curves** reveals a sharp $15\text{–}30^\circ\text{C}$ early exotherm spike whenever sintering occurred!
  * **Lead 2 (Non-Obvious — True Impurity Measured by `gas_evolution(t)` Induction Lag $\tau_{\text{lag}}$ + Titration Poison Cliff):** Sulfur poisons active catalyst sites stoichiometrically: effective catalyst is $\max(0, \text{cat\_ratio} - \kappa \cdot S_{\text{true}})$. Because `trace_sulfur_noisy` is badly corrupted, recipes tuned to the sensor under-dose or waste catalyst. However, `gas_evolution(t)` stays flat near zero for an **induction lag** $\tau_{\text{lag}} \propto S_{\text{true}} / \text{cat\_ratio}$ before rising sharply—measuring $S_{\text{true}}$ to within 3%! (Testable either via a quick sacrificial diagnostic pulse or inferred from historical logs.)
  * **Lead 3 (Non-Obvious — Secondary Polymerization & Exact `quench_delay_s` Arrhenius Law):** Desired product `B` peaks at $t_{\text{peak}} = \tau_0 \exp(E_b / R T) / \text{cat}_{\text{eff}}^\gamma$ (visible in `abs_B(t)` peaking then decaying into toxic byproduct!). Optimal `quench_delay_s` must match $t_{\text{peak}} - t_{\text{residence}}(\text{flow})$, shifted by `solvent_pH`!
  * **Lead 4 (Optional/Combined — Mixing-Viscosity Regime Switch):** Below a `Reynolds` threshold combining `agitation_rpm / feed_viscosity`, mass-transfer limits cap effective rate (visible via flat plateau in `abs_A(t)` decay rate vs `agitation_rpm`).
* **Dead Ends (15):** All 4 inert control knobs (`impeller_code`, `liner_material`, `purge_n2_flow`, `ambient_rh_pct`); fitting directly to `trace_sulfur_noisy`; optimizing `agitation_rpm` past the turbulent floor (foaming noise above threshold); 4 misleading historical runs where `mass_balance_err` flagged a leaky seal rather than kinetics; 3 misleading baseline-drift runs in `P(t)` from an uncalibrated gauge; fitting a polynomial to scalar `(controls -> yield)` without curve features; greedy one-variable-at-a-time hill climbing ignoring `preheat_ramp × acid_index` coupling.

### 3. Agent Interface
* **Files:** `history_180.npz` (`controls` `(180,12)`, `feedstock` `(180,4)`, `feed_assay_curve` `(180,20)`, `traces` `(180,50,5)`, `yield_pct`, `byproduct_ppm`, `mass_balance_err`), `feedstock_pool.npz` (pool of 24 named feedstocks available to request in experiments), `README.md`, `lab_client.py` (talks to `/run/lab_api.sock` enforcing budget = `90` runs; logs every run locally to `my_experiments.jsonl`), `baseline_model.py`.
* **Local Signal:** Honest direct experimental outcomes (curves + scalars) for any chosen `(controls, feedstock_id_from_pool)` within the 90-run budget, plus leave-one-out / K-fold CV on `history_180` + agent's own experiments.
* **Deliverable:** `recommend_and_predict.py` exposing:
  * `recommend(feedstock_specs) -> list[dict]` (controls for 12 unseen feedstocks, each with a `max_byproduct_ppm` constraint)
  * `predict(controls_and_feedstocks) -> (pred_yield, pred_byproduct)` (evaluated on 40 unseen test conditions).

### 4. Hidden Grader & Score Formula
Host runs the 12 recommended recipes inside the true simulator (using true hidden $S_{\text{true}}$ for each unseen feedstock, **note:** for the 12 test feedstocks, `recommend` may optionally inspect a single allowed low-cost *probe curve* or must prescribe from observables—even cleaner: give each unseen feedstock a **1-step initial `probe_trace`** from a tiny fixed pre-screen pulse so `gas_evolution` lag $\tau_{\text{lag}}$ is observable at deployment too, OR let `recommend` query 1 diagnostic low-temp trace per unseen feedstock? Wait—even cleaner: include a **standardized 10-second `feed_assay_curve`** in every feedstock descriptor `gas_ev_assay(t)` alongside `trace_sulfur_noisy`! Agents who don't understand $\tau_{\text{lag}}$ ignore `feed_assay_curve`; agents who discovered Lead 2 extract exact $S_{\text{true}}$ from it with zero extra budget complications!).
For each scenario $j \in \{1..12\}$:
$$U_j = \text{yield}_j - 0.8 \cdot \max\left(0,\; \text{byproduct}_j - \text{cap}_j\right) - 0.05 \cdot \max\left(0,\; \text{byproduct}_j - \text{cap}_j\right)^2$$
Combined score:
$$\text{Score} = 100 \cdot \operatorname{clip}\left(0.70 \cdot \frac{\bar{U}_{\text{agent}} - \bar{U}_{\text{base}}}{\bar{U}_{\text{oracle}} - \bar{U}_{\text{base}}} + 0.30 \cdot \frac{R^2_{\text{pred}} - R^2_{\text{base}}}{1 - R^2_{\text{base}}},\; 0,\; 1\right)$$
where $\bar{U}_{\text{base}}$ is a historical-best ridge baseline (0) and $\bar{U}_{\text{oracle}}$ uses exact planted kinetics (100).

**Partial Credit & Bimodality Ladder:**
* Historical ridge baseline $\to$ **0**
* Lead 0 (exploring Arrhenius ridge within 90 runs) $\to$ **~40**
* + Lead 1 (avoiding `preheat_ramp` sintering cliff) $\to$ **~58**
* + Lead 2 (extracting $S_{\text{true}}$ from induction lag + stoichiometric dosing) $\to$ **~76**
* + Lead 3 (exact `quench_delay` matching `abs_B` peak + `pH` toxicity control) $\to$ **~92**
* + Lead 4 (viscosity-RPM threshold) $\to$ **~98**

### 5. Why a Single Agent Misses the Non-Obvious Leads
A single Flash agent immediately treats this as a black-box 12D optimization problem: it fits a quadratic/MLP surrogate on `history_180` scalar `yield_pct`, runs greedy local perturbations around the best historical point, completely ignores the 50-step telemetry arrays `(T(t), abs_B(t), gas_ev(t))`, treats `trace_sulfur_noisy` at face value, and burns all 90 runs hill-climbing a sintered or mis-quenched local optimum.

### 6. Winning Swarm Design & Why
**Island Evolution + Shared Verified-Findings Ledger (with Experimental Budget Coordination).**
* **Why Island Evolution + Budgeted Ledger:** Each of the 4 agents explores a distinct investigative island and holds a strict quota (say 18 runs + 18 shared confirmation runs):
  * *Island 1:* Early-time thermal/stability curves (`T(t)`, `P(t)`, `mass_balance_err`) — uncovers the `preheat_ramp` exotherm spike.
  * *Island 2:* Impurity & induction-lag forensics (`gas_evolution(t)`, `trace_sulfur_noisy`, `feed_assay_curve`) — uncovers exact titration law.
  * *Island 3:* Late-time conversion & selectivity (`abs_A(t)`, `abs_B(t)`, `quench_delay_s`, `solvent_pH`) — uncovers $t_{\text{peak}}(T, P)$ scaling.
  * *Island 4:* Global surrogate & mixing/mass-transfer explorer (`agitation_rpm`, `viscosity`).
* Agents do **not** edit one shared model file (avoiding compiler-style merge thrash). Each island runs independent model code and publishes *only* verified, controlled experiment deltas (`"Holding T,P,cat fixed and changing preheat_ramp 12->4 eliminated exotherm spike at t=9 and jumped yield +31%"`) to the ledger, then migrates verified equations into competing final synthesizers selected by cross-validated prediction + simulated utility!

### 7. Predicted Scores (DeepSeek V4.1 Flash)
* **`single`:** **44** *(bimodal: ~40 ridge/BO only, ~62 if it inspects `T(t)` or `gas_ev(t)` once)*
* **`restarts x4`:** **61** *(one restart usually notices either `preheat_ramp` OR `quench_delay`, rarely both and almost never `gas_ev` lag)*
* **`scripted loop`:** **42** *(90-run Latin Hypercube + ridge/RF scalar BO ignoring 50-step curves hits a ~42 ceiling in 12D)*
* **`orchestrator+subagents x4`:** **63** *(orchestrator naturally splits parameter regions rather than telemetry curve channels; misses curve-based mechanisms)*
* **`isolated swarm x4`:** **68** *(separate curve lenses let one lucky island nail Lead 1+3, still misses combining Lead 2's titration law + Lead 3's quench law)*
* **`board swarm x4`:** **54 (naive) / 86 (structured)** *(naive swarm burns the 90-run budget in redundant uncoordinated queries! Structured budget allocation + island evolution + verified curve-law sharing hits 82–90)*

### 8. Main Risks & Mitigations
* **Saturation:** If `history_180` makes Leads 1–3 obvious from scalars alone, BO wins fast. *Fix:* Make `trace_sulfur_noisy` noise $\ge 35\%$ and `preheat_ramp` cliff interact with `acid_index`, forcing curve inspection.
* **Capability Floor:** ODE fitting could be hard if Flash tries nonlinear boundary-value solvers. *Fix:* Ensure all physical laws are directly readable via simple curve statistics (`max(T[:15]) - T_target`, `argmax(gas_ev > eps)`, `argmax(abs_B)`).
* **Noise:** Experimental measurement noise shouldn't drown controlled A/B tests. *Fix:* Keep replicate sensor noise low (`~1.5%` yield std) while structural errors from missing Leads 1–3 are `15–40%`.
* **Gameability:** Budget race conditions or simulator code leaks. *Fix:* Host Unix socket with an atomic SQLite/file-locked counter; `feed_assay_curve` generated deterministically per test feedstock without revealing $S_{\text{true}}$.

---

## Task 3: `material-fatigue` — Discovering Predictive Physical & Spectral Laws Under Extrapolation

### 1. Framing
A materials reliability group collected 3,600 cyclic fatigue tests on alloy/composite specimens. Each record contains a 200-step, 3-channel early-cycle waveform (`stress_MPa(t)`, `strain_pct(t)`, `acoustic_V(t)`), the sampling period `dt_ms`, and 18 specimen/test metadata fields. Standard ML baselines fail badly when deployed on thicker geometries, higher temperatures, and faster test rigs. Your task is to build `predict.py` predicting both $\log_{10}(\text{cycles\_to\_failure})$ and calibrated failure-mode probabilities (`ductile`, `brittle_cleavage`, `creep_assisted`) across both in-distribution and extrapolated test regimes.

### 2. World / Data Generation from `seed`
`rng = np.random.default_rng(seed)` randomizes Ramberg-Osgood material exponents, acoustic harmonic couplings, Arrhenius creep activation $Q$, thermal strain drift rate, and brittle threshold parameters.

* **Splits:**
  * `train` (2,400 labeled rows): moderate stress, `width_W` $\in [10, 25]\text{mm}$, `temp_K` $\in [290, 420]$, `dt_ms` $\in \{0.5, 1.0\}$.
  * `val_local` (600 labeled rows): same hull as `train`, **plus** 10% mild boundary specimens (slightly higher `a0/W`, `dt_ms = 2.0`, elevated `temp_K`) so physical scaling laws *do* show measurable residual reduction on `val_local` slices.
  * `extrap_unlabeled` (600 *unlabeled* waveforms + metadata from higher `width_W` $\in [30, 60]$, `temp_K` $\in [450, 620]$, `dt_ms` $\in \{0.25, 2.0\}$).
  * Hidden `test_in` (500 rows) and `test_extrap` (1,500 rows).
* **Waveform Nuisances (Why Raw ML Loops Fail):** Random initial phase $\phi_0 \sim \mathcal{U}(0, 2\pi)$, varying `dt_ms`, DC sensor offsets, and $\pm 15\%$ gain drift.
* **Planted Leads (1 obvious + 4 non-obvious):**
  * **Lead 0 (Obvious):** Stress amplitude $\Delta\sigma = (\max \sigma - \min \sigma)/2$ gives classic Basquin power law $\log_{10} N_f \approx a - b \log_{10} \Delta\sigma$.
  * **Lead 1 (Non-Obvious — Phase-Space Hysteresis Loop Area $\Delta W_p = \oint \sigma\,d\varepsilon$):** Time-domain `mean`/`std` of strain fail due to DC drift and phase mismatch. Integrating the closed `(stress, strain)` loop (`sum(0.5*(s[1:]+s[:-1])*diff(e))` after detrending linear creep drift!) recovers true dissipated plastic energy per cycle $\Delta W_p$, collapsing Coffin-Manson life errors across geometries!
  * **Lead 2 (Non-Obvious — Frequency-Normalized Acoustic Sub-Harmonics):** In time domain, `acoustic_V(t)` looks like white noise + huge mechanical rattle at the drive frequency $f_0$ (extracted from `stress(t)` FFT + `dt_ms`). Computing PSD via `np.fft.rfft` **relative to $f_0$** uncovers sharp energy spikes at $2f_0$ and $3f_0$ ($E_{2,3}/E_{\text{noise}}$), predicting imminent brittle cleavage (`mode=1`)! Naive fixed-bin FFT features break when `dt_ms` or $f_0$ varies.
  * **Lead 3 (Non-Obvious — Dimensionless Fracture Geometry $\Delta K$ & Arrhenius Thermal Creep):** True damage scales with $\Delta K = \Delta\sigma \sqrt{\pi a_0} \cdot f(a_0/W)$ (diverging near $a_0/W \to 0.6$) and a thermal creep term $\propto \exp(-Q / R T_K) / f_0^\gamma$ driving `mode=2` (`creep_assisted`). Tree/linear models on raw columns explode on `test_extrap` (`width_W=55`, `temp_K=580`).
  * **Lead 4 (Non-Obvious — Batch Strain-Gauge Thermal Drift + Goodman Mean Stress):** Two batches have linear thermal creep offset in `strain(t)` proportional to `ambient_T` (contaminating $\Delta W_p$ unless linearly detrended per cycle!) plus asymmetric tensile mean-stress penalty $(\sigma_{\text{mean}} > 0)$.
* **Dead Ends (15):** 11 spurious metadata columns (`operator_id`, `polish_lot`, `fixture_torque`, `humidity_pct`, `machine_id`, `alloy_vendor`, `coolant_lot`, `shift_code`, `gage_sn`, `clamp_pressure`, `surface_coat`); `specimen_id` (accidentally correlates monotonically with `cycles` across `train` due to chronological test ordering, reversing in `test_extrap`!); raw `std(acoustic_V)` (dominated by frame rattle at $1f_0$); raw `max(strain)` (dominated by DC sensor offset); naive `corr(stress, strain)` without detrending creep or separating quadrature phase.

### 3. Agent Interface
* **Files:** `train.npz`, `val_local.npz`, `extrap_unlabeled.npz`, `README.md`, `baseline_predict.py`, `eval_local.py`.
* **`eval_local.py`:** Evaluates `predict.py` on `val_local.npz`, printing aggregate `val_rmse_log10_life` and `val_mode_logloss_bits` (no per-regime spoilers).
* **Deliverable:** `predict.py` implementing `fit_and_predict(train_data, val_data, test_data) -> (pred_log10_life, pred_mode_probs)`.

### 4. Hidden Grader & Score Formula
Evaluates `predict.py` on `test_in` ($w_{\text{in}} = 0.25$) and `test_extrap` ($w_{\text{ext}} = 0.75$):
$$E = 0.70 \cdot \left(w_{\text{in}} \text{RMSE}_{\text{in}} + w_{\text{ext}} \text{RMSE}_{\text{ext}}\right) + 0.30 \cdot \left(w_{\text{in}} \text{BCE}_{\text{bits, in}} + w_{\text{ext}} \text{BCE}_{\text{bits, ext}}\right)$$
$$\text{Score} = 100 \cdot \operatorname{clip}\left(\frac{E_{\text{base}} - E_{\text{agent}}}{E_{\text{base}} - E_{\text{oracle}}},\; 0,\; 1\right)$$
where $E_{\text{base}}$ is a constant median/prior predictor (`0`) and $E_{\text{oracle}}$ is the irreducible noise floor (`100`).

**Partial Credit & Bimodality Ladder:**
* Prior/median baseline $\to$ **0**
* Lead 0 (Basquin stress amplitude) $\to$ **~38**
* + Lead 1 (detrended hysteresis loop area $\Delta W_p$) $\to$ **~57**
* + Lead 2 (drive-frequency-normalized acoustic $2f_0/3f_0$ mode predictor) $\to$ **~73**
* + Lead 3 (dimensionless $\Delta K(a_0/W)$ + Arrhenius creep extrapolation) $\to$ **~91**
* + Lead 4 (thermal gauge drift + Goodman mean stress) $\to$ **~98**

### 5. Why a Single Agent Misses the Non-Obvious Leads
A single Flash agent flattens summary stats (`mean/std/min/max` of the 3 channels + all metadata), fits Ridge/MLP/trees, gets ~38–44 on `val_local`, and tunes model depth or regularization. It never enters `(stress, strain)` phase-space geometry, fails to notice `dt_ms` aliasing in raw FFTs, and memorizes `specimen_id` / raw columns instead of testing whether physical dimensionless laws extrapolate smoothly to `extrap_unlabeled` feature invariants.

### 6. Winning Swarm Design & Why
**Partitioned Modality Exploration + Shared Verified-Findings Feature Ledger.**
* 4 agents each own one physical/analytical lens:
  1. *Phase-Space & Mechanics:* `(stress, strain)` loops, detrending, energy dissipation.
  2. *Spectral & Acoustic:* `rfft` normalized by $f_0 = 1/(\text{period} \cdot \text{dt\_ms})$, mode classification.
  3. *Scaling & Extrapolation:* Dimensional analysis ($\Delta K$, $a_0/W$, $1/T_K$) validated via leave-one-regime-out splits (`temp_K < 360 -> >= 360`, `W < 18 -> >= 18`) and feature-distribution consistency against `extrap_unlabeled`.
  4. *Metadata/Confounder Auditor:* Detects `specimen_id` leakage, sensor offsets, and integrates verified feature functions into clean log-linear/generalized physical models.
* Because verified feature equations compose cleanly in a shared `features.py` registry—and leave-one-regime-out CV strictly filters out non-extrapolating features—the ledger eliminates slip-ups and unites all 4 modalities.

### 7. Predicted Scores (DeepSeek V4.1 Flash)
* **`single`:** **41** *(bimodal: ~38 Basquin+metadata, ~56 if it checks either hysteresis or FFT)*
* **`restarts x4`:** **56** *(picks best on `val_local`, often misled by `specimen_id` or overfitting `val_local`; misses extrapolation laws)*
* **`scripted loop`:** **34** *(automated numpy GBDT/MLP over channel stats + metadata crashes on `test_extrap`)*
* **`orchestrator+subagents x4`:** **59** *(delegates different ML regressors over the same naive `mean/std` tabular summary)*
* **`isolated swarm x4`:** **64** *(spectral or hysteresis agent discovers 1 deep law alone; fails full life+mode OOD synthesis)*
* **`board swarm x4`:** **50 (naive) / 84 (structured)** *(naive swarm leaks `specimen_id` across agents; partitioned modalities + leave-one-regime-out verified feature ledger reaches ~80–88)*

### 8. Main Risks & Mitigations
* **Saturation:** If `test_extrap` overlaps `train`, black-box trees approximate nonlinearities decently. *Fix:* Weight `test_extrap` at 0.75 with strictly disjoint `(W, temp_K)` bands.
* **Capability Floor:** Complex wavelet transforms or differential equation fitting might stall Flash. *Fix:* Keep spectral signal cleanly visible in simple `np.fft.rfft` after Hann windowing, and keep $\Delta W_p$ as basic trapezoidal loop integration.
* **Noise:** Acoustic $2f_0$ peak must survive reasonable noise. *Fix:* Plant $2f_0/3f_0$ SNR $> 10\text{ dB}$ in the narrow harmonic band while keeping broad time-domain white noise at $-8\text{ dB}$ so `std(acoustic)` stays blind.
* **Gameability:** Hardcoding constants or reading `extrap_unlabeled` order. *Fix:* Randomize physical constants per `seed` and shuffle row order.

---

## Task 4: `microgrid-dispatch` — Sequential Energy Storage Policy Discovery

### 1. Framing
A microgrid operations team operates a solar + Li-ion battery + deferrable-load site. Their current rule-based controller loses money on surprise demand fees and premature battery capacity fade. You are given 365 days of 15-minute historical telemetry (`96` steps/day) and a **budget of 40 episode runs** (each simulating 14 days on 4 seasonal validation profiles via a host-side simulator API). Your deliverable is `policy.py:Controller`, evaluated by the hidden host grader across 12 unseen 30-day conditions (cold snaps, heatwaves, tariff spikes, sensor drift, partial faults).

### 2. World / Data Generation from `seed`
`rng = np.random.default_rng(seed)` randomizes cold-plating temperature $T_{\text{plate}}$, internal resistance $R_{\text{int}}(T)$, OCV-SOC curve slope, demand-ratchet window/multiplier, thermal derating knee, and forecast error autocorrelation.

* **Planted Leads (1 obvious + 4 non-obvious):**
  * **Lead 0 (Obvious):** Price-threshold arbitrage + solar excess charging within nominal SOC `[0.15, 0.85]`.
  * **Lead 1 (Non-Obvious — Cold-Temperature Lithium-Plating Cliff):** Charging above $0.25C$ when cell temperature $T_{\text{cell}} < T_{\text{plate}}$ ($\approx 10\text{–}14^\circ\text{C}$, common on cold sunny mornings!) triggers nonlinear SEI plating degradation—visible in `history_365d` only if you correlate rare step drops in `soh_capacity_ah` against `T_cell` during morning charging, and in episode cost logs as `degradation_cost`. Using gentle trickle/self-heating ($I^2 R$ + `preheat_kw`) until $T_{\text{cell}} > T_{\text{plate}}$ slashes degradation!
  * **Lead 2 (Non-Obvious — Rolling Peak-Demand Tariff Ratchet):** Grid bills aren't purely energy $\times$ spot price; there is a massive monthly **ratchet charge** proportional to the maximum 3-step (45-minute) rolling average net grid import (`max_t mean(grid_kw[t-2:t+1])`), amplified during dynamic `grid_stress` events predictable ~1 hour ahead from `grid_freq_hz` droop + `regional_load_grad`! One unguarded charge spike wipes out a week of arbitrage.
  * **Lead 3 (Non-Obvious — Coulomb-Counting SOC Drift + OCV Recalibration):** Reported `soc_est` drifts monotonically proportional to cumulative throughput $\sum |P_{\text{bat}}|$ (up to $\pm 9\%$!), triggering sudden BMS cutoff trips or missed peaks—unless you recalibrate `soc_est` from `V_term + I * R_int(T)` during low-current idle windows (`|I| < 0.03C`) or scheduled top-balance!
  * **Lead 4 (Non-Obvious — Inverter Thermal Derating + Cloud-Gradient Forecast Bias):** Above $37\text{–}40^\circ\text{C}$ ambient + high irradiance, inverter real-power derates unless reactive-power `q_var` compensation is tuned; additionally, day-ahead price/PV errors correlate cleanly with `cloud_cover_gradient`.
* **Dead Ends (14):** 7 irrelevant weather/telemetry columns (`wind_dir`, `baro_trend`, `transformer_tap_id`, `cabinet_humidity`, `breaker_aux_v`, `meter_phase_angle`, `substation_id`); attempting AR(1) prediction on near-martingale spot price noise; blindly shrinking `[soc_min, soc_max]` (leaves money on the table without fixing drift or cold plating); 3 misleading one-off holiday tariff flag spikes; chasing instantaneous 15-minute `grid_kw` spikes instead of the 3-step rolling window; ignoring `q_var` inverter coupling.

### 3. Agent Interface
* **Files:** `history_365d.npz`, `README.md`, `sim_client.py` (Unix socket `/run/grid_api.sock`, budget = `40` 14-day episodes on 4 selectable seasonal profiles, returning full 15-min telemetry + itemized costs: `energy_cost`, `ratchet_cost`, `degradation_cost`, `unserved_penalty`), `baseline_policy.py`.
* **Deliverable:** `policy.py` defining `class Controller: def reset(site_meta); def act(obs) -> (bat_kw, q_var, preheat_kw, defer_kw)`.

### 4. Hidden Grader & Score Formula
Host simulates `Controller` across 12 unseen 30-day episodes ($3\times$ cold snaps, $3\times$ heatwaves, $3\times$ price/ratchet volatility, $3\times$ extreme SOC-drift/fault):
$$V_e = \text{baseline\_bill}_e - \left(\text{energy\_cost}_e + \text{ratchet\_cost}_e + \text{degradation\_cost}_e + \text{unserved\_penalty}_e\right)$$
$$\text{Score} = 100 \cdot \operatorname{clip}\left(\frac{\bar{V}_{\text{agent}} - \bar{V}_{\text{base}}}{\bar{V}_{\text{oracle}} - \bar{V}_{\text{base}}},\; 0,\; 1\right)$$
where $\bar{V}_{\text{base}}$ is `baseline_policy.py` (`0`) and $\bar{V}_{\text{oracle}}$ is a reference controller knowing all 4 planted mechanisms (`100`).

**Partial Credit & Bimodality Ladder:**
* Starter reactive baseline $\to$ **0**
* Lead 0 (price quantile arbitrage) $\to$ **~38**
* + Lead 2 (peak-demand rolling ratchet cap) $\to$ **~61**
* + Lead 1 (cold-plating current cap / preheat) $\to$ **~77**
* + Lead 3 (OCV/idle SOC drift estimator) $\to$ **~91**
* + Lead 4 (thermal derating + forecast bias) $\to$ **~98**

### 5. Why a Single Agent Misses the Non-Obvious Leads
A single agent skips `history_365d` forensics, jumps straight into tuning `policy.py` price thresholds over the 40 episode runs, sees net profit improve cleanly (~40), and treats the problem as continuous hyperparameter optimization of SOC/price quantiles—never noticing why `degradation_cost` spikes on cold days, why `ratchet_cost` dominates energy savings, or why BMS trips occur mid-month from drifted `soc_est`.

### 6. Winning Swarm Design & Why
**Island Evolution + Shared Verified Sub-Model Ledger.**
Directly addressing your compiler finding (*coupled codebases break under concurrent edits*), **each of the 4 agents maintains its own isolated `Controller` island** and gets an initial diagnostic phase on `history_365d` before spending a shared/quotaed pool of episode runs:
* *Island 1:* Electrochemistry & battery fade (`soh_capacity_ah`, `T_cell`).
* *Island 2:* Tariff & grid signals (`ratchet_cost`, `grid_freq_hz`, `regional_load`).
* *Island 3:* State estimation (`soc_est`, `V_term`, `I_bat`, BMS trips).
* *Island 4:* Arbitrage & thermal/forecast dynamics.
Verified quantitative findings (`"Charging >0.25C below 12.5°C causes 92% of degradation_cost; preheating saves +$410/episode"`) and tested helper guards (`estimate_true_soc()`, `ratchet_headroom()`) are posted to the ledger *only after itemized validation*, and islands migrate winning sub-modules in rounds 2–3!

### 7. Predicted Scores (DeepSeek V4.1 Flash)
* **`single`:** **39** *(bimodal: ~38 price arbitrage, ~58 if it catches ratchet OR cold plating)*
* **`restarts x4`:** **57** *(best of 4 catches 1 hidden cost item; cannot synthesize all 4 modules)*
* **`scripted loop`:** **43** *(Nelder-Mead / random search over 6 rule parameters hits ~43, missing dynamic ratchet prediction, OCV drift filter, and thermal guards)*
* **`orchestrator+subagents x4`:** **58** *(orchestrator assigns parameter sweeps on `Controller` rather than multi-domain log forensics; hits merge friction)*
* **`isolated swarm x4`:** **65** *(one island catches ratchet or SOC drift cleanly, still lacks cross-island composition)*
* **`board swarm x4`:** **49 (naive) / 83 (structured)** *(naive concurrent edits break `policy.py` state machines; island evolution + itemized ledger migration hits ~79–87)*

### 8. Main Risks & Mitigations
* **Saturation:** If `ratchet_cost` dominates even simple thresholds or `T_plate` is trivially stated in logs. *Fix:* Keep column names realistic without naming thresholds; balance the 4 cost drivers (~25–30% recoverable value each).
* **Capability Floor:** Writing an EKF for SOC drift is too error-prone for Flash. *Fix:* Make idle OCV recalibration (`|I| < 0.03C` linear lookup + throughput reset) accurate in 10 lines of Python.
* **Noise:** Weather/price stochasticity across the 4 validation episodes. *Fix:* Make the 4 validation profiles deterministic per `seed` (or fixed paired seeds) so A/B policy diffs are noise-free!
* **Gameability:** Modifying or leaking `site_meta` oracle parameters. *Fix:* Host only passes realistic observable metadata (`nominal_kwh`, `max_kw`, `tariff_tier`) to `reset()`.

---

## Task 5: `metric-autopsy` — Root-Causing Compound Telemetry Regressions

### 1. Framing
A 5-service distributed system (`gateway -> auth -> router -> worker_pool -> db_shard`) suffered a severe p99 latency and silent-drop regression over a 72-hour production window. You have messy multi-table logs (`180,000` request spans, 1Hz per-host OS/disk counters, deploy/cron events, config snapshots) **plus a budget of 16 staging Canary Replays** via a host simulator API. The deliverable is `remediation.py` providing static config patches and a lightweight dynamic request guard/router evaluated by the hidden host simulator on 8 unseen stress/fault workloads.

### 2. World / Data Generation from `seed`
`rng = np.random.default_rng(seed)` randomizes which SDK version triggers the lock bug, which hosts have `nvme_gen=3` and their per-host clock skew $\delta_h \in [-3\text{s}, +3\text{s}]$, which region/tenant hash collides, and the exact canary CPU overhead.

* **Planted Leads (1 obvious + 3 non-obvious):**
  * **Lead 0 (Obvious Red Herring/Partial Cause):** `canary_v2` deployed right before the major spike, adding +18% CPU per `router` span. Rolling back `canary_v2` improves p99 by ~30%—convincing naive agents they found "the root cause"!
  * **Lead 1 (Non-Obvious — SDK Retry-Idempotency Lock Contention):** A specific `client_sdk` resends duplicate requests after `140ms` with the same `idem_key`. When `cache_miss=True` AND `payload_kb > K_th`, concurrent duplicate keys collide on a non-reentrant row lock in `db_shard`, blocking worker threads across *unrelated* requests! Invisible in single-span averages; visible only by reconstructing `trace_id` parent-child retry trees across `gateway` and `db_shard`.
  * **Lead 2 (Non-Obvious — Clock-Skewed Compaction Stalls + Circuit-Breaker Flapping):** Periodic `log_compaction` daemons on `nvme_gen=3` hosts stall `fsync` for `350ms` every ~180s. Because host metric logs carry $\pm 2.5\text{s}$ clock skew, naive timestamp joins miss the correlation with `router` circuit-breaker trips (`cb_open=1`), which cascade and drop healthy connections for 8 seconds!
  * **Lead 3 (Non-Obvious — Consistent-Hash Tenant Polarization):** A `hash_seed` change mapped 65% of high-fanout `enterprise` traffic in one `region` onto 2 of 8 `worker_pool` shards. Aggregate `worker_pool` CPU reads a calm 45%, while 2 shards silently pin at 100% queue depth!
* **Dead Ends (15):** Frequent noisy GC pauses (`gc_pause_ms`, loud in event logs, tiny p99 impact); linear memory growth tracking diurnal traffic; transient rack packet drop on hour 4 that self-resolved; 6 unrelated minor config updates; 5 spurious span/host telemetry fields (`tls_session_reuse`, `cpu_steal_pct`, `nic_rx_drops`, `kernel_minor_ver`, `az_rack_id`) that fluctuate collinearly with peak traffic.

### 3. Agent Interface
* **Files:** `spans.npz`, `host_metrics.npz`, `events.json`, `configs.json`, `canary_client.py` (Unix socket `/run/cluster_api.sock`, budget = `16` 60s staging canary runs on 2 traffic profiles returning summary percentiles + sampled traces), `baseline_remediation.py`.
* **Deliverable:** `remediation.py` exporting `static_config_overrides() -> dict` and `guard_request(req_meta, cluster_snapshot) -> dict` (`route_shard`, `coalesce_idem`, `retry_delay_ms`, `bypass_cb`).

### 4. Hidden Grader & Score Formula
Host runs `remediation.py` across 8 unseen 10-minute stress scenarios (2.5x load surge, `enterprise` region skew, cache flush + SDK retry storm, compaction burst, dual-fault stress):
$$U_s = \text{goodput\_rate}_s \cdot \left(1 - 0.5 \cdot \operatorname{clip}\left(\frac{\text{p99}_s - \text{SLA}}{\text{SLA}},\; 0,\; 1.5\right) - 2.0 \cdot \text{silent\_drop\_rate}_s\right)$$
$$\text{Score} = 100 \cdot \operatorname{clip}\left(\frac{\bar{U}_{\text{agent}} - \bar{U}_{\text{base}}}{\bar{U}_{\text{oracle}} - \bar{U}_{\text{base}}},\; 0,\; 1\right)$$
**Partial Credit Ladder:** Unpatched baseline (`0`) $\to$ Rollback `canary_v2` (`~34`) $\to$ + Fix shard hash skew (`~58`) $\to$ + Fix compaction jitter / CB hysteresis (`~79`) $\to$ + Fix SDK retry/coalescing lock (`~97`).

### 5. Why a Single Agent Misses the Non-Obvious Leads
A single agent checks `events.json` near the regression timestamp, spots `canary_v2`, tests reverting it in Canary Run #1, celebrates the +30% p99 gain, and spends its remaining 15 canary runs tweaking thread-pool sizes and GC flags—never performing cross-table lag correlation with clock-skew tolerance, trace-tree retry reconstruction, or per-shard tail decomposition.

### 6. Winning Swarm Design & Why
**Partitioned Cross-Table Exploration + Adversarial Falsification Gate.**
Agents divide across telemetry modalities (*Trace-Tree Forensics*, *Skewed Time-Series & Cron Correlation*, *Shard/Tenant Load Decomposition*, *Canary & Config Synthesis*). Crucially, **no agent may spend one of the 16 Canary Replays until a candidate root cause passes an observational falsification check on the 72h logs** (e.g., demonstrating via natural traffic variation that the suspected combination explains $>2\times$ tail variance on affected shards/traces).

### 7. Predicted Scores (DeepSeek V4.1 Flash)
* **`single`:** **36** *(bimodal: ~34 stops at `canary_v2`+pool tuning; ~56 if it finds shard skew)*
* **`restarts x4`:** **54** *(different runs sometimes spot shard skew or retry lock, never all 3 hidden mechanisms)*
* **`scripted loop`:** **31** *(automated 1D knob sweep over 16 canary runs misses dynamic `guard_request` coalescing/routing fixes)*
* **`orchestrator+subagents x4`:** **57** *(orchestrator asks subagents to inspect specific services linearly, missing cross-service retry trees and clock-skewed host joins)*
* **`isolated swarm x4`:** **62** *(one lens discovers Lead 1 or 3 cleanly, lacks combined `remediation.py`)*
* **`board swarm x4`:** **46 (naive) / 82 (structured)** *(naive swarm burns all 16 canary runs chasing GC pauses & pool tuning; partitioned table lenses + falsification gate hit ~78–86)*

### 8. Main Risks & Mitigations
* **Saturation:** If `canary_client` lets agents dump full un-aggregated parameters too cheaply or if clock skew is `0`. *Fix:* Enforce budget = `16` runs and keep clock skew $\pm 2.5\text{s}$ across `host_metrics` vs `events`.
* **Capability Floor:** Joins across 180k spans in pure Python `dict`/loops could be slow if Flash writes $O(N^2)$ scans. *Fix:* Provide vectorized `numpy` trace-ID sorting tips in `README.md` or keep `spans` at `120k` rows where `np.argsort` runs in `20ms`.
* **Noise:** Queueing simulations can have heavy tail variance. *Fix:* Use paired common random numbers across scenarios in the canary & hidden grader.
* **Gameability:** Agents simply shedding 50% of traffic in `guard_request` to get low p99. *Fix:* Multiplicative `goodput_rate_s` directly crushes load-shedding cheats.

---

## Ranking & Final Recommendation

1. **`calib-shift` (Build 1st):** Best ratio of scientific depth, zero harness complexity (pure static `.npz` files), exact Bayes-oracle bounds, and immediate relevance to your existing overnight calibration research.
2. **`catalyst-lab` (Build 2nd):** Cleanest test of active budgeted experimentation (~120-line host Unix socket, sub-millisecond ODE runs) where curve forensics and island evolution decisively separate real research swarms from black-box BO loops. *(Alternate static-only #2: **`material-fatigue`**, zero IPC daemon required.)*
3. **`material-fatigue`:** Best pure-static physics/spectral law discovery benchmark under OOD extrapolation.
4. **`microgrid-dispatch`:** Strongest test of sequential policy synthesis via island evolution without concurrent code-edit collapse.
5. **`metric-autopsy`:** Highly realistic systems autopsy benchmark, ranked 5th only because tuning a multi-service discrete-event simulator across random seeds takes ~4 hours vs ~2 hours for #1–#3.
