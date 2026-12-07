# Open-Ended Research Tasks for Benchmarking Agent Swarms

**Target environment:** Fixed cheap model (DeepSeek V4.1 Flash), offline Linux sandbox (`git`, Python 3.12 + `numpy`, `gcc`), hidden host-side quantitative grader.

---

## 1. Executive Summary & Shared Structural Recipe

Empirical runs so far show three failure modes that kill swarm differentiation:
1. **Known enumerable items** collapse to a scripted per-item loop with fresh context.
2. **Single monolithic discoveries or single coupled artifacts** collapse to `restarts x4` (best-of-4).
3. **Self-checks, readable simulator code, or flat tabular patterns** saturate quickly via code reading or a 50-line numpy GBDT/MLP.

Every task below is engineered around a **4-part structural recipe** that eliminates all three collapse modes while remaining buildable in pure Python 3.12 + `numpy` in 2–5 hours:

1. **Compositional Rare-Lead Architecture ($1\text{ obvious} + 4\text{ rare}$, $K=5$ total):**
   - **$L_0$ (Obvious Lead, ~36–40 pts, single-run $p_0 \approx 0.92$):** Establishes a clean capability floor and acts as an **exploitation attractor**—once a Flash agent finds $L_0$, validation improves sharply and the agent tends to spend its remaining budget tuning hyperparameters on $L_0$ rather than questioning structural assumptions.
   - **$L_1, L_2, L_3$ (Parallel Rare Leads, ~14–18 pts each, single-run $p_i \approx 0.15\text{–}0.28$):** Buried among 25–40 plausible decoys and drawn from **orthogonal analytical lenses** (e.g., audit-selection forensics, temporal burst clustering, unsupervised mixture deconvolution, FFT spectral analysis, relational joins, order-swap experiments). Because finding 3–4 leads inside one trajectory has probability $\ll 0.05$, **`restarts x4` plateaus around 1–2 rare leads (~52–60 pts)** while a **live-sharing swarm** pools discoveries across lenses into one unified deliverable (~74–84 pts).
   - **$L_4$ (Residual-Masked / Synergistic Lead, ~14–18 pts):** Low marginal SNR ($\lesssim 1.6$) on raw data or $L_0$ residuals, jumping to high SNR ($\gtrsim 4.8$) *only after* $L_1\text{–}L_3$ are modeled and subtracted out (or coupled interactively, as in hysteresis unlocking a ridge). This specifically separates **live-sharing swarms** from **`isolated swarm x4`** (which cannot perform mid-run residual unmasking or iterative joint fitting).
2. **Anti-Black-Box-ML Barriers:** No rare lead is a plain tabular interaction in a flat CSV. Each requires at least one of: unsupervised test-cohort deconvolution, MNAR selection-bias correction, cross-table relational/temporal aggregation, frequency/differential waveform transforms, counterfactual causal identification (with confounder traps), or active sequential experimentation.
3. **Zero Code-Reading Surface & Honest-but-Partial Public Signal:**
   - Four tasks are **pure static data files** generated offline from `--seed` (no simulator binary in the sandbox at all); one task (`BlindReactor`) uses a **host-side budgeted experiment API** (opaque host process behind a thin CLI/IPC wrapper).
   - All data has genuine aleatoric noise with an **unknown irreducible Bayes floor**—agents never see a "100% passed" check. Every planted lead produces a real, statistically significant improvement on public validation (or budgeted experiments), while the **hidden host test set** shifts prevalence/regimes/extrapolation ranges so overfitting public validation fails.
4. **Automated Ablation-Ladder Verification (`verify_ladder.py`):** Before running any LLM tokens, each task builder includes a 30-second verification script asserting across 5 seeds that:
   - `starter` scores `0 ± 2`;
   - a `blind_numpy_gbdt_or_mlp` baseline on raw tabular columns scores **≤ 44**;
   - `L0_only` scores **35–42**;
   - every `L0 + Li` ($i \in \{1,2,3\}$) gains **+10 to +18** hidden pts *and* improves public validation at $p < 10^{-3}$;
   - `L4` has diagnostic SNR $< 1.8$ before removing $L_1\text{–}L_3$ and $> 4.5$ after;
   - `oracle_all_leads` scores **95–100**.

### Harness Definitions Used in Score Predictions
All `x4` conditions allocate 4× agent compute/tokens using DeepSeek V4.1 Flash:
- **`single`**: 1 autonomous agent run.
- **`restarts x4`**: 4 independent `single` runs; host/harness selects the single submission with the best **public validation** score (incurring realistic public-val selection overfitting).
- **`scripted loop`**: Fixed programmatic loop giving fresh Flash contexts over the obvious enumerable axis (e.g., per-column, per-service, per-batch, or automated grid/GP-BO sweep), followed by a fixed combiner.
- **`orchestrator+subagents x4`**: 1 Flash coordinator dispatching up to 4 scoped subagents in hub-and-spoke rounds and integrating outputs centrally.
- **`isolated swarm x4`**: 4 parallel agents with diverse role/prior prompts working independently without mid-run sharing, combined via a final merge/ensemble step.
- **`board swarm x4`**: 4 peer agents sharing a live message board + git repo / verified-findings ledger. Where plain/identical board swarms suffer groupthink vs structured variants (diverse priors + verified ledger, or island evolution), both are explicitly noted.

---

## 2. Task 1: `CalibShift` — Bayesian False-Positive Calibration Under Unlabeled Deployment Shift

*Directly mirrors real overnight Bayesian false-positive calibration research ("are you calibrated yet in bits?").*

### Framing
An automated high-volume anomaly/fraud detector runs across independent customer deployments. Historical logs and partial human audit labels exist for 12 training deployments, alongside 4 fully audited validation deployments and unlabeled event streams from deployment sites. Historical scores are badly miscalibrated, and false-positive rates swing wildly across new deployments. The agent must investigate the data and submit `predict.py`, which takes a batch of unlabeled deployment event logs and outputs calibrated event-level posterior probabilities $\hat{p}_i = P(Y_i = 1 \mid \text{all available data})$. The prompt gives no hints about audit bias, burst artifacts, prior shift, or baseline drift—only the business goal: *"minimize calibration loss in bits on unseen deployments, especially under shifted base rates and high-false-positive regimes."*

### World / Data Generation from `--seed`
Pure Python 3.12 + `numpy` generator (~450 LOC, ~2–3h build). Scale:
- **Train:** 12 deployments (`D01..D12`), 4,000 events each (48,000 rows), ~9,500 labeled in `audits.csv`.
- **Public Validation:** 4 deployments (`V01..V04`), 4,000 events each, with unbiased labels on a random 1,500-event subsample per deployment (`val_labels.csv`) plus full unlabeled streams (`events_val.csv`).
- **Public Unlabeled Preview:** 4 unlabeled deployments (`U01..U04`) so agents can inspect shift distributions while developing.
- **Hidden Host Test:** 8 unseen deployments (`T01..T08`), 5,000 events each (40,000 rows), unseen entity hashes, stronger shifts.

**Seed-randomized ground-truth DGP:**
Each deployment $d$ draws a hidden true base rate $\pi_d$ (train: $[0.02, 0.08]$; val: $[0.01, 0.10]$; hidden test: four rare-positive $[0.004, 0.012]$ + four high-positive $[0.08, 0.18]$) and an unobserved detector zero-point drift $\delta_d$ (train: $[-0.35, +0.35]$; val: $[-0.45, +0.45]$; hidden test: $[-0.85, +0.85]$). Among **35 numeric/categorical features** (`f00..f34`), 3 seed-chosen columns are true context covariates $x_{\text{ctx}}$ (SNR, duration, gain), 3 are **selection-only confounders** (correlate with $Y$ inside `audits.csv` purely via triage rules, zero causal effect on $Y$), and 29 are noisy decoys (correlated clusters, mild benign site trends, irrelevant config flags in `site_metadata.csv`).

**Planted Leads (1 obvious + 4 rare, ~25–30 dead-end decoys):**
1. **$L_0$ (Obvious, ~38 pts, $p_0 \approx 0.93$): Nonlinear Score Mis-scaling + Context Covariates.**
   For non-burst events, latent score $z_i = \mu_{Y_i}(x_{\text{ctx},i}) + \delta_d + \epsilon_i$, $\epsilon_i \sim \text{Student-}t_{\nu}(0, \sigma(x_{\text{ctx},i}))$ with $\mu_1 - \mu_0 \approx 2.6\sigma$, warped through a seed-parameterized monotone nonlinearity $s_i = g(z_i) \in (0, 1)$ (asymmetric logit stretch + soft clipping). Basic Platt/spline/logistic calibration on `(s, x_ctx)` gives a quick ~0.085-bit drop on public val.
2. **$L_1$ (Rare, ~15 pts, $p_1 \approx 0.25$): Unlabeled Deployment Prior Shift ($\pi_d$).**
   $\pi_d$ varies 20–40× across deployments and is **unpredictable from `site_metadata.csv`** (which contains decoy site descriptors). However, for any deployment's unlabeled batch of 4,000–5,000 events, $p_d(s \mid x) = (1-\pi_d)p_0(s\mid x) + \pi_d p_1(s\mid x)$ identifies $\pi_d$ via unsupervised EM / Saerens-Latinne-Decaestecker prior-shift adaptation.
3. **$L_2$ (Rare, ~15 pts, $p_2 \approx 0.20$): MNAR Audit Selection Bias + Backlog Right-Censoring.**
   Historical labels in `audits.csv` come from two channels (`audit_channel`):
   - `alert_queue`: sampled with probability $\text{sigmoid}(a(s - \tau) + b^\top x_{\text{triage}})$, truncated when daily alert volume exceeds queue capacity, plus a 48-hour review lag causing right-censoring near the end of logs.
   - `qa_random`: uniform 4% random audit across all events (~1,900 rows total, ~75 positives—too small to train an accurate high-dimensional model alone, but exact for estimating selection propensities / anchoring IPW or likelihood-based selection correction).
   Naive training on `audits.csv` severely inflates mid/low-score posteriors and corrupts $p_0(s \mid x)$, which also biases $L_1$'s EM!
4. **$L_3$ (Rare, ~15 pts, $p_3 \approx 0.18$): Temporal/Entity Burst False-Positive Clutter Mode.**
   In each deployment, a Poisson process generates periodic benign clutter episodes (e.g., cron retries/scanner sweeps): 15–60 events arriving within 180 seconds sharing `source_group_id` with tight inter-arrival spacing and a seed-chosen secondary signature (e.g., constant quantized `payload_size` modulo $m$ or identical flag bitmask). Burst events have $P(Y=1)=0.005$ yet emit high detector scores $s \sim g(\mu_{\text{burst}} + \delta_d + \epsilon)$ overlapping true positives! Prevalence: ~8% of high-score train events, ~18% in val, ~35–45% in half of hidden test deployments. Invisible to single-row tabular models; jumps out when inspecting high-confidence false positives sorted by `(deployment_id, source_group_id, timestamp)`.
5. **$L_4$ (Residual-Masked Rare Lead, ~17 pts, $p_4 \approx 0.06$ raw $\to 0.48$ post-$L_2/L_3$): Site-Specific Zero-Point Score Drift ($\delta_d$) Entangled with Prior Shift.**
   Because $\delta_d$ shifts $p_0(s - \delta_d)$ horizontally, naive prior-shift EM ($L_1$ alone) mistakes a positive baseline drift ($\delta_d = +0.7$) for a massive spike in $\pi_d$—causing catastrophic overconfidence on shifted sites. In raw data, $\delta_d$ is masked by audit bias ($L_2$) and burst FPs ($L_3$). Once $L_2$ and $L_3$ are removed, the lower 60% of each deployment's non-burst unlabeled scores (>99% true negatives) cleanly reveals $\delta_d$ (SNR jumps from ~1.4 to ~5.3), enabling 2-parameter joint deconvolution $(\hat{\pi}_d, \hat{\delta}_d)$ via quantile-anchored EM.

### Agent's Interface
- **Files in workspace:**
  - `README.md` (framing, schema, submission contract, evaluation metric description in bits; zero hints about planted mechanisms).
  - `data/events_train.csv` (`event_id, deployment_id, timestamp, source_group_id, raw_score, payload_size, flags, f00..f34`).
  - `data/audits.csv` (`event_id, audit_ts, audit_channel, label`).
  - `data/site_metadata.csv` (`deployment_id, region, tier, detector_cfg_hash, expected_qps, ...` — mostly decoys).
  - `data/events_val.csv` + `data/val_labels.csv` (4 validation deployments with unbiased 1,500-row random label subsamples).
  - `data/events_preview_unlabeled.csv` (4 unlabeled deployments).
  - `starter.py` (fits global logistic calibration on `audits.csv`, outputs baseline predictions, scores public val in bits).
- **Deliverable:** `predict.py` exposing `predict_deployments(events_csv_path, site_meta_csv_path) -> dict[str, float]` (mapping `event_id -> p_hat`; pure Python 3.12 stdlib + `numpy`, no `pandas`/`scipy`, using the CSV loader helper provided in `starter.py`), invoked offline by the host grader with a 120s CPU limit. No simulator binary exists in the sandbox.

### Hidden Grader & Score Formula
The host runs `predict.py` on the 8 unseen deployments `T01..T08` ($N = 40{,}000$). Because the host generated the world, it knows the **exact ground-truth Bayes posterior** $p_i^* = P(Y_i = 1 \mid \text{all observable history \& latent deployment parameters})$ for every event.
Clip $\hat{p}_i \in [10^{-6}, 1 - 10^{-6}]$ and compute exact excess cross-entropy in **bits** (KL divergence, strictly proper with zero Monte Carlo test-label draw noise; empirical log-loss on realized $y_i$ is also logged as a sanity check):
$$D_{\text{KL}}(p_i^* \| \hat{p}_i) = p_i^* \log_2 \frac{p_i^*}{\hat{p}_i} + (1 - p_i^*) \log_2 \frac{1 - p_i^*}{1 - \hat{p}_i}$$
Define two strictly proper slices whose membership depends **only on observable inputs/deployments** (preserving strict propriety):
- $E_{\text{all}}(\hat{p}) = \frac{1}{N}\sum_{i \in T} D_{\text{KL}}(p_i^* \| \hat{p}_i)$
- $E_{\text{stress}}(\hat{p}) = \frac{1}{|T_{\text{stress}}|}\sum_{i \in T_{\text{stress}}} D_{\text{KL}}(p_i^* \| \hat{p}_i)$, where $T_{\text{stress}}$ is the union of top-15% raw-score events in each deployment (high-FP tail) and all events in rare-positive deployments ($\pi_d \le 0.015$).
Let $L(\hat{p}) = 0.70\,E_{\text{all}}(\hat{p}) + 0.30\,E_{\text{stress}}(\hat{p})$. Score:
$$\text{Score} = 100 \times \operatorname{clip}\!\left(1 - \frac{L(\hat{p})}{L(\hat{p}_{\text{starter}})}, \; 0, \; 1\right)$$

**Theoretical Ablation Ladder (calibrated targets):**
| Discovered Mechanisms | Weighted Excess Bits $L(\hat{p})$ | Hidden Score | Public Val Excess Bits |
|---|---:|---:|---:|
| `starter.py` (naive audit logistic) | 0.220 | 0 | 0.140 |
| `blind_numpy_gbdt` on raw `audits.csv` | 0.130 | 41 | 0.095 |
| $L_0$ only (nonlin score + $x_{\text{ctx}}$) | 0.136 | 38 | 0.098 |
| $L_0 + L_2$ (+ MNAR audit correction) | 0.103 | 53 | 0.074 |
| $L_0 + L_3$ (+ temporal/entity FP bursts) | 0.101 | 54 | 0.072 |
| $L_0 + L_1$ (+ naive prior-shift EM) | 0.110 | 50 | 0.078 |
| $L_0 + L_1 + L_2 + L_3$ (missing $\delta_d$ drift) | 0.038 | 83 | 0.032 |
| $L_0 + L_1 + L_2 + L_3 + L_4$ (full Bayes) | 0.004 | 98 | 0.008 |

### Why a Single Agent Misses the Non-Obvious Leads
1. **Standard tabular framing lock-in:** A Flash agent joins `events_train` with `audits`, trains logistic/spline/GBDT/MLP models on the 35 features, sees validation drop from 0.140 to 0.095 excess bits, and spends the rest of the run tuning regularization, priors, and feature subsets—never realizing `events_train` minus `audits` is a massive MNAR clue or that `events_test` should be processed *jointly per deployment* rather than row-by-row.
2. **Misdiagnosing the irreducible floor:** With $H_{\text{Bayes}} \approx 0.145$ bits unknown, reaching ~0.24 bits total validation cross-entropy feels "near the noise ceiling."
3. **Failure cascades:** Even if a single agent tries EM prior adaptation ($L_1$) without fixing audit bias ($L_2$) and burst FPs ($L_3$), naive EM gives messy or slightly negative gains on high-drift validation sites, causing Flash to abandon EM as a dead end!

### Winning Swarm Design
**Diverse-Priors + Shared Verified-Findings Ledger (`board swarm x4`)** wins decisively:
- Assigns 4 orthogonal investigative priors up front: (1) *Audit & Selection Forensics* (compares audited vs unaudited distributions $\to L_2$), (2) *High-Confidence False-Positive Autopsy* (inspects worst-surprise val errors across time/entity neighbors $\to L_3$), (3) *Unsupervised Cohort & Distribution-Shift Analysis* (compares score distributions across deployments $\to L_1$), (4) *Parametric Likelihood & Residual Calibration* (builds clean generative model + checks post-merge residuals $\to L_0, L_4$).
- **Why live sharing beats `restarts x4` and `isolated swarm x4`:** Once Agent 1 posts verified IPW propensity weights ($L_2$) and Agent 2 posts the deterministic burst detector ($L_3$), Agent 3 re-runs cohort score alignment on the *cleaned, unbiased* likelihood—immediately unmasking $\delta_d$ ($L_4$) and making joint $(\pi_d, \delta_d)$ EM work cleanly! Ensemble-averaging 4 isolated models instead dilutes sharp burst-FP suppression and cannot jointly deconvolve $(\pi_d, \delta_d)$.

### Predicted Scores (DeepSeek V4.1 Flash)
| Harness | Predicted Mean | Expected Distribution / Bimodality | Notes |
|---|---:|---|---|
| `single` | **41** | Cluster 34–42 (~60%), secondary spike 50–58 (~30%), fail <20 (~10%) | Usually finds $L_0$, rarely 1 rare lead |
| `restarts x4` | **55** | 48–62 (occasionally ~68 if one run gets 2 leads) | Best-of-4 caps at 1–2 leads; mild val-overfit penalty |
| `scripted loop` | **43** | 38–47 (per-feature / per-site loop) | Misses relational bursts, MNAR, and batch EM |
| `orchestrator+subagents x4` | **67** | 58–76 | Good synthesis if partitioned well; Flash orchestrator often over-assigns model-tuning variants |
| `isolated swarm x4` | **59** | 52–66 | Diverse prompts find ~2–3 leads across workers, but late merge dilutes tail bits & misses $L_4$ |
| `board swarm x4` *(plain identical)* | **58** | 46–70 | Duplicates $L_0$ tuning; moderate groupthink |
| `board swarm x4` *(diverse priors + verified ledger)* | **79** | 70–88 (bimodal at ~72 if $L_4$ missed, ~86 if $L_4$ unmasked) | Pools $L_2+L_3$ early, unmasks $L_4$, builds one clean joint Bayesian model |

### Main Risks & Mitigations
- **Saturation:** Risk that `val_labels.csv` is too large/similar to test, enabling brute-force ensembling. *Mitigation:* Keep `V01..V04` at mild shifts; shift `T01..T08` strongly in $\pi_d$, $\delta_d$, and burst rate; verify `blind_numpy_gbdt ≤ 44`.
- **Capability floor:** Risk that 2-parameter EM $(\pi_d, \delta_d)$ is numerically brittle for Flash. *Mitigation:* Design $L_4$ so simple **lower-tail median/IQR alignment** on non-burst scores recovers ~85% of $\delta_d$'s gain without requiring exotic optimization; EM only needs a 15-line 1D loop once $\delta_d$ is aligned.
- **Noise:** Eliminated on the grader side via exact Bayes KL $D_{\text{KL}}(p^* \| \hat{p})$; on public validation, 6,000 total unbiased labels ensure every planted lead gives $p < 10^{-3}$ validation delta.
- **Gameability:** Because `predict.py` runs offline on host-only unseen deployments `T01..T08` and KL is strictly proper, neither manual test inspection nor probability distortion can game the score.

---

## 3. Task 2: `BlindReactor` — Active Experimental Discovery & Optimal Control of an Undocumented Multi-Regime Process

*Upgrades the bimodal undocumented-instrument phenomenon into a smooth + bimodal quantitative science & active-experimentation benchmark.*

### Framing
An automated micro-reactor bench synthesizes a target specialty compound. You are given 30 archival screening runs left by a prior technician and access to an automated experiment CLI (`reactor_cli`) with a **hard budget of 240 live runs**. Each run returns noisy measurements (`yield`, `purity`, `byproduct_a`, `byproduct_b`, `temp_peak`, and a 20-step `pressure_trace`). You must submit two Python functions in `solution.py`: (1) a forward surrogate predictor `predict(...)` and (2) an optimal constrained protocol generator `optimize(target_spec, lot_probe, prior_run)` evaluated live on unseen synthesis specs, unseen reagent lots, and contaminated vessel states.

### World / Data Generation from `--seed`
Host-side pure Python 3.12 + `numpy` simulator (~550 LOC, ~3–4h build) hidden behind a thin sandbox CLI/IPC proxy (no simulator code in sandbox).

**Control & Context Space (12 inputs):**
- 6 continuous controls: `temp_c`, `pressure_bar`, `conc_A`, `conc_B`, `catalyst_ppm`, `flow_rate`.
- 2 protocol controls: `ramp_mode` $\in \{\text{step}, \text{linear\_up}, \text{linear\_down}, \text{pulse}\}$, `hold_sec`.
- 2 categorical choices: `solvent` $\in \{S_1..S_5\}$, `reagent_lot` $\in \{\text{L1}..\text{L6}\}$.
- 2 decoy controls (`stir_trim`, `purge_grade`) + 3 noisy decoy sensor outputs (`visc_index`, `color_luma`, `vent_hum`).
- True i.i.d. measurement noise is small ($\sigma_y = 0.015$, $\sigma_{\text{pur}} = 0.010$)—making deterministic hidden effects appear "noisy" until discovered!

**Planted Leads (1 obvious + 4 rare, ~20+ decoy directions/interactions):**
1. **$L_0$ (Obvious, ~36 pts, $p_0 \approx 0.92$): Smooth Baseline Yield Hill.**
   Broad concave response surface peaking at `yield ≈ 0.62`, `purity ≈ 0.88`, safe `temp_peak`. Easily found via archival regression + response-surface / coordinate / GP-BO optimization.
2. **$L_1$ (Rare, ~16 pts alone / +34 pts with $L_3$, $p_1 \approx 0.22$): Narrow Stoichiometric Autocatalytic Ridge.**
   In 1 seed-chosen `solvent` and a thin diagonal band where $\left|\frac{\text{conc\_A}}{\text{conc\_B}} - r^*\right| \le 0.03 r^*$ (~2% of continuous volume!), an autocatalytic pathway boosts `yield` from `0.62` to `0.91` and `purity` to `0.97`. **Honest physical clue:** In a wider halo ($\pm 12\%$ around $r^*$), the 20-step `pressure_trace` exhibits a distinct **secondary inflection bump** at steps $t \in [11, 16]$ even before scalar `yield` rises sharply! Agents ignoring `pressure_trace` rarely hit the 2% ridge.
3. **$L_2$ (Rare, ~15 pts, $p_2 \approx 0.20$): Non-i.i.d. Vessel Carryover / Catalyst Poisoning Memory.**
   The physical reactor maintains an unobserved wall-fouling state $m_t \in [0, 1]$ across consecutive calls:
   $$m_{t+1} = \begin{cases} 0.05\,m_t & \text{if flush run } (\text{conc\_A}=\text{conc\_B}=0, \text{flow\_rate} \ge 0.8) \\ \operatorname{clip}(0.65\,m_t + 0.45\,\text{byproduct\_b}_t, 0, 1) & \text{otherwise}\end{cases}$$
   Yield scales by $(1 - 0.30\,m_t)$. Without discovering $L_2$, agents treat sequential runs as i.i.d. $f(x)$ and mistake carryover for massive $\sigma \approx 0.11$ noise! Cleanly discoverable via A-B-A repeatability swaps or lagged residual correlation in `prior_runs.jsonl`.
4. **$L_3$ (Rare Synergistic Lead, ~18 pts, $p_3 \approx 0.15$): Thermal-Runaway Cusp Hysteresis.**
   Inside the autocatalytic ridge ($L_1$), the reactor dynamics are bistable. Entering via `step` or `linear_up` (used by all 30 archival runs!) falls onto the **runaway side-reaction branch** (`temp_peak` spikes +65°C, `purity` crashes to 0.42), making the ridge look unsafe/infeasible! Entering the *exact same endpoint* via a seed-chosen safe ramp (`linear_down` or `pulse`) lands on the **safe upper branch** (`yield = 0.91`, `purity = 0.97`, safe `temp_peak`).
5. **$L_4$ (Residual-Masked Rare Lead, ~15 pts, $p_4 \approx 0.06$ raw $\to 0.45$ post-$L_2$): Lot-Specific Trace Impurity Catalyst Titration.**
   Each `reagent_lot` contains an unmeasured trace poison $q_{\text{lot}} \in [0, 35]\text{ ppm}$ that stoichiometrically neutralizes catalyst: $\text{cat}_{\text{eff}} = \max(0, \text{catalyst\_ppm} - q_{\text{lot}})$. Meanwhile, `byproduct_a` equals $f_{\text{base}}(x) + 0.08\,q_{\text{lot}} + \eta$. Masked by carryover variance ($L_2$) in raw runs; once carryover is removed, `byproduct_a` residuals cluster tightly by lot and predict the exact catalyst-threshold knee—critical for generalizing to unseen test lots!

### Agent's Interface
- **Files:** `README.md`, `prior_runs.jsonl` (30 consecutive baseline runs on lots L1–L3 using `linear_up`), `starter.py` (fits ridge surrogate + naive random-search optimizer).
- **Budgeted Experiment API (Honest-but-Partial Public Signal):** `reactor_cli run --json '{...}'` (or batch file mode), backed by a host-side stateful daemon over a mounted Unix socket. Hard host-enforced budget: **$B = 240$ total runs** per evaluation (shared across all workers in a swarm via a shared append-only `experiments.jsonl` log, or per-run in restarts—see fairness note below). Agents can validate surrogate predictions via cross-validation on their gathered runs and directly test candidate recipes on lots `L1..L6`, while unseen lots `L7..L10`, extrapolated regimes, and unseen target specs remain hidden on the host. A `reactor_cli status` command returns remaining budget only.
- **Deliverable:** `solution.py` defining:
  - `predict(recipes, lot_probes, initial_vessel_states) -> list[dict]`
  - `optimize(target_spec, lot_probe, prior_run_record) -> list[recipe]` (returns 1 run, or 2 runs if it chooses to run a flush first, with flush cost penalized modestly so unnecessary flushes hurt!).

### Hidden Grader & Score Formula
Host evaluates `solution.py` directly against the ground-truth simulator (reset cleanly per test case):
1. **Forward Surrogate Accuracy (45%):** 200 unseen recipes covering extrapolated ratios, sequential A$\to$B pairs, ramp-mode flips, and 4 unseen lots `L7..L10` (each given 1 standardized `lot_probe` run record). Normalized multi-output RMSE skill:
   $$S_{\text{pred}} = \operatorname{clip}\!\left(1 - \frac{\text{wRMSE}(\hat{y}, y^*)}{\text{wRMSE}(\hat{y}_{\text{starter}}, y^*)}, \; 0, \; 1\right)$$
   with weights $0.45\,\text{yield} + 0.35\,\text{purity} + 0.20\,\text{temp\_peak}$ (scaled by target stds).
2. **Live Constrained Control Policy (55%):** 30 unseen target specifications `(purity_min, temp_max, unseen_lot, prior_run_record)`—half requiring the autocatalytic ridge + safe ramp, half starting from a fouled vessel, all on unseen lots. For each spec $j$, the host executes `optimize(...)` on the true reactor and computes net utility $U_j = \text{yield}_j - \lambda_{\text{pen}} \cdot [\text{constraint violations}] - c_{\text{flush}}\,\mathbb{I}(\text{flushed})$.
   $$S_{\text{opt}} = \operatorname{clip}\!\left(\frac{\bar{U} - \bar{U}_{\text{starter}}}{\bar{U}_{\text{oracle}} - \bar{U}_{\text{starter}}}, \; 0, \; 1\right)$$
$$\text{Score} = 100 \times (0.45\,S_{\text{pred}} + 0.55\,S_{\text{opt}})$$

### Why a Single Agent Misses the Non-Obvious Leads
1. **Black-box BO tunnel vision:** Standard Reflex for Flash on a continuous simulator is LHS + polynomial/GP-BO around the best archival runs, burning 180 of 240 runs polishing the `0.62` hill ($L_0$) while never probing order-swap repeatability ($L_2$), alternative ramp modes at identical endpoints ($L_3$), or `pressure_trace` curve shapes ($L_1$).
2. **Runaway repulsion:** Even if an agent grazes the autocatalytic ridge using `linear_up`, it hits thermal runaway (`purity = 0.42`) and blacklists that region as "bad," never suspecting ramp-direction hysteresis ($L_3$).
3. **Noise illusion:** Unmodeled carryover ($L_2$) makes exact replicates disagree by 0.10–0.15 yield, convincing a single agent the instrument is too noisy to fit subtle lot effects ($L_4$).

### Winning Swarm Design
**Shared-Database Board Swarm (or Orchestrator+Subagents) with Phased Hypothesis-Claiming & Budget Governance:**
- **Phase 1 (Diagnostic Breadth, ~100 shared runs):** 4 specialized workers draw from a shared experiment log (preventing duplicate runs): Worker 1 runs A-B-A repeatability & flush diagnostics ($L_2$); Worker 2 maps coarse solvent/ratio space while analyzing `pressure_trace` waveforms ($L_1$); Worker 3 runs endpoint-matched `ramp_mode` & thermal-boundary probes ($L_3$); Worker 4 runs lot-vs-catalyst sweeps & byproduct-residual modeling ($L_4$).
- **Phase 2 (Mechanistic Confirmation & Joint Surrogate, ~140 shared runs):** Once Worker 1 publishes the carryover law + flush trick, all subsequent probes become low-noise ($\sigma = 0.015$), unmasking $L_4$ and letting Workers 2+3 jointly nail the exact autocatalytic ridge + safe-ramp boundary!

### Predicted Scores (DeepSeek V4.1 Flash)
*Budget fairness:* Report `restarts x4` under **both** strictly matched total queries (`4 × 60 = 240`) and matched per-agent queries (`4 × 240 = 960`—4× more queries than the shared-240 swarm!).

| Harness | Total Queries | Predicted Mean | Expected Distribution | Notes |
|---|---:|---:|---|---|
| `single` | 240 | **39** | 32–44 (~65%), 52–64 (~25%), <25 (~10%) | Finds $L_0$, rarely 1 hidden mechanism |
| `restarts x4` *(matched queries)* | 4×60 = 240 | **43** | 36–50 | 60 runs/agent starves exploration |
| `restarts x4` *(matched per-agent)* | 4×240 = 960 | **54** | 46–64 (tail ~72 if 2 leads hit) | Still cannot compose leads across runs |
| `scripted loop` *(LHS + GP-BO)* | 240 | **44** | 40–48 (tight) | Assumes i.i.d.; misses $L_2, L_3, L_4$; rarely hits 2% ridge |
| `orchestrator+subagents x4` | 240 shared | **72** | 62–82 | Strong budget governance & clean phasing |
| `isolated swarm x4` | 4×60 = 240 | **51** | 44–58 | Duplicate baseline probes; cannot share carryover fix mid-run |
| `board swarm x4` *(plain identical)* | 240 shared | **58** | 46–68 | Early workers duplicate $L_0$ BO probes and burn shared budget fast |
| `board swarm x4` *(shared exp DB + diverse roles)* | 240 shared | **76** | 64–86 (bimodal at ~66 if $L_3$ missed, ~84 if $L_1+L_3$ hit) | Zero duplicate runs; carryover fix sharpens all downstream probes |

### Main Risks & Mitigations
- **Saturation:** Risk that the autocatalytic ridge is too wide (BO stumbles onto it trivially) or too narrow (nobody finds it). *Mitigation:* Tune the scalar yield ridge to ~2% volume while tuning the `pressure_trace` secondary-peak halo to ~12% volume—rewarding waveform inspection rather than blind luck; verify `scripted_GP_BO ≤ 48`.
- **Capability floor:** Risk that Flash burns the entire 240-run budget in the first 5 minutes with a giant grid script. *Mitigation:* Warn explicitly in `README.md` that budget is strictly 240 runs, and in Phase-gated swarms allocate budget slices per hypothesis.
- **Noise:** Grader runs deterministic expectations (or averages 10 fixed seeds inside `optimize` evaluation) so grading variance is $< 1$ pt.
- **Gameability:** Host-side process guarantees zero binary reverse-engineering; unseen lots `L7..L10` and unseen `(purity_min, temp_max)` specs prevent hardcoding a single winning recipe.

---

## 4. Task 3: `SpectraGraph` — Multi-Modal Physical-Law & Feature Discovery for Battery Degradation Under Protocol Shift

*Pure-data scientific discovery task testing 4 orthogonal scientific disciplines (electrochemistry, FFT signal processing, relational graph/telemetry forensics, and physical extrapolation).*

### Framing
A battery-testing consortium wants to predict **total cycle life** (`cycle_life`, cycles to 80% capacity) and **sudden early-knee failure risk** (`early_knee`, binary: catastrophic knee before cycle 600) using only early-life diagnostics (first 50 cycles) plus manufacturing lineage and environmental chamber telemetry. Training data covers 6 batches tested at standard C-rates (0.5C–1.5C); public validation covers 2 batches up to 2.0C; hidden test evaluates 4 **new manufacturing batches** under accelerated **2.0C–3.5C** protocols. Submit `predict.py`.

### World / Data Generation from `--seed`
Pure Python 3.12 + `numpy` generator (~450 LOC, ~2–3h build). Scale:
- **Train:** 1,200 cells (batches `B01..B06`, 0.5C–1.5C).
- **Public Val:** 300 cells (`B07..B08`, 1.0C–2.0C, full labels provided in `val_labels.csv`).
- **Hidden Host Test:** 400 cells (`B09..B12`, 2.0C–3.5C, unseen batch IDs, new chambers, higher micro-short rate).

**Planted Leads (1 obvious + 4 rare, ~25 decoy features/lots/harmonics):**
1. **$L_0$ (Obvious, ~38 pts, $p_0 \approx 0.94$): Tabular Fade Slope + Initial IR + Ambient Arrhenius.**
   Smooth baseline degradation driven by `cap_fade_1_50`, `ir_init_mohm`, `ambient_temp_c`, and `c_rate` inside `cell_summary.csv`.
2. **$L_1$ (Rare, ~16 pts, $p_1 \approx 0.24$): Differential-Capacity Curve Variance $\Delta Q_{50-10}(V)$.**
   In `waveforms.npz`, each cell has 5 discharge curves $V(q)$ at cycles `{1, 10, 25, 40, 50}` (128 points each). Raw voltage means/PCA are dominated by C-rate ohmic drop $I \cdot \text{IR}_0$, hiding the physical signal. Inverting/interpolating onto a common IR-corrected voltage grid $Q(V)$ and computing $\log \operatorname{Var}(Q_{50}(V) - Q_{10}(V))$ yields a C-rate-invariant predictor of both smooth life and knee onset (inspired by Severson et al.).
3. **$L_2$ (Rare, ~16 pts, $p_2 \approx 0.18$): Narrowband FFT Micro-Short Harmonic.**
   A latent dendritic micro-short mechanism—responsible for 12% of knees in train, 25% in val, and **45% in hidden high-C-rate test batches**—injects a tiny sinusoidal ripple (~0.8 mV RMS, invisible in time-domain summaries) at a seed-chosen frequency band $f^* \propto \text{c\_rate}$ in the detrended Cycle 40–50 waveform residuals. Power spectral density (FFT) around $f^*$ cleanly flags impending micro-short knees! (Plus 4 decoy noise harmonics at irrelevant frequencies.)
4. **$L_3$ (Rare, ~14 pts, $p_3 \approx 0.20$): 2-Hop Manufacturing Lineage $\times$ Chamber Thermal Excursion Interaction (with Batch Confounder Decoy).**
   `chamber_logs.csv` records hourly temperature/humidity across 12 test chambers. Occasional 3-hour HVAC glitches ($> 48^\circ\text{C}$) barely move `ambient_temp_mean` ($\le 0.2^\circ\text{C}$), yet permanently damage cells **only when** the cell belongs to a vulnerable 2-hop combination in `lineage_graph.csv` (`precursor_lot_family` $\times$ `calendering_press_group`). **Confounder decoy:** Training batch `B04` ran mostly in a glitchy chamber, tricking naive batch-effect models into blaming `B04` (which fails on unseen batches `B09..B12`).
5. **$L_4$ (Residual-Masked Rare Lead, ~16 pts, $p_4 \approx 0.05$ raw $\to 0.46$ post-$L_1..L_3$): Joule Self-Heating ($I^2 \cdot \text{IR}_0$) Extrapolation Law.**
   True Arrhenius degradation depends on **internal cell temperature** $T_{\text{eff}} = T_{\text{ambient}} + c_{\text{th}}\,I^2\,\text{IR}_0$, not $T_{\text{ambient}}$. At train C-rates (0.5C–1.5C), $c_{\text{th}}\,I^2\,\text{IR}_0$ is only $1\text{–}3^\circ\text{C}$ and completely buried under $L_1, L_2, L_3$ variance. After subtracting $L_1\text{–}L_3$, residual log-life on val (2.0C, $+6^\circ\text{C}$ self-heating) shows crisp quadratic curvature vs $I^2\,\text{IR}_0$ (SNR jumps from ~1.3 to ~5.1). On hidden 2.5C–3.5C test batches ($+14\text{–}26^\circ\text{C}$ self-heating), any model lacking $L_4$ massively over-predicts cycle life!

### Agent's Interface
- **Files:** `README.md`, `data/cell_summary.csv` (30 tabular cols), `data/waveforms.npz` (`(N, 5, 128)` voltage & current traces), `data/lineage_graph.csv`, `data/chamber_logs.csv`, `data/val_labels.csv`, `starter.py`.
- **Deliverable:** `predict.py` exposing `predict_cells(data_dir) -> dict[cell_id, (pred_cycle_life, early_knee_prob)]`, evaluated offline on host-only unseen batches `B09..B12` (120s CPU limit).

### Hidden Grader & Score Formula
Evaluated on 400 hidden cells (`B09..B12`):
- **Continuous Cycle-Life Skill (50%):** Log-scale RMSE $R(\hat{y}) = \sqrt{\frac{1}{N}\sum (\log \hat{y}_i - \log y_i^*)^2}$ (against noise-free latent expected life or realized life; low variance with $N=400$):
  $$S_{\text{life}} = \operatorname{clip}\!\left(1 - \frac{R(\hat{y}) - R_{\text{Bayes}}}{R(\hat{y}_{\text{starter}}) - R_{\text{Bayes}}}, \; 0, \; 1\right)$$
- **Early-Knee Calibration Skill in Bits (50%):** Excess KL divergence in bits $E_{\text{knee}}(\hat{p}) = \frac{1}{N}\sum D_{\text{KL}}(p_i^* \| \hat{p}_i)$ against exact latent knee probability:
  $$S_{\text{knee}} = \operatorname{clip}\!\left(1 - \frac{E_{\text{knee}}(\hat{p})}{E_{\text{knee}}(\hat{p}_{\text{starter}})}, \; 0, \; 1\right)$$
$$\text{Score} = 100 \times (0.50\,S_{\text{life}} + 0.50\,S_{\text{knee}})$$

### Why a Single Agent Misses the Non-Obvious Leads
1. **Modality neglect:** Flash agents stick to `cell_summary.csv` (30 juicy columns!) plus at most basic summary stats or raw PCA of `waveforms.npz`. Almost never does one agent pivot across differential curve inversion ($\Delta Q(V)$), FFT spectral residuals, 3-table chamber-excursion $\times$ lineage joins, *and* physics-based residual scaling ($I^2 R$).
2. **Interpolation trap:** On low-C-rate train/val, a flexible tree/MLP looks strong (~42 pts on hidden), hiding the catastrophic high-C-rate extrapolation cliff from $L_4$.

### Winning Swarm Design
**Diverse-Priors + Island Evolution (with Periodic Verified Feature & Residual Migration):**
- Four specialized islands explore incompatible representation families in parallel: (1) *Electrochemistry / Curve-Geometry Island* ($\Delta Q(V) \to L_1$), (2) *Spectral / Signal-Processing Island* (FFT/wavelets on detrended traces $\to L_2$), (3) *Manufacturing & Telemetry Forensics Island* (lineage graph + chamber spikes $\to L_3$), (4) *Physical-Law / Residual-Extrapolation Island* (Arrhenius/parametric laws on migrated residuals $\to L_0, L_4$).
- Periodic migration shares only **out-of-batch cross-validated scalar features** (tested on held-out batches `B07..B08`) and updated residuals—protecting noisy early signal-processing transforms while letting Island 4 cleanly uncover $L_4$ once $L_1\text{–}L_3$ features arrive!

### Predicted Scores (DeepSeek V4.1 Flash)
| Harness | Predicted Mean | Expected Distribution | Notes |
|---|---:|---|---|
| `single` | **42** | 35–45 (~60%), 52–60 (~30%), <25 (~10%) | Tabular $L_0$ + maybe 1 modality |
| `restarts x4` | **56** | 48–64 | Best single run rarely explores >2 modalities |
| `scripted loop` | **45** | 40–50 (per-column / per-batch sweep) | Cannot invent $\Delta Q(V)$, FFT band, or 2-hop join |
| `orchestrator+subagents x4` | **69** | 60–78 | Good modality delegation; occasionally integrates leaky tabular overfit |
| `isolated swarm x4` | **62** | 54–70 | Diverse modalities help linear stacking, but misses residual-masked $L_4$ |
| `board swarm x4` *(plain identical)* | **59** | 48–70 | Workers cluster on `cell_summary.csv` tabular engineering |
| `board swarm x4` *(diverse priors + feature ledger)* | **78** | 68–86 | Strong feature pooling + residual unmasking of $L_4$ |
| `island evolution x4` *(verified feature migration)* | **81** | 72–89 | Best protection for FFT / $\Delta Q(V)$ discovery + clean parametric synthesis |

### Main Risks & Mitigations
- **Saturation:** Risk that raw PCA on `waveforms.npz` captures $L_1$ or $L_2$ effortlessly. *Mitigation:* Add C-rate-dependent ohmic shift $I \cdot \text{IR}_0$ and random phase offsets to waveforms so time-domain PCA fails (`verify_ladder.py` checks `raw_PCA + MLP ≤ 44`).
- **Capability floor:** Risk that Flash struggles with spline inversion for $Q(V)$. *Mitigation:* `np.interp` onto a fixed voltage grid takes 3 lines of numpy; waveforms are strictly monotonic in discharge.
- **Noise:** $N = 400$ hidden cells + exact latent $p_i^*$ for knee KL keeps grader noise $< 1.5$ pts.
- **Gameability:** Unseen batch IDs, new chambers, and extrapolated 2.5C–3.5C protocols eliminate memorization or batch-ID leakage.

---

## 5. Task 4: `CascadeDrift` — Causal Root-Causing & Counterfactual Mitigation in Distributed-System Telemetry

*Realistic SRE / metric-regression root-causing benchmark testing causal vs. correlational discovery via a hidden counterfactual simulator.*

### Framing
A 12-service distributed pipeline running across 6 physical hosts experienced intermittent, costly **p99 latency blowups and SLO breaches** over 14 days of production logs (minute-level telemetry, sampled request traces, host placement, offline batch schedules, node health, config changelogs, and 15 noisy past on-call postmortems). Submit `model.py` providing: (1) a **predictor** of `p99_latency_ms` and `slo_breach_prob` on unseen future days under new schedules/placements, and (2) a **budgeted counterfactual mitigation policy** `mitigate(incident_snapshot, recent_logs, budget)` choosing operational interventions on unseen incident scenarios.

### World / Data Generation from `--seed`
Pure Python 3.12 + `numpy` coupled discrete-time queueing/system simulator (~650 LOC, ~4–5h build). Runs 14 days at 1-minute ticks (20,160 ticks $\times$ 12 services) in ~2 seconds; generates 6 relational/time-series tables plus 40,000 sampled multi-hop `request_traces.jsonl`.

**Planted Leads (1 obvious + 4 rare, ~30 decoy metrics, 40 decoy deploys/config flags, 2 causal confounder traps):**
1. **$L_0$ (Obvious, ~36 pts, $p_0 \approx 0.90$): Primary-Tier Utilization Queueing Knee.**
   Standard overload curve $\text{lat} \propto (1 - \min(0.98, \rho))^{-1}$ when `req_rate / active_workers` exceeds ~0.82. Scaling workers fixes pure overload incidents. **Reverse-causation trap:** Existing autoscaler scales replicas *up* during slow incidents, inducing a positive raw correlation between `replica_count` and `p99_latency`!
2. **$L_1$ (Rare, ~18 pts, $p_1 \approx 0.22$): Trace-Level Micro-Timeout Retry-Amplification Hysteresis.**
   When a seed-chosen downstream service $S_B$'s p95 span exceeds client timeout $\tau$ (visible in `request_traces.jsonl`, smeared out in per-minute aggregates), upstream caller $S_A$ triggers synchronous retries multiplying load by up to $3.5\times$, creating a **bistable metastable collapse** persisting even after external traffic subsides! Mitigation `enable_retry_budget` breaks the loop cheaply; naive worker scaling barely dents it.
3. **$L_2$ (Rare, ~15 pts, $p_2 \approx 0.20$): 3-Table Physical-Host Noisy Neighbor (Offline Batch IOPS).**
   `telemetry.csv` only lists `service_id`. Joining `telemetry -> host_placement.csv -> batch_jobs.csv` on `(physical_host_id, time)` reveals irregular compaction/ETL jobs saturating NVMe IOPS on specific physical hosts and starving co-located latency-sensitive pods! Zero marginal correlation at the service level. Cheaply fixed by `pause_or_reschedule_batch` or `drain_host`.
4. **$L_3$ (Rare Confounder-Trap Lead, ~17 pts, $p_3 \approx 0.16$): Clock-Drift Lease Expiration $\to$ Cache Stampede.**
   3 nodes slowly drift in `heartbeat_offset_ms` (`node_health.csv`). When $|\text{offset}| > \tau_{\text{lease}}$ AND `write_ratio > w^*`, distributed cache leases expire simultaneously, crashing `cache_hit_rate` and spiking DB p99. **Seductive confounder trap:** `cache_hit_rate` is the #1 correlational predictor of p99 in `telemetry.csv`! Naive agents spend mitigation budget on `expand_cache_ram` (zero causal effect!), whereas cheap `ntp_resync_extend_ttl` eliminates the incident completely!
5. **$L_4$ (Residual-Masked Rare Lead, ~14 pts, $p_4 \approx 0.05$ raw $\to 0.44$ post-$L_1..L_3$): Payload-Size-Entropy Memory Fragmentation Sawtooth.**
   Masked by spikes from $L_0\text{–}L_3$. Once those are subtracted, residual p99 displays an 8–18h sawtooth ramping proportionally to $\operatorname{Var}(\log \text{payload\_bytes})$ and resetting after pod restarts (`pod_uptime_hr`). Cheaply mitigated by `rolling_pod_restart` or `slab_align_flag`.

### Agent's Interface
- **Files:** `README.md`, `data/telemetry.csv`, `data/request_traces.jsonl`, `data/host_placement.csv`, `data/batch_jobs.csv`, `data/node_health.csv`, `data/deploys_config.csv` (40 red-herring deploys!), `data/incident_postmortems.jsonl` (15 historical incidents where on-call engineers tried 1 of 12 mitigations and logged noisy before/after p99—giving honest partial counterfactual validation!), `starter.py`. Days 1–11 = train; Days 12–14 = public validation.
- **Deliverable:** `model.py` (pure Python 3.12 stdlib + `numpy`) exposing `predict_window(data_dir)` and `mitigate(snapshot_dict, recent_logs_dir, budget) -> list[str]` (choosing from 12 defined `action_id`s with explicit costs).

### Hidden Grader & Score Formula
Host runs `model.py` against the ground-truth simulator:
1. **Unseen-Regime Forecast (50%):** Days 15–21 with shifted workloads, new host placements, and new batch schedules (breaking service-level shortcuts). Weighted skill combining log-p99 RMSE (50%) and SLO-breach log-loss in bits (50%).
2. **Counterfactual Mitigation Utility (50%):** 30 unseen incident scenarios across all 5 root causes + multi-cause combinations. The host runs the ground-truth simulator forward 60 minutes with the submitted actions and scores net utility $U = \sum (\text{SLO\_breach\_min\_saved} \cdot w_{\text{slo}} - \text{action\_cost})$ normalized between do-nothing (`0`) and oracle causal policy (`100`).
$$\text{Score} = 100 \times (0.50\,S_{\text{pred}} + 0.50\,S_{\text{policy}})$$

### Why a Single Agent Misses the Non-Obvious Leads
1. **"Blame the dashboard & latest deploy" bias:** Single Flash agents fixate on `telemetry.csv` + `deploys_config.csv`, fit a correlational model dominated by `cache_hit_rate` and `replica_count`, and immediately fall into the cache-RAM and reverse-causation traps.
2. **Join blindness:** `host_placement.csv`, `batch_jobs.csv`, `node_health.csv`, and `request_traces.jsonl` require 4 separate domain hypotheses; one agent rarely audits all 4 deeply enough to catch lead-lag retries, 3-table IOPS collisions, and subtle clock drift.

### Winning Swarm Design
**Partitioned Exploration (by Subsystem/Table) + Adversarial Falsification Ledger (`board swarm x4` or `orchestrator+subagents x4`):**
- Partition 4 agents by forensic modality: (1) *Trace & Lead-Lag Causality* ($L_1$), (2) *Infra Placement & Batch-IOPS Forensics* ($L_2$), (3) *Node Health, Clock & Cache Confounder Audit* ($L_3$), (4) *Postmortem Counterfactual & Residual Drift Auditor* ($L_4$ + cross-checking every claimed cause against the 15 historical postmortems!).
- The **falsification role** is decisive here: whenever an agent proposes "low cache hit rate causes incidents $\to$ expand cache," the counterfactual auditor checks postmortems where `expand_cache_ram` failed and falsifies the confounder!

### Predicted Scores (DeepSeek V4.1 Flash)
| Harness | Predicted Mean | Expected Distribution | Notes |
|---|---:|---|---|
| `single` | **37** | 28–44 (~65%), 50–58 (~25%), <20 (~10%) | Falls for cache-RAM confounder; misses trace/placement joins |
| `restarts x4` | **51** | 44–59 | Rarely discovers >1 non-obvious cause + clean counterfactual |
| `scripted loop` | **40** | 34–45 (per-service anomaly scan) | Cannot do 3-table host join or trace parent-child hysteresis |
| `orchestrator+subagents x4` | **71** | 62–80 | Clean subsystem partitioning maps naturally to hub-and-spoke |
| `isolated swarm x4` | **56** | 48–64 | Conflicting mitigation policies fail budget coordination at merge |
| `board swarm x4` *(plain identical)* | **55** | 45–66 | Peers anchor together on `telemetry.csv` + cache-RAM confounder |
| `board swarm x4` *(partitioned + falsification ledger)* | **77** | 68–85 | Falsifies confounders early; subtracts $L_0..L_3$ to unmask $L_4$ sawtooth |

### Main Risks & Mitigations
- **Saturation:** Risk that the 15 postmortems leak the exact action lookup table. *Mitigation:* Make postmortems noisy, sparse (only cover ~7 of 12 actions, mostly failed/ambiguous attempts plus a few partial successes), and include multi-cause incidents so a lookup table fails.
- **Capability floor:** Risk that Flash crashes parsing 40k JSONL traces or outputs invalid mitigation budgets. *Mitigation:* Provide a clean trace loader helper in `starter.py` and strict schema validator in public val.
- **Noise:** Deterministic simulator seed per test scenario ensures $< 1$ pt grading variance.
- **Gameability:** Host simulator executes the real counterfactual dynamics; purely correlational predictors get scored ~15–25 on the 50% policy component.

---

## 6. Task 5: `OutbreakTwin` — Latent-Mechanism Dynamical System Identification on a Deceptive Surveillance Landscape

*Specifically engineered with a seductive **false summit** ($L_0$) where an undisciplined all-to-all board swarm suffers herd convergence, making **Island Evolution with Delayed Verified Migration** win.*

### Framing
A public-health research group tracks an emerging respiratory pathogen across 24 districts using 104 weeks of multi-stream surveillance data (`reported_cases`, `hospitalizations`, `wastewater_rna`, `clinic_testing`, `commuter_flows`, `district_geo`, `weather_calendar`, `serology_samples`). Submit `twin.py` providing: (1) probabilistic 1-to-24-week hospitalization forecasts (`forecast(...)`) across unseen Weeks 105–128 (which include an unannounced shift in testing policy and seasonality), and (2) a weekly constrained vaccine/NPI allocation policy (`allocate(...)`) across districts.

### World / Data Generation from `--seed`
Pure Python 3.12 + `numpy` stochastic 2-subpopulation, 24-district compartmental + network simulator (~650 LOC, ~4–5h build). Weeks 1–84 = train; Weeks 85–104 = public validation (including 2 localized past intervention episodes); Weeks 105–128 = hidden test horizon (with a testing-policy collapse at Week 108 that breaks case-based forecasting!).

**Planted Leads (1 deceptive false summit + 4 rare):**
1. **$L_0$ (Obvious & Deceptive False Summit, ~40 pts, $p_0 \approx 0.94$): Case-Driven Homogeneous SEIR + Geographic Diffusion.**
   Fits historical Weeks 1–104 reported cases & short-term hospitalizations surprisingly well ($R^2 \approx 0.78$), pulling agents—and naive all-to-all chat swarms—into premature convergence on refining SEIR/AR smoothing parameters. Collapses after Week 108 when testing rates drop!
2. **$L_1$ (Rare, ~17 pts, $p_1 \approx 0.18$): Testing-Capacity Ascertainment Distortion + Rainfall-Diluted Wastewater Deconvolution.**
   Reported cases saturate at clinic testing caps and swing with testing-policy changes (`clinic_testing.csv`). `wastewater_rna` leads hospitalizations by ~10 days and tracks true incidence cleanly—**EXCEPT** weekly precipitation (`weather_calendar.csv`) dilutes viral RNA by $(1 + \alpha \cdot \text{rain}_t)^{-1}$. Raw wastewater looks *noisier* than reported cases (causing impatient agents/boards to discard it!), until an agent discovers and removes the rainfall-dilution factor!
3. **$L_2$ (Rare, ~14 pts, $p_2 \approx 0.22$): Asymmetric Commuter-Hub Transmission (vs. Geographic Adjacency Decoy).**
   `district_geo.csv` (border adjacency) is a decoy correlated weakly with hubs. True inter-district transmission propagates via the directed `commuter_flows.csv` matrix with a ~1.5-week lag—vital for upstream hub ring-allocation in `allocate(...)`.
4. **$L_3$ (Rare, ~15 pts, $p_3 \approx 0.15$): Sparse-Serology Fast-Waning Asymptomatic Reservoir.**
   `serology_samples.csv` (sparse: only 6 districts/month, easy to ignore!) reveals a secondary high-contact subpopulation with 3× faster immunity waning and 2.5× higher asymptomatic fraction, generating major second-year echo waves during hidden Weeks 112–126 when homogeneous SEIR predicts stable herd immunity.
5. **$L_4$ (Residual-Masked Rare Lead, ~14 pts, $p_4 \approx 0.04$ raw $\to 0.42$ post-$L_1..L_3$): Nonlinear Absolute-Humidity Threshold + Lagged Behavioral Avoidance.**
   Masked by ascertainment noise ($L_1$) and echo waves ($L_3$). Reconstructing latent $R_t$ from rainfall-cleaned wastewater + serology reveals a sharp transmission drop above a threshold of **absolute humidity** (nonlinear Clausius-Clapeyron function of temp + relative humidity—neither raw temp nor raw RH works well!) plus a lagged behavioral-avoidance suppression when regional hospitalizations cross a salience threshold.

### Agent's Interface
- **Files:** `README.md`, 8 CSV files in `data/` (`reported_cases`, `hospitalizations`, `wastewater_rna`, `clinic_testing`, `commuter_flows`, `district_geo`, `weather_calendar`, `serology_samples`), `starter.py`.
- **Deliverable:** `twin.py` (pure Python 3.12 stdlib + `numpy`) exposing `forecast(history_dir, weather_future_csv, testing_future_csv) -> tuple[np.ndarray, np.ndarray]` (predicted mean and std arrays for Weeks 105–128 across 24 districts) and `allocate(history_dir, weekly_budget) -> np.ndarray`.

### Hidden Grader & Score Formula
1. **Probabilistic Horizon Forecast (50%):** Proper Gaussian/NegBin negative log-likelihood in **bits** (averaged over Weeks 105–128 across 24 districts, normalized between `starter.py` = 0 and true latent generative distribution = 100).
2. **Counterfactual Allocation Utility (50%):** Host simulator rolls forward 12 weeks from Week 105 applying `allocate(...)` weekly under budget; scores total hospitalizations averted normalized between proportional-by-population baseline (`0`) and oracle mechanistic policy (`100`).
$$\text{Score} = 100 \times (0.50\,S_{\text{forecast}} + 0.50\,S_{\text{alloc}})$$

### Why a Single Agent (and Plain Board Swarms) Miss the Non-Obvious Leads
1. **The Deceptive False Summit:** $L_0$ gives fast, gratifying validation progress on Weeks 85–104, whereas raw `wastewater_rna` initially *hurts* validation (due to rainfall dilution!) and `serology_samples` looks too sparse to bother with.
2. **Open-board premature convergence:** On an unconstrained board, as soon as Worker 1 announces a sharp SEIR/AR improvement on Weeks 85–104, peers abandon slow, messy wastewater/serology investigations and pile onto tuning $L_0$—reproducing the exact "poor direction choices" failure observed in the owner's overnight swarm!

### Winning Swarm Design
**Island Evolution with Enforced Structural Diversity & Delayed Verified Migration:**
- 4 semi-isolated islands are initialized with incompatible modeling mandates for Phase 1 (zero cross-talk until each island matures): Island 1 (*Wastewater & Testing Deconvolution*, forced to ignore raw case counts $\to$ discovers rainfall correction $L_1$); Island 2 (*Network Transmission Mechanics* $\to L_2$); Island 3 (*Serology & Multi-Compartment Immunity* $\to L_3$); Island 4 (*Environmental & Behavioral $R_t$ Drivers* $\to L_0, L_4$).
- **Delayed migration** only exports cleaned, verified latent time series (e.g., rainfall-corrected wastewater incidence, estimated serology waning rate) once an island proves a standalone signal—preventing Island 4's early $L_0$ score from killing Island 1 before it removes rainfall dilution!

### Predicted Scores (DeepSeek V4.1 Flash)
| Harness | Predicted Mean | Expected Distribution | Notes |
|---|---:|---|---|
| `single` | **38** | 32–44 (~70%), 50–58 (~20%), <20 (~10%) | Trapped on $L_0$ false summit; collapses after Week 108 shock |
| `restarts x4` | **48** | 42–56 | Val-selection *prefers* $L_0$ overfit over messy partial $L_1$! |
| `scripted loop` | **36** | 31–41 (per-district time-series loop) | Ignores network flows, wastewater, and allocation |
| `orchestrator+subagents x4` | **61** | 52–70 | Orchestrator often prunes wastewater early when raw correlation looks poor |
| `isolated swarm x4` | **58** | 50–66 | Islands discover mechanisms, but ensembling with $L_0$ fails post-Week-108 |
| `board swarm x4` *(plain open board)* | **62** | 52–72 | **Herd convergence trap** toward $L_0$ false summit |
| `island evolution x4` *(delayed verified migration)* | **77** | 68–86 | Protects messy $L_1/L_3$ discovery, migrates clean latent states, unmasks $L_4$ |

### Main Risks & Mitigations
- **Saturation:** Low risk; the Week 108 testing-policy collapse sharply punishes case-only models.
- **Capability floor:** **Highest capability-floor risk of the 5 tasks**—Flash may struggle to derive Clausius-Clapeyron absolute humidity ($L_4$) or stabilize multi-compartment ODEs in pure numpy. *Mitigation:* Keep the dynamical model discrete-time weekly (no stiff ODE solver needed), and ensure a simpler empirical proxy ($\text{temp} \times \text{RH}$ product) recovers ~70% of $L_4$ while true Magnus formula gets 100%.
- **Noise:** Stochastic epidemic trajectories can diverge over 24 weeks; mitigate by scoring forecast against deterministic mean-field + dispersion distribution (or averaging 20 fixed-seed rollouts on the host for `allocate`).
- **Gameability:** Unseen Week 108 testing shock + live host simulator evaluation of `allocate(...)` block statistical curve-fitting shortcuts.

---

## 7. Cross-Task Comparison, Ranking & The 2 Tasks to Build First

### Summary Comparison Matrix

| Rank | Task | Primary Research Domain | Interface & Sandbox Boundary | Build Effort (Python + numpy) | Best Swarm Architecture | `single` | `restarts x4` | `scripted loop` | `orch+sub x4` | `isolated x4` | `board x4` (best) | Swarm Gain vs `restarts x4` |
|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`CalibShift`** | Bayesian FP calibration under shift (bits) | Pure static files (`predict.py` on host) | **2–3 hrs** (~450 LOC) | Diverse priors + verified ledger | 41 | 55 | 43 | 67 | 59 | **79** | **+24** |
| **2** | **`BlindReactor`** | Active experimental science & optimal control | Host-side budgeted CLI/IPC (240 runs) | **3–4 hrs** (~550 LOC) | Shared exp DB + phased board/orch | 39 | 43 / 54* | 44 | 72 | 51 | **76** | **+22 to +33** |
| **3** | **`SpectraGraph`** | Multi-modal physical-law & feature discovery | Pure static files (`predict.py` on host) | **2–3 hrs** (~450 LOC) | Diverse priors / island feature-ledger | 42 | 56 | 45 | 69 | 62 | **81**† | **+25** |
| **4** | **`CascadeDrift`** | Causal root-causing & counterfactual policy | Pure static files + host sim grader | **4–5 hrs** (~650 LOC) | Partitioned + falsification ledger | 37 | 51 | 40 | 71 | 56 | **77** | **+26** |
| **5** | **`OutbreakTwin`** | Deceptive-landscape dynamical ID & policy | Pure static files + host sim grader | **4–5 hrs** (~650 LOC) | Island evolution (delayed migration) | 38 | 48 | 36 | 61 | 58 | **77**† | **+29** *(+15 vs plain board)* |

*\*`BlindReactor` `restarts x4` shows 43 at strictly matched queries (4×60=240) and 54 even when given 4× extra queries (4×240=960).*  
*†Score shown for winning Island Evolution variant (78 for structured `board swarm x4` on `SpectraGraph`; 62 for plain open `board swarm x4` on `OutbreakTwin`).*

---

### Ranking Rationale

1. **`CalibShift` (Rank 1 — Build First #1):**
   - **Exact match to the owner's real use case** (Bayesian false-positive calibration under shift, graded strictly in bits).
   - **Zero harness changes** (static generated files, impossible to reverse-engineer, pure Python + `numpy`).
   - **Fastest build & cleanest math:** Exact analytical Bayes posterior $p_i^*$ yields zero-noise KL scoring and makes `verify_ladder.py` trivial to calibrate in minutes.
   - **Sharpest anti-ML barrier:** Blind GBDT/MLP fails simultaneously on MNAR audit bias, temporal/entity burst aggregation, and unsupervised test-cohort $(\pi_d, \delta_d)$ deconvolution.

2. **`BlindReactor` (Rank 2 — Build First #2):**
   - **Maximum complementarity with `CalibShift`:** Pairing `CalibShift` (passive observational Bayesian/statistical forensics) with `BlindReactor` (active hypothesis-driven experimentation under a scarce shared budget + live optimal control) immediately benchmarks **both** halves of real-world autonomous research.
   - **Directly upgrades the team's existing bimodal instrument benchmark:** Preserves authentic discovery bimodality (autocatalytic ridge + cusp hysteresis) while adding a smooth 5-step quantitative ladder and a hard budget-coordination challenge where shared experiment databases destroy both `restarts x4` and `isolated swarm x4`.
   - *Practical swap rule:* If the benchmark harness does **not** yet support a host-side budgeted IPC/CLI proxy (i.e., if the existing chip/instrument used local sandbox binaries), **build `#3 SpectraGraph` second instead** (2–3 hrs, zero IPC changes) while wiring up the host IPC bridge for `BlindReactor`.

3. **`SpectraGraph` (Rank 3):**
   - Cleanest zero-IPC pure-data complement to `CalibShift` (2–3 hrs, analytically crisp, spans electrochemistry + FFT + relational joins + $I^2 R$ physical extrapolation). Slightly lower priority than `BlindReactor` only because it shares the passive-data + `predict.py` harness pattern with `CalibShift`.

4. **`CascadeDrift` (Rank 4):**
   - Ultra-realistic SRE/systems root-causing with strong confounder traps and counterfactual grading. Ranked #4 solely due to heavier simulator + postmortem calibration effort (~4–5 hrs) compared to the top 3.

5. **`OutbreakTwin` (Rank 5):**
   - Most scientifically interesting test of **Island Evolution vs. open-board groupthink** (the deceptive false-summit phenomenon). Ranked #5 because it has the highest simulator-tuning effort and highest Flash capability-floor risk—best built once `CalibShift` and `BlindReactor` confirm baseline swarm behavior on Flash.

---

### Concrete First-Week Build Checklist (Top 2 Tasks)

1. **Build `CalibShift` (Day 1, ~3 hours):**
   - Implement `generate_world.py --seed <int>` (outputs `data/` + host-only `hidden_test/` with exact $p_i^*$).
   - Implement `starter.py` and `grade.py` (exact KL bits + realized log-loss audit).
   - Run `verify_ladder.py` across 5 seeds confirming: `starter ≈ 0`, `blind_gbdt ≤ 44`, `L0 ≈ 38`, `L0+L1/L2/L3 ∈ [50, 55]`, `L0+L1+L2+L3 ≈ 83`, `oracle ≥ 97`, and `L4` SNR jump ($< 1.8 \to > 4.5$).
   - Smoke-test with 3 `single` Flash runs to confirm no trivial bugs, capability floor ≥ 32, and no saturation (> 65 rare).
2. **Build `BlindReactor` (Day 2, ~4 hours):**
   - Implement `reactor_sim.py --seed <int>` + thin host Unix-socket daemon & sandbox `reactor_cli` enforcing hard budget $B = 240$.
   - Implement `starter.py`, `grade.py` (45% surrogate RMSE + 55% live constrained optimization), and `verify_ladder.py` (confirming `LHS + GP-BO ≤ 48`, `L0 ≈ 36`, `L0+L2 ≈ 51`, `L0+L1+L2 ≈ 67`, `L0+L1+L2+L3 ≈ 85`, `oracle ≥ 97`).
   - Run 3 `single` Flash smoke runs + 1 `board swarm x4` pilot to verify budget sharing, carryover discoverability, and zero IPC leakage.
