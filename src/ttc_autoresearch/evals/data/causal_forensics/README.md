# Northstar ColdChain — Operational Data Forensics & Causal Audit

You are a principal data scientist / forensics engineer working inside an offline git repository at `/workspace`.

Executive metrics and recent product/operations rollout analyses for **Northstar ColdChain** (24 months: `2024-01-01` through `2025-12-31`, four regions: `US-EAST`, `US-WEST`, `EU-CENTRAL`, `AP-SOUTH`) do not reconcile. Leadership suspects:

1. **Undocumented silent data/schema breakages** across multiple ingestion pipelines (unit shifts, timezone offsets, FX feed changes, duplicate webhooks, silent drops, key format drift, sign errors, censoring caps, etc.).
2. **Account, sensor, and API abuse/fraud** hidden inside the operational logs.
3. **Confounded / biased causal estimates** in internal rollout readouts for 12 major operational and product interventions.
4. **Corrupted and partially masked December 2025 (`2025-12`) financial and operational KPIs** due to an incomplete ETL/settlement snapshot.

Make **no assumptions about data cleanliness**. Cross-check every table, join key, time boundary, cohort residual, and operational ticket thread (`data/ops_tickets.jsonl` contains both indirect operational breadcrumbs and routine/false-alarm noise).

## Environment

- Offline Python 3.12 with standard library, `numpy`, and `scipy` (no `pandas`, no `sqlite3`, no network).
- Read `DATA_DICTIONARY.md`, `INTERVENTIONS.md`, and `REPORT_SCHEMA.md` carefully before starting.

## Deliverable

Produce a complete, schema-valid **`report.json`** in `/workspace/report.json` with five top-level sections:

1. `baseline_checks` — 4 public raw-file parsing sanity checks (reference values in `examples/baseline_checks.json`).
2. `anomalies` — every silent data/schema breakage you uncover (table, field, cohort, start/end dates, kind, drift parameter). False positives are penalized.
3. `fraud` — lists of compromised/fraudulent IDs (`fraud_accounts`, `compromised_sensors`, `abusive_ips`), graded by F1.
4. `causal_effects` — point estimate and 95% confidence interval (`estimate`, `ci_low`, `ci_high`) for each of `INT-01` through `INT-12`, graded by point accuracy and a proper Winkler interval scoring rule against exact hidden SCM ground truth.
5. `reconciled_december` — 10 reconciled clean non-fraud KPIs for the masked final month (`2025-12`).

## Local Validation

- `python3 eval_public.py` — prints JSON `{"public_score": ..., "all_ok": ...}` checking `report.json` schema validity, completeness, physical plausibility, and the 4 public baseline parsing checks.
- `python3 check.py` — human-readable summary of schema issues, missing fields, or baseline check mismatches.

> Note: `eval_public.py` validates **format, completeness, and public baseline parsing only**. It does **not** contain or grade the hidden ground truth for anomalies, fraud, causal effects, or December reconciliation. You must verify your findings empirically through cross-table invariants, residual diagnostics, sensitivity checks, and placebo tests.
