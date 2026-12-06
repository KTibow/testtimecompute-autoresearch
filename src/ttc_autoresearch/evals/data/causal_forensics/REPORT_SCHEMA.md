# Report Schema & Definitions (`report.json`)

Write your final findings to `/workspace/report.json` as a single JSON object with the five top-level keys below.

```json
{
  "baseline_checks": {
    "num_accounts": 0,
    "num_carriers": 0,
    "num_ops_tickets": 0,
    "jan2024_raw_shipments": 0
  },
  "anomalies": [
    {
      "table": "shipments",
      "field": "weight_kg",
      "cohort_dim": "hub_id",
      "cohort_val": "HUB-XX",
      "start_date": "2024-01-05",
      "end_date": "2024-01-20",
      "kind": "scale_multiplier",
      "parameter": 2.0
    }
  ],
  "fraud": {
    "fraud_accounts": ["ACC-..."],
    "compromised_sensors": ["SNS-..."],
    "abusive_ips": ["..."]
  },
  "causal_effects": {
    "INT-01": {"estimate": 0.0, "ci_low": -1.0, "ci_high": 1.0}
  },
  "reconciled_december": {
    "dec_total_clean_shipments": 0,
    "dec_gross_billed_usd": 0.0,
    "dec_net_revenue_usd": 0.0,
    "dec_total_cost_usd": 0.0,
    "dec_gross_margin_pct": 0.0,
    "dec_mean_transit_hours": 0.0,
    "dec_true_temp_excursion_rate_pct": 0.0,
    "dec_eu_net_revenue_usd": 0.0,
    "dec_ap_net_revenue_usd": 0.0,
    "dec_p95_api_latency_ms": 0.0
  }
}
```

---

## 1. `baseline_checks` (Public Smoke Validation)
Four exact raw-file counts verified by `eval_public.py` against `examples/baseline_checks.json`:
- `num_accounts`: number of data rows in `data/accounts.csv`
- `num_carriers`: number of data rows in `data/carriers.csv`
- `num_ops_tickets`: number of JSONL records in `data/ops_tickets.jsonl`
- `jan2024_raw_shipments`: number of rows in `data/shipments.csv` with `created_at` starting with `2024-01`

---

## 2. `anomalies` (Silent Data/Schema Breakages)
Each entry represents one distinct silent breakage affecting a specific `(table, field, cohort_dim, cohort_val)` over an inclusive date window `[start_date, end_date]` (`YYYY-MM-DD`, UTC date of the record's primary timestamp: `created_at` for `shipments`, `recorded_at` for `telemetry_readings`, `posted_at` for `billing_ledger`, `ts` for `http_events`).

- **Allowed `table` values**: `"shipments"`, `"telemetry_readings"`, `"billing_ledger"`, `"http_events"`, `"accounts"`
- **Allowed `cohort_dim` values**: `"region"`, `"hub_id"`, `"carrier_id"`, `"service_tier"`, `"sensor_fw"`, `"currency"`, `"event_type"`, `"collector_ver"`, `"service"`, `"all"`
  - Note: For a cross-table foreign-key drift, use the owning entity's cohort dimension (e.g. `"carrier_id"`, `"hub_id"`, or `"region"`) if all affected records belong to a specific cohort.
- **Allowed `field` values**: column name in the table (e.g. `"temp_c"`, `"humidity_pct"`, `"weight_kg"`, `"billed_usd"`, `"cost_usd"`, `"delivered_at"`, `"transit_hours"`, `"net_usd"`, `"latency_ms"`, `"shipment_id"`), or `"duplicate_rows"` / `"missing_rows"` for structural row-count anomalies.
- **Allowed `kind` values & `parameter` conventions**:
  - `"scale_multiplier"`: exported value = `scale * true_value` → `parameter`: float `scale` (e.g. `2.0`, `10.0`, `0.5`).
  - `"affine_unit_shift"`: exported value = `scale * true_value + offset` → `parameter`: `{"scale": float, "offset": float}` (e.g. `{"scale": 1.0, "offset": 5.0}`).
  - `"tz_offset_hours"`: exported timestamp shifted by `+offset_hours` relative to UTC (exported = true + offset) → `parameter`: float `offset_hours` (e.g. `-4.0` or `3.0`).
  - `"fx_inversion"`: `fx_rate` inverted (`1 / true_fx_rate`) so `net_usd` used inverted rate → `parameter`: `1.0`.
  - `"sign_flip"`: exported numeric value negated (`-1 * true_value`) → `parameter`: `-1.0`.
  - `"duplicate_injection"`: fraction of legitimate rows emitted a second time with a new ID → `parameter`: float fraction in `(0, 1]` (e.g. `0.25`).
  - `"truncation_drop"`: fraction of legitimate rows silently dropped from export → `parameter`: float fraction in `(0, 1]` (e.g. `0.20`).
  - `"join_key_drift"`: foreign-key format mutated (e.g. stripped delimiter / padding change) breaking exact joins → `parameter`: `1.0`.
  - `"censored_cap"`: values above `cap` silently clamped to `cap` → `parameter`: float `cap` (e.g. `500.0`).

Report only genuine anomalies verified in the data; false positives reduce precision and penalize your score.

---

## 3. `fraud` (Compromised & Abusive Entities)
Deduplicated lists of exact entity IDs (graded by F1 against hidden ground truth):
- `fraud_accounts`: merchant `account_id`s engaged in systematic billing/refund abuse (such as phantom damage claims on clean-telemetry shipments or systematic weight under-declaration).
- `compromised_sensors`: IoT `sensor_id`s reporting spoofed/falsified temperature telemetry that conceals underlying spoilage.
- `abusive_ips`: IPv4 `client_ip` addresses in `http_events.log` conducting credential stuffing, scraping, or abusive automated cross-account probing (do **not** flag legitimate multi-tenant enterprise/3PL gateways with normal authentication error rates).

---

## 4. `causal_effects` (`INT-01` through `INT-12`)
Map from each intervention ID (`"INT-01"` .. `"INT-12"`) to:
```json
{"estimate": <float>, "ci_low": <float>, "ci_high": <float>}
```
where `[ci_low, ci_high]` is a calibrated **95% confidence interval** (`ci_low < estimate < ci_high`) for the causal effect defined in `INTERVENTIONS.md`, in the exact units stated there. Both point accuracy and proper interval scoring (Winkler score, penalizing both miscoverage and excessive width) are graded.

---

## 5. `reconciled_december` (Masked Final Month `2025-12`)
Clean, reconciled figures for calendar month `2025-12` (`2025-12-01`..`2025-12-31` UTC based on `created_at` for shipments, `ts` for HTTP events). **"Clean shipments"** means `status == "delivered"` AND `account_id` is **not** in `fraud_accounts`.
1. `dec_total_clean_shipments` (int): total count of clean delivered shipments created in `2025-12`.
2. `dec_gross_billed_usd` (float): reconciled total gross billed USD across all clean delivered `2025-12` shipments (reconciling masked `billed_usd` via `billing_ledger.jsonl` and structural pricing imputation where missing from both).
3. `dec_net_revenue_usd` (float): reconciled total net revenue USD (`dec_gross_billed_usd` minus legitimate refunds on clean delivered `2025-12` shipments; excluding phantom fraud refunds and any duplicate postings).
4. `dec_total_cost_usd` (float): reconciled total fulfillment `cost_usd` across all clean delivered `2025-12` shipments.
5. `dec_gross_margin_pct` (float): `100.0 * (dec_net_revenue_usd - dec_total_cost_usd) / dec_net_revenue_usd`.
6. `dec_mean_transit_hours` (float): reconciled mean door-to-door `transit_hours` across all clean delivered `2025-12` shipments.
7. `dec_true_temp_excursion_rate_pct` (float): percentage (`0..100`) of clean delivered `2025-12` shipments monitored by **uncompromised** sensors whose true peak cargo temperature exceeded `8.0°C`.
8. `dec_eu_net_revenue_usd` (float): reconciled net revenue USD for region `EU-CENTRAL` clean delivered `2025-12` shipments.
9. `dec_ap_net_revenue_usd` (float): reconciled net revenue USD for region `AP-SOUTH` clean delivered `2025-12` shipments.
10. `dec_p95_api_latency_ms` (float): 95th percentile (`p95`) `latency_ms` across all `2025-12` `http_events.log` requests excluding `abusive_ips`.
