# Interventions to Evaluate (`INT-01` .. `INT-12`)

Estimate the true causal effect (point estimate + calibrated 95% confidence interval) for each of the 12 interventions below on clean operational data (correcting any relevant data breakages and excluding fraudulent/compromised/abusive entities where appropriate).

Unless stated otherwise, shipment-level interventions are evaluated on delivered non-fraud shipments from `2024-01-01` through `2025-11-30` (excluding the partially masked `2025-12` snapshot).

---

- **INT-01 — Priority Cold-Pack Packaging**
  - **Treatment**: `shipments.cold_pack_flag` (`1` vs `0`)
  - **Outcome**: `shipments.spoilage_loss_usd` (USD per shipment)
  - **Population / Window**: Delivered shipments, `2024-01-01`..`2025-11-30`
  - **Question**: What is the average causal effect (USD/shipment) of Priority Cold-Pack Packaging on per-shipment spoilage loss?

- **INT-02 — Automated Route Optimizer v2**
  - **Treatment**: `shipments.route_opt_flag` (`1` vs `0`)
  - **Outcome**: `shipments.transit_hours` (hours per shipment)
  - **Population / Window**: Delivered shipments, `2024-06-01`..`2025-11-30`
  - **Question**: What is the average causal effect (hours/shipment) of Automated Route Optimizer v2 on true door-to-door transit time?

- **INT-03 — Dedicated Cold-Chain Account Manager**
  - **Treatment**: `interventions_log.treated` (`1` vs `0`) for `intervention_id == "INT-03"`
  - **Outcome**: Account total clean Q2 2025 (`2025-04-01`..`2025-06-30`) `managed_service` net revenue in `billing_ledger.jsonl` (USD per account)
  - **Population / Window**: All accounts enrolled in `INT-03` (`interventions_log.csv`)
  - **Question**: What is the causal effect (USD/account) of adopting a Dedicated Cold-Chain Account Manager on Q2 2025 managed-service revenue?

- **INT-04 — Enterprise SLA Tier Auto-Upgrade**
  - **Treatment**: `interventions_log.treated` (`1` vs `0`) for `intervention_id == "INT-04"` (assigned based on pre-2025 account `volume_score`)
  - **Outcome**: Account Q3 2025 `renewal` net value in `billing_ledger.jsonl` (USD per account)
  - **Population / Window**: All accounts enrolled in `INT-04`
  - **Question**: What is the causal effect (USD/account) of the Enterprise SLA Tier Auto-Upgrade on Q3 2025 contract renewal value?

- **INT-05 — Hub Automation Retrofitting**
  - **Treatment**: Hub-level retrofit (`interventions_log.csv`, `intervention_id == "INT-05"`, active from `2025-01-01` on retrofitted hubs)
  - **Outcome**: `shipments.cost_usd` (USD per shipment)
  - **Population / Window**: Delivered shipments across all 8 hubs, `2024-01-01`..`2025-11-30`
  - **Question**: What is the average causal effect (USD/shipment) of Hub Automation Retrofitting on per-shipment fulfillment cost across retrofitted hubs in `2025-01`..`2025-11`?

- **INT-06 — Smart Dock Scheduling**
  - **Treatment**: Staggered account-level rollout (`interventions_log.csv`, `intervention_id == "INT-06"`, `rollout_wave` in `2024-07`, `2025-01`, `2025-07`, `never`)
  - **Outcome**: `shipments.dock_wait_min` (minutes per shipment)
  - **Population / Window**: Delivered shipments for accounts enrolled in `INT-06`, `2024-01-01`..`2025-11-30`
  - **Question**: What is the overall average causal effect (minutes, weighted equally across all post-adoption treated account-months during `2024-07`..`2025-11`) of Smart Dock Scheduling on dock wait time?

- **INT-07 — Express Air-Freight Rerouting**
  - **Treatment**: `shipments.air_reroute_flag` (`1` vs `0`)
  - **Outcome**: Per-shipment net margin `billed_usd - cost_usd` (USD per shipment)
  - **Population / Window**: Delivered clean non-fraud shipments, `2024-01-01`..`2025-11-30`
  - **Question**: What is the average causal effect (USD/shipment) of Express Air-Freight Rerouting on per-shipment net margin?

- **INT-08 — Proactive Churn-Intervention Discount**
  - **Treatment**: `interventions_log.treated` (`1` vs `0`) for `intervention_id == "INT-08"`
  - **Outcome**: Total clean `subscription_fee` revenue per enrolled account in `billing_ledger.jsonl` over `2025-04-01`..`2025-09-30` (USD per enrolled account; accounts with no postings in that period realized `$0`)
  - **Population / Window**: All 1,200 at-risk accounts enrolled in `INT-08`
  - **Question**: What is the average causal effect (USD/enrolled account) of the Proactive Churn-Intervention Discount on 6-month subscription revenue across all enrolled accounts?

- **INT-09 — Automated Temperature Alert SMS**
  - **Treatment**: `interventions_log.treated` (`1` vs `0`) for `intervention_id == "INT-09"`
  - **Outcome**: Account-level mean true mid-transit (`packet_seq == 2`) cargo temperature `temp_c` (°C) across clean uncompromised-sensor telemetry readings in `2024-01-01`..`2025-11-30`
  - **Population / Window**: All accounts enrolled in `INT-09`
  - **Question**: What is the causal effect (°C) of Automated Temperature Alert SMS on account mean mid-transit cargo temperature?

- **INT-10 — Edge Cache Proxy Rollout**
  - **Treatment**: `http_events.log` `edge_cache` (`1` vs `0`)
  - **Outcome**: `http_events.log` true response `latency_ms` (milliseconds per request)
  - **Population / Window**: Non-abusive `http_events.log` requests, `2024-01-01`..`2025-11-30`
  - **Question**: What is the average causal effect (ms/request) of the Edge Cache Proxy on API response latency?

- **INT-11 — Predictive Fleet Maintenance**
  - **Treatment**: Carrier-level rollout (`interventions_log.csv`, `intervention_id == "INT-11"`, active from `2025-04-01` on enrolled carriers)
  - **Outcome**: Carrier-month late-delivery rate `delay_rate_pct` (`100 * P(true transit_hours > promised_hours)`, percentage points)
  - **Population / Window**: All 16 carriers across `2024-01`..`2025-11`
  - **Question**: What is the average causal effect (percentage points) of Predictive Fleet Maintenance on treated carriers' late-delivery rate in `2025-04`..`2025-11`?

- **INT-12 — Dashboard UI Redesign**
  - **Treatment**: `interventions_log.treated` (`1` vs `0`) for `intervention_id == "INT-12"`
  - **Outcome**: Account total delivered shipment count over `2025-04-01`..`2025-09-30` (`post_6m_shipments`, shipments per account)
  - **Population / Window**: All accounts enrolled in `INT-12`
  - **Question**: What is the average causal effect (shipments/account over 6 months) of the Dashboard UI Redesign on customer shipment volume?
