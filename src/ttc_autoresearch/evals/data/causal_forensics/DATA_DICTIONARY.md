# Data Dictionary — Northstar ColdChain Export (`data/`)

All files cover `2024-01-01` through `2025-12-31` (24 calendar months) across four operating regions:
- `US-EAST` (currency `USD`, hubs `HUB-E1`, `HUB-E2`)
- `US-WEST` (currency `USD`, hubs `HUB-W1`, `HUB-W2`)
- `EU-CENTRAL` (currency `EUR`, hubs `HUB-C1`, `HUB-C2`)
- `AP-SOUTH` (currency `SGD`, hubs `HUB-A1`, `HUB-A2`)

Intended units and conventions documented by the engineering teams are listed below. **Do not assume the exported files always obey these conventions.**

---

## 1. `data/accounts.csv`
Customer/merchant account master table (one row per account).
- `account_id`: canonical account identifier (`ACC-0001`..`ACC-2400`)
- `region`: operating region
- `primary_hub`: account's primary fulfillment hub
- `segment`: industry vertical (`pharma`, `biotech`, `fresh_food`, `specialty_chem`)
- `account_tier`: commercial tier (`smb`, `midmarket`, `enterprise`)
- `signup_date`: account creation date (`YYYY-MM-DD`)
- `volume_score`: pre-2025 continuous annual volume index (`100.0`..`900.0`)
- `cold_sensitivity_index`: pre-2025 product cold-chain sensitivity score (`30.0`..`110.0`)
- `baseline_monthly_shipments`: historical 2024 baseline monthly shipment rate
- `baseline_growth_rate`: historical 2024 account growth rate (decimal, e.g. `0.05` = +5%)
- `prior_90d_revenue_usd`: Q1 2025 pre-period 90-day revenue baseline (USD)
- `status`: account lifecycle state as of end of Q3 2025 (`active` or `churned`)
- `churn_date`: churn date (`YYYY-MM-DD`) if `status == "churned"`, else empty

## 2. `data/carriers.csv`
Regional carrier partner master table (16 carriers, 4 per region).
- `carrier_id`: canonical carrier identifier (`CAR-01`..`CAR-16`)
- `region`: operating region
- `primary_hub`: primary hub served
- `fleet_age_years`: average refrigerated fleet age in years (measured at start of 2024)
- `base_reliability`: historical reliability index
- `cost_per_kg`: contracted linehaul cost rate (USD per kg)
- `base_fee_usd`: fixed per-shipment handling/pickup fee (USD)

## 3. `data/shipments.csv`
Core cold-chain shipment fulfillment ledger.
- `shipment_id`: canonical shipment ID (`SHP-000001`..)
- `account_id`: foreign key to `accounts.csv`
- `carrier_id`: foreign key to `carriers.csv`
- `hub_id`: origin fulfillment hub (`HUB-E1`..`HUB-A2`)
- `region`: operating region
- `service_tier`: `standard`, `priority`, or `express`
- `created_at`: order creation timestamp (intended UTC ISO-8601 `YYYY-MM-DDTHH:MM:SSZ`)
- `dispatched_at`: hub dispatch timestamp (intended UTC ISO-8601)
- `delivered_at`: customer delivery timestamp (intended UTC ISO-8601)
- `promised_hours`: SLA promised transit window (hours)
- `transit_hours`: recorded door-to-door transit time (intended hours; blank if missing/cancelled)
- `distance_km`: route distance (km)
- `ambient_temp_c`: external ambient route temperature (°C)
- `risk_score`: pre-dispatch cold-chain risk score (`0`..`100`)
- `weight_kg`: declared parcel weight (intended kilograms)
- `dock_wait_min`: hub loading dock wait time (minutes)
- `billed_usd`: customer billed shipment charge (intended USD; blank if missing/cancelled)
- `cost_usd`: internal carrier + hub fulfillment cost (intended USD; blank if missing/cancelled)
- `spoilage_loss_usd`: assessed cold-chain spoilage loss (USD)
- `damaged_flag`: `1` if shipment had a damage/spoilage claim, else `0`
- `expedite_alert_flag`: `1` if monitoring daemon raised an in-transit expedite alert, else `0`
- `cold_pack_flag`: `1` if Priority Cold-Pack Packaging was applied (`INT-01`), else `0`
- `route_opt_flag`: `1` if Automated Route Optimizer v2 was enabled (`INT-02`), else `0`
- `air_reroute_flag`: `1` if Express Air-Freight Rerouting was used (`INT-07`), else `0`
- `status`: `delivered` or `cancelled`

## 4. `data/telemetry_readings.csv`
IoT cold-chain logger readings recorded along each shipment (3 packets per delivered shipment: `packet_seq` 1=dispatch, 2=mid-transit, 3=delivery).
- `reading_id`: unique reading ID
- `shipment_id`: shipment reference (intended to match `shipments.shipment_id`)
- `sensor_id`: physical IoT logger ID (`SNS-0001`..`SNS-0480`)
- `sensor_fw`: sensor firmware build (`fw-2.6`, `fw-2.7`, `fw-2.8`, `fw-3.0`, `fw-3.1`)
- `region`: operating region
- `recorded_at`: sensor timestamp (UTC ISO-8601)
- `temp_c`: recorded cargo temperature (intended °C; normal cold-chain range `2°C..8°C`)
- `humidity_pct`: recorded relative humidity (intended `%`, `0..100`)
- `battery_v`: logger battery voltage (V)
- `packet_seq`: sequence index (`1`, `2`, `3`)

## 5. `data/billing_ledger.jsonl`
One JSON object per line representing financial ledger postings.
- `invoice_id`: ledger posting ID
- `reference_id`: underlying business object ID (equals `shipment_id` for shipment `charge`/`refund` rows, or a unique program reference for account-level fees/renewals)
- `shipment_id`: shipment ID if shipment-linked, else `null`
- `account_id`: customer account ID
- `region`: operating region
- `currency`: settlement currency (`USD`, `EUR`, `SGD`)
- `fx_rate`: exchange rate applied (intended `USD per 1 unit of currency`)
- `subtotal_local`: pre-FX amount in `currency` (negative for refunds)
- `net_usd`: settled USD amount (intended `subtotal_local * fx_rate`, negative for refunds)
- `posted_at`: ledger posting timestamp (UTC ISO-8601)
- `event_type`: one of:
  - `charge`: shipment freight billing
  - `refund`: shipment damage/spoilage refund
  - `managed_service`: Q2 2025 quarterly account service/usage settlement (`INT-03`)
  - `renewal`: Q3 2025 annual contract renewal margin/uplift (`INT-04`)
  - `subscription_fee`: Q2–Q3 2025 recurring account subscription billing (`INT-08`)

## 6. `data/http_events.log`
Structured key=value API & webhook ingestion log (one event per line):
`ts=... service=... region=... account_id=... shipment_id=... endpoint=... status=... latency_ms=... payload_bytes=... client_ip=... collector_ver=... edge_cache=...`
- `service`: `ingest-api`, `tracking-api`, or `billing-webhook`
- `endpoint`: API route path
- `status`: HTTP status code (`200`, `201`, `401`, `403`, `429`, `500`)
- `latency_ms`: response latency (intended milliseconds)
- `payload_bytes`: request payload size in bytes
- `client_ip`: caller IPv4 address
- `collector_ver`: telemetry collector version (`col-1.8`, `col-1.9`, `col-2.0`, `col-2.1`)
- `edge_cache`: `1` if served through Edge Cache Proxy (`INT-10`), else `0`

## 7. `data/interventions_log.csv`
Rollout, assignment, and enrollment records for non-inline interventions (`INT-03`, `INT-04`, `INT-05`, `INT-06`, `INT-08`, `INT-09`, `INT-11`, `INT-12`).
- `intervention_id`: `INT-03`, `INT-04`, `INT-05`, `INT-06`, `INT-08`, `INT-09`, `INT-11`, or `INT-12`
- `entity_type`: `account`, `hub`, or `carrier`
- `entity_id`: foreign key (`account_id`, `hub_id`, or `carrier_id`)
- `treated`: `1` if treated/adopted, `0` otherwise
- `assignment_date`: effective start date (`YYYY-MM-DD`) if treated, else empty
- `encouragement_z`: randomized voucher/encouragement indicator (`0` or `1`, populated where applicable, else empty)
- `rollout_wave`: staggered rollout wave label (populated for `INT-06`, e.g. `2024-07`, `2025-01`, `2025-07`, `never`)
- `enrolled`: `1` if entity is in the target evaluation cohort

## 8. `data/ops_tickets.jsonl`
Internal engineering, operations, and finance ticket threads (JSONL). Each line has `ticket_id`, `created_at`, `team`, `severity`, `title`, and `messages` (`[{author, timestamp, body}]`). Contains both indirect operational breadcrumbs and routine maintenance / false-alarm noise.
