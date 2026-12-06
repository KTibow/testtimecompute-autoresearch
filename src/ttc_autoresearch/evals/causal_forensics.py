"""Task: causal_forensics -- Undocumented Causal & Data-Quality Forensics Across Confounded Multi-Source Logs.

Out-of-distribution successor to data_analysis.py (which saturated at 98.7% because POLICIES.md documented every
cleaning rule). Here there is NO cleaning policy checklist: a hidden Structural Causal Model (SCM) plus a
deterministic anomaly, fraud, and masking injector produces a realistic 24-month multi-source operational export
(accounts, carriers, shipments, IoT telemetry, billing JSONL, HTTP logs, intervention logs, and ~165 operational
ticket threads mixing indirect breadcrumbs with realistic noise).

The agent writes report.json covering:
  - Part A (28 pts): 14 undocumented silent data/schema breakages (table, field, cohort, start/end dates, kind, param)
  - Part B (16 pts): 3 compromised/fraudulent entity sets (fraud_accounts, compromised_sensors, abusive_ips; F1)
  - Part C (36 pts): 12 causal intervention effects + 95% CIs (backdoor, collider, 2SLS IV, sharp RDD, DiD,
                     staggered DiD TWFE trap, Simpson's/nonlinear, survivorship, fuzzy RDD, censoring+units,
                     conditional parallel trends, confounded true null) graded on accuracy + Winkler interval score
  - Part D (20 pts): 10 reconciled clean KPIs for the partially masked final month (2025-12)

Hidden ground truth NEVER enters the jail. eval_public.py checks only schema validity, completeness, physical
plausibility, and 4 public raw-file parsing sanity checks (matching host EvalResult.public_score exactly).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import tempfile
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

DATA = Path(__file__).parent / "data" / "causal_forensics"
SEED = 20261206
UTC = timezone.utc
START_DATE = date(2024, 1, 1)
END_DATE = date(2025, 12, 31)
NUM_DAYS = (END_DATE - START_DATE).days + 1  # 731

REGIONS = ["US-EAST", "US-WEST", "EU-CENTRAL", "AP-SOUTH"]
REGION_WEIGHTS = [0.34, 0.26, 0.25, 0.15]
REGION_CURRENCY = {"US-EAST": "USD", "US-WEST": "USD", "EU-CENTRAL": "EUR", "AP-SOUTH": "SGD"}
REGION_HUBS = {
    "US-EAST": ["HUB-E1", "HUB-E2"],
    "US-WEST": ["HUB-W1", "HUB-W2"],
    "EU-CENTRAL": ["HUB-C1", "HUB-C2"],
    "AP-SOUTH": ["HUB-A1", "HUB-A2"],
}
ALL_HUBS = ["HUB-E1", "HUB-E2", "HUB-W1", "HUB-W2", "HUB-C1", "HUB-C2", "HUB-A1", "HUB-A2"]
HUB_REGION = {h: r for r, hs in REGION_HUBS.items() for h in hs}
SEGMENTS = ["pharma", "biotech", "fresh_food", "specialty_chem"]
TIERS = ["smb", "midmarket", "enterprise"]
SERVICE_TIERS = ["standard", "priority", "express"]
SENSOR_FWS = ["fw-2.6", "fw-2.7", "fw-2.8", "fw-3.0", "fw-3.1"]
COLLECTOR_VERS = ["col-1.8", "col-1.9", "col-2.0", "col-2.1"]
HTTP_SERVICES = ["ingest-api", "tracking-api", "billing-webhook"]
HTTP_ENDPOINTS = ["/v2/shipment-update", "/v2/track", "/v2/bulk-telemetry", "/v2/analytics"]

# --------------------------------------------------------------------------------------------- anomaly specs
ANOMALY_SPECS: list[dict[str, Any]] = [
    {
        "id": "A01",
        "table": "telemetry_readings",
        "field": "temp_c",
        "cohort_dim": "sensor_fw",
        "cohort_val": "fw-2.8",
        "start_date": "2024-06-10",
        "end_date": "2024-08-22",
        "kind": "affine_unit_shift",
        "parameter": {"scale": 1.8, "offset": 32.0},
    },
    {
        "id": "A02",
        "table": "shipments",
        "field": "billed_usd",
        "cohort_dim": "region",
        "cohort_val": "AP-SOUTH",
        "start_date": "2024-09-01",
        "end_date": "2024-10-15",
        "kind": "scale_multiplier",
        "parameter": 100.0,
    },
    {
        "id": "A03",
        "table": "http_events",
        "field": "latency_ms",
        "cohort_dim": "collector_ver",
        "cohort_val": "col-1.9",
        "start_date": "2024-04-05",
        "end_date": "2024-05-18",
        "kind": "scale_multiplier",
        "parameter": 0.001,
    },
    {
        "id": "A04",
        "table": "shipments",
        "field": "weight_kg",
        "cohort_dim": "hub_id",
        "cohort_val": "HUB-W2",
        "start_date": "2024-07-15",
        "end_date": "2024-11-30",
        "kind": "scale_multiplier",
        "parameter": 2.20462,
    },
    {
        "id": "A05",
        "table": "shipments",
        "field": "delivered_at",
        "cohort_dim": "carrier_id",
        "cohort_val": "CAR-05",
        "start_date": "2024-10-27",
        "end_date": "2025-02-14",
        "kind": "tz_offset_hours",
        "parameter": 6.0,
    },
    {
        "id": "A06",
        "table": "billing_ledger",
        "field": "net_usd",
        "cohort_dim": "currency",
        "cohort_val": "EUR",
        "start_date": "2025-01-15",
        "end_date": "2025-04-30",
        "kind": "fx_inversion",
        "parameter": 1.0,
    },
    {
        "id": "A07",
        "table": "shipments",
        "field": "cost_usd",
        "cohort_dim": "service_tier",
        "cohort_val": "express",
        "start_date": "2025-03-01",
        "end_date": "2025-06-20",
        "kind": "scale_multiplier",
        "parameter": 1.18,
    },
    {
        "id": "A08",
        "table": "telemetry_readings",
        "field": "humidity_pct",
        "cohort_dim": "region",
        "cohort_val": "US-WEST",
        "start_date": "2024-11-01",
        "end_date": "2025-01-31",
        "kind": "affine_unit_shift",
        "parameter": {"scale": 1.0, "offset": -12.5},
    },
    {
        "id": "A09",
        "table": "billing_ledger",
        "field": "duplicate_rows",
        "cohort_dim": "region",
        "cohort_val": "US-EAST",
        "start_date": "2025-05-10",
        "end_date": "2025-06-25",
        "kind": "duplicate_injection",
        "parameter": 0.35,
    },
    {
        "id": "A10",
        "table": "http_events",
        "field": "missing_rows",
        "cohort_dim": "service",
        "cohort_val": "tracking-api",
        "start_date": "2025-02-01",
        "end_date": "2025-03-20",
        "kind": "truncation_drop",
        "parameter": 0.40,
    },
    {
        "id": "A11",
        "table": "telemetry_readings",
        "field": "shipment_id",
        "cohort_dim": "carrier_id",
        "cohort_val": "CAR-08",
        "start_date": "2025-04-10",
        "end_date": "2025-07-10",
        "kind": "join_key_drift",
        "parameter": 1.0,
    },
    {
        "id": "A12",
        "table": "billing_ledger",
        "field": "net_usd",
        "cohort_dim": "event_type",
        "cohort_val": "refund",
        "start_date": "2024-08-01",
        "end_date": "2024-10-31",
        "kind": "sign_flip",
        "parameter": -1.0,
    },
    {
        "id": "A13",
        "table": "http_events",
        "field": "latency_ms",
        "cohort_dim": "region",
        "cohort_val": "EU-CENTRAL",
        "start_date": "2025-07-01",
        "end_date": "2025-09-20",
        "kind": "censored_cap",
        "parameter": 250.0,
    },
    {
        "id": "A14",
        "table": "shipments",
        "field": "transit_hours",
        "cohort_dim": "hub_id",
        "cohort_val": "HUB-E1",
        "start_date": "2025-08-01",
        "end_date": "2025-10-20",
        "kind": "scale_multiplier",
        "parameter": 0.85,
    },
]

INTERVENTIONS_SPEC: list[dict[str, Any]] = [
    {"id": "INT-01", "name": "Priority Cold-Pack Packaging", "unit": "USD/shipment",
     "treatment": "shipments.cold_pack_flag", "outcome": "shipments.spoilage_loss_usd",
     "window": "2024-01-01..2025-11-30"},
    {"id": "INT-02", "name": "Automated Route Optimizer v2", "unit": "hours/shipment",
     "treatment": "shipments.route_opt_flag", "outcome": "shipments.transit_hours",
     "window": "2024-06-01..2025-11-30"},
    {"id": "INT-03", "name": "Dedicated Cold-Chain Account Manager", "unit": "USD/account",
     "treatment": "interventions_log.treated (INT-03)", "outcome": "billing_ledger managed_service net_usd (2025-Q2)",
     "window": "2025-04-01..2025-06-30"},
    {"id": "INT-04", "name": "Enterprise SLA Tier Auto-Upgrade", "unit": "USD/account",
     "treatment": "interventions_log.treated (INT-04)", "outcome": "billing_ledger renewal net_usd (2025-Q3)",
     "window": "2025-07-01..2025-09-30"},
    {"id": "INT-05", "name": "Hub Automation Retrofitting", "unit": "USD/shipment",
     "treatment": "interventions_log (INT-05, hubs from 2025-01-01)", "outcome": "shipments.cost_usd",
     "window": "2024-01-01..2025-11-30"},
    {"id": "INT-06", "name": "Smart Dock Scheduling", "unit": "minutes/shipment",
     "treatment": "interventions_log (INT-06, staggered waves)", "outcome": "shipments.dock_wait_min",
     "window": "2024-01-01..2025-11-30"},
    {"id": "INT-07", "name": "Express Air-Freight Rerouting", "unit": "USD/shipment",
     "treatment": "shipments.air_reroute_flag", "outcome": "shipments.billed_usd - shipments.cost_usd",
     "window": "2024-01-01..2025-11-30"},
    {"id": "INT-08", "name": "Proactive Churn-Intervention Discount", "unit": "USD/enrolled account",
     "treatment": "interventions_log.treated (INT-08)", "outcome": "billing_ledger subscription_fee net_usd (2025-04..2025-09)",
     "window": "2025-04-01..2025-09-30"},
    {"id": "INT-09", "name": "Automated Temperature Alert SMS", "unit": "degC",
     "treatment": "interventions_log.treated (INT-09)", "outcome": "account mean mid-transit telemetry temp_c (packet_seq==2)",
     "window": "2024-01-01..2025-11-30"},
    {"id": "INT-10", "name": "Edge Cache Proxy Rollout", "unit": "ms/request",
     "treatment": "http_events.edge_cache", "outcome": "http_events.latency_ms",
     "window": "2024-01-01..2025-11-30"},
    {"id": "INT-11", "name": "Predictive Fleet Maintenance", "unit": "percentage points",
     "treatment": "interventions_log (INT-11, carriers from 2025-04-01)", "outcome": "carrier-month delay_rate_pct",
     "window": "2024-01-01..2025-11-30"},
    {"id": "INT-12", "name": "Dashboard UI Redesign", "unit": "shipments/account (6m)",
     "treatment": "interventions_log.treated (INT-12)", "outcome": "account delivered shipments (2025-04..2025-09)",
     "window": "2025-04-01..2025-09-30"},
]

DEC_KPI_KEYS = [
    "dec_total_clean_shipments",
    "dec_gross_billed_usd",
    "dec_net_revenue_usd",
    "dec_total_cost_usd",
    "dec_gross_margin_pct",
    "dec_mean_transit_hours",
    "dec_true_temp_excursion_rate_pct",
    "dec_eu_net_revenue_usd",
    "dec_ap_net_revenue_usd",
    "dec_p95_api_latency_ms",
]


def _month_index(d: date) -> int:
    return (d.year - 2024) * 12 + (d.month - 1)


def _iso_utc(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


# --------------------------------------------------------------------------------------------- world + SCM
def _generate_world_and_export(seed: int = SEED) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Build the clean SCM world, inject silent breakages/fraud/masking, and return (workspace_files, hidden_truth)."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    # ---- 1. FX Rates (daily USD per 1 unit of currency) ----
    fx_rates: dict[str, dict[date, float]] = {"USD": {}, "EUR": {}, "SGD": {}}
    eur_v, sgd_v = 1.0880, 0.7460
    for off in range(NUM_DAYS + 35):
        d = START_DATE + timedelta(days=off)
        eur_v = eur_v * math.exp(float(rng.normal(0.0, 0.0025))) + 0.025 * (1.085 - eur_v)
        sgd_v = sgd_v * math.exp(float(rng.normal(0.0, 0.0020))) + 0.025 * (0.742 - sgd_v)
        fx_rates["USD"][d] = 1.0
        fx_rates["EUR"][d] = round(eur_v, 4)
        fx_rates["SGD"][d] = round(sgd_v, 4)

    # ---- 2. Carriers (16 carriers, 4 per region) ----
    # INT-11: Predictive Fleet Maintenance on 7 older carriers starting 2025-04-01 (month 15)
    carrier_ages = [2.1, 3.4, 7.8, 9.6, 2.8, 4.5, 8.2, 10.4, 2.4, 5.1, 8.9, 10.8, 3.1, 4.9, 7.5, 9.9]
    int11_treated_idx = {2, 3, 6, 7, 10, 11, 14, 15}  # wait: 8 older carriers; keep 7 for asymmetry
    int11_treated_idx = {2, 3, 6, 7, 10, 11, 15}  # 7 treated carriers
    carriers: list[dict[str, Any]] = []
    carriers_by_region: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i in range(16):
        reg = REGIONS[i // 4]
        hub = REGION_HUBS[reg][(i % 4) // 2]
        age = carrier_ages[i]
        c = {
            "carrier_id": f"CAR-{i + 1:02d}",
            "idx": i,
            "region": reg,
            "primary_hub": hub,
            "fleet_age_years": age,
            "base_reliability": round(0.95 - 0.008 * age + float(rng.normal(0, 0.005)), 3),
            "cost_per_kg": round(1.85 + 0.14 * (i % 4) + (0.20 if reg in ("EU-CENTRAL", "AP-SOUTH") else 0.0), 2),
            "base_fee_usd": round(18.0 + 2.5 * (i % 4), 2),
            "int11_treated": 1 if i in int11_treated_idx else 0,
        }
        carriers.append(c)
        carriers_by_region[reg].append(c)

    # Hub automation retrofit (INT-05): 3 high-cost hubs treated starting 2025-01-01
    int05_treated_hubs = {"HUB-E2", "HUB-W1", "HUB-A1"}
    hub_base_cost = {
        "HUB-E1": 22.0, "HUB-E2": 48.0,
        "HUB-W1": 50.0, "HUB-W2": 24.0,
        "HUB-C1": 25.0, "HUB-C2": 23.0,
        "HUB-A1": 49.0, "HUB-A2": 26.0,
    }

    # ---- 3. Sensors (480 sensors, 24 compromised spoofed) ----
    sensors: list[dict[str, Any]] = []
    sensors_by_region: dict[str, list[dict[str, Any]]] = defaultdict(list)
    comp_sensor_indices = set(int(x) for x in rng.choice(480, size=24, replace=False))
    for i in range(480):
        reg = REGIONS[i % 4]
        fw = SENSOR_FWS[i % len(SENSOR_FWS)]
        s = {
            "sensor_id": f"SNS-{i + 1:04d}",
            "region": reg,
            "sensor_fw": fw,
            "compromised": i in comp_sensor_indices,
        }
        sensors.append(s)
        sensors_by_region[reg].append(s)
    compromised_sensors = sorted(s["sensor_id"] for s in sensors if s["compromised"])

    # ---- 4. Accounts (2,400 accounts) ----
    n_acc = 2400
    acc_regs = rng.choice(REGIONS, size=n_acc, p=REGION_WEIGHTS)
    acc_segs = rng.choice(SEGMENTS, size=n_acc, p=[0.30, 0.25, 0.30, 0.15])
    acc_tiers = rng.choice(TIERS, size=n_acc, p=[0.48, 0.36, 0.16])
    vol_scores = rng.uniform(100.0, 900.0, size=n_acc)
    cold_sens = rng.uniform(30.0, 110.0, size=n_acc)
    base_mo_ship = np.clip(rng.lognormal(math.log(0.68), 0.48, size=n_acc), 0.20, 3.20)
    base_growth = np.clip(rng.normal(0.04, 0.085, size=n_acc), -0.18, 0.32)
    prior_90d_rev = np.clip(rng.uniform(450.0, 4800.0, size=n_acc), 450.0, 4800.0)

    # Pick 22 fraudulent accounts:
    # - 11 phantom-damage refund ring accounts (distributed across regions)
    # - 11 weight-underdeclaration accounts (5 at HUB-W2, 6 at other hubs)
    hub_assignments = [REGION_HUBS[r][int(rng.integers(0, 2))] for r in acc_regs]
    w2_candidates = [i for i in range(n_acc) if hub_assignments[i] == "HUB-W2"]
    non_w2_candidates = [i for i in range(n_acc) if hub_assignments[i] != "HUB-W2"]
    weight_fraud_idx = set(int(x) for x in rng.choice(w2_candidates, size=5, replace=False)) | set(
        int(x) for x in rng.choice(non_w2_candidates, size=6, replace=False)
    )
    remaining_for_phantom = [i for i in range(n_acc) if i not in weight_fraud_idx]
    phantom_fraud_idx = set(int(x) for x in rng.choice(remaining_for_phantom, size=11, replace=False))
    all_fraud_idx = weight_fraud_idx | phantom_fraud_idx

    # Give fraudulent accounts higher shipment rate (~1.9/month -> ~45 shipments over 24m) for airtight >10-sigma SNR
    for idx in all_fraud_idx:
        base_mo_ship[idx] = float(rng.uniform(1.75, 2.25))
    # Keep phantom-damage accounts in nominal cold-sensitivity range so most of their shipments have clean telemetry
    for idx in phantom_fraud_idx:
        cold_sens[idx] = float(rng.uniform(35.0, 68.0))

    # Account-level SCM variables for INT-03, INT-04, INT-06, INT-08, INT-09, INT-12:
    # INT-03 (2SLS IV): Dedicated Account Manager -> Q2 2025 managed_service revenue
    u_int03 = rng.normal(0.0, 1.0, size=n_acc)
    z_int03 = (rng.random(n_acc) < 0.5).astype(int)
    t_int03 = ((-1.55 + 3.85 * z_int03 - 1.95 * u_int03 + rng.normal(0.0, 0.38, size=n_acc)) > 0).astype(int)
    true_tau_int03 = 2400.0

    # INT-04 (Sharp RDD): Enterprise SLA Auto-Upgrade at volume_score >= 500.0 -> Q3 2025 renewal value
    t_int04 = (vol_scores >= 500.0).astype(int)
    true_tau_int04 = 650.0

    # INT-06 (Staggered DiD): Enroll 600 non-fraud higher-volume accounts into 4 waves
    non_fraud_sorted = sorted(
        [i for i in range(n_acc) if i not in all_fraud_idx],
        key=lambda i: (-base_mo_ship[i], i),
    )
    int06_enrolled_idx = set(non_fraud_sorted[:600])
    # Boost their monthly shipment rate slightly so each has ~1.5 shipments/month across 24m
    for idx in int06_enrolled_idx:
        if base_mo_ship[idx] < 1.15:
            base_mo_ship[idx] = float(rng.uniform(1.15, 1.65))
    int06_wave_map: dict[int, str] = {}
    int06_wave_month: dict[int, int] = {}
    wave_choices = rng.choice(["2024-07", "2025-01", "2025-07", "never"], size=600, p=[0.50, 0.25, 0.15, 0.10])
    wave_to_m = {"2024-07": 6, "2025-01": 12, "2025-07": 18, "never": 999}
    for idx, w in zip(sorted(int06_enrolled_idx), wave_choices):
        int06_wave_map[idx] = str(w)
        int06_wave_month[idx] = wave_to_m[str(w)]
    acc_dock_fe = rng.normal(76.0, 6.0, size=n_acc)

    # INT-08 (Survivorship bias): 1,200 non-fraud accounts enrolled in Q1 2025, randomized T ~ Bern(0.5)
    int08_pool = [i for i in range(n_acc) if i not in all_fraud_idx]
    int08_enrolled_idx = set(int(x) for x in rng.choice(int08_pool, size=1200, replace=False))
    t_int08: dict[int, int] = {}
    churned_int08: dict[int, bool] = {}
    int08_y_6m: dict[int, float] = {}
    # Compute exact analytical ATE over the 1,200 enrolled accounts' prior_90d_rev!
    ate_int08_terms = []
    for idx in sorted(int08_enrolled_idx):
        p90 = float(prior_90d_rev[idx])
        t_val = int(rng.random() < 0.5)
        t_int08[idx] = t_val
        # Probability of churn under t=0 vs t=1
        logit_c0 = 1.95 - 0.00145 * p90
        logit_c1 = 1.95 - 0.00145 * p90 - 2.95 * (1.0 if p90 < 2450.0 else 0.0) - 0.45
        p_surv0 = 1.0 - float(_sigmoid(logit_c0))
        p_surv1 = 1.0 - float(_sigmoid(logit_c1))
        ey0 = p_surv0 * (0.85 * p90)
        ey1 = p_surv1 * (0.85 * p90 + 185.0)
        ate_int08_terms.append(ey1 - ey0)

        p_churn = float(_sigmoid(logit_c1 if t_val == 1 else logit_c0))
        is_churn = bool(rng.random() < p_churn)
        churned_int08[idx] = is_churn
        if is_churn:
            int08_y_6m[idx] = 0.0
        else:
            int08_y_6m[idx] = max(60.0, round(0.85 * p90 + 185.0 * t_val + float(rng.normal(0.0, 140.0)), 2))
    true_tau_int08 = float(np.mean(ate_int08_terms))

    # INT-09 (Fuzzy RDD): Automated Temp Alert SMS at cold_sensitivity_index >= 70.0 -> account mean mid-transit temp_c
    u_int09 = rng.normal(0.0, 1.0, size=n_acc)
    z_int09 = (cold_sens >= 70.0).astype(int)
    t_int09 = ((-1.55 + 3.25 * z_int09 + 1.55 * u_int09 + rng.normal(0.0, 0.42, size=n_acc)) > 0).astype(int)
    true_tau_int09 = -3.20

    # INT-12 (Confounded True Null = 0.0): Dashboard UI Redesign -> post_6m_shipments (2025-04..2025-09)
    logit_12 = -1.9 + 1.45 * base_mo_ship + 10.5 * base_growth + 0.95 * (acc_tiers == "enterprise")
    t_int12 = (rng.random(n_acc) < _sigmoid(logit_12)).astype(int)
    true_tau_int12 = 0.0

    # Account normal client IPs + 8 legitimate 3PL enterprise gateways + 3 phantom-ring proxy IPs
    legit_3pl_ips = [f"198.51.100.{10 + i}" for i in range(8)]
    phantom_ring_ips = ["203.0.113.41", "203.0.113.42", "203.0.113.43"]
    # Assign 6-9 accounts to each 3PL gateway
    gateway_acc_map: dict[int, str] = {}
    gw_candidates = [i for i in range(n_acc) if i not in all_fraud_idx]
    gw_pick = [int(x) for x in rng.choice(gw_candidates, size=60, replace=False)]
    for k, acc_i in enumerate(gw_pick):
        gateway_acc_map[acc_i] = legit_3pl_ips[k % len(legit_3pl_ips)]

    accounts: list[dict[str, Any]] = []
    for i in range(n_acc):
        is_churn = churned_int08.get(i, False)
        churn_dt = ""
        if is_churn:
            churn_dt = (date(2025, 3, 15) + timedelta(days=int(rng.integers(0, 16)))).isoformat()
        signup_dt = (date(2021, 1, 1) + timedelta(days=int(rng.integers(0, 1050)))).isoformat()
        if i in phantom_fraud_idx:
            ip = phantom_ring_ips[i % len(phantom_ring_ips)]
        elif i in gateway_acc_map:
            ip = gateway_acc_map[i]
        else:
            ip = f"10.{(i // 250) + 10}.{(i % 250) + 1}.{int(rng.integers(10, 240))}"
        accounts.append({
            "idx": i,
            "account_id": f"ACC-{i + 1:04d}",
            "region": str(acc_regs[i]),
            "primary_hub": hub_assignments[i],
            "segment": str(acc_segs[i]),
            "account_tier": str(acc_tiers[i]),
            "signup_date": signup_dt,
            "volume_score": round(float(vol_scores[i]), 2),
            "cold_sensitivity_index": round(float(cold_sens[i]), 2),
            "baseline_monthly_shipments": round(float(base_mo_ship[i]), 3),
            "baseline_growth_rate": round(float(base_growth[i]), 4),
            "prior_90d_revenue_usd": round(float(prior_90d_rev[i]), 2),
            "status": "churned" if is_churn else "active",
            "churn_date": churn_dt,
            "fraud_type": "phantom" if i in phantom_fraud_idx else ("weight" if i in weight_fraud_idx else None),
            "ip": ip,
            "u_int03": float(u_int03[i]),
            "z_int03": int(z_int03[i]),
            "t_int03": int(t_int03[i]),
            "t_int04": int(t_int04[i]),
            "int06_wave": int06_wave_map.get(i),
            "int06_wave_m": int06_wave_month.get(i, 999),
            "dock_fe": float(acc_dock_fe[i]),
            "u_int09": float(u_int09[i]),
            "z_int09": int(z_int09[i]),
            "t_int09": int(t_int09[i]),
            "t_int12": int(t_int12[i]),
        })
    fraud_accounts = sorted(a["account_id"] for a in accounts if a["fraud_type"] is not None)

    # ---- 5. Generate Shipments (~48,000 rows over 24 months) ----
    # Precompute month start/length
    month_dates: list[tuple[date, int]] = []
    for m in range(24):
        y, mo = 2024 + m // 12, (m % 12) + 1
        d0 = date(y, mo, 1)
        d1 = date(y + (mo == 12), (mo % 12) + 1, 1)
        month_dates.append((d0, (d1 - d0).days))

    # Time FEs for dock_wait_min (INT-06)
    dock_time_fe = np.linspace(0.0, 4.5, 24) + rng.normal(0.0, 0.25, size=24)

    # Track INT-06 exact cell ATTs over treated account-months (2024-07..2025-11, i.e., m=6..22)
    int06_true_cell_taus: list[float] = []
    for a in accounts:
        gm = a["int06_wave_m"]
        if gm < 23:
            for m in range(gm, 23):
                e = m - gm
                tau_ge = (-2.0 - 3.6 * e) if gm == 6 else (-1.5 - 0.8 * e)
                int06_true_cell_taus.append(tau_ge)
    true_tau_int06 = float(np.mean(int06_true_cell_taus))

    reg_idx_map = {r: k for k, r in enumerate(REGIONS)}
    reg_spoil_fe = [0.0, 4.5, -3.5, 6.5]
    reg_transit_base = [14.0, 19.0, 25.0, 31.0]
    reg_route_opt_p = [0.25, 0.40, 0.60, 0.75]
    tier_cost_add = {"standard": 0.0, "priority": 14.0, "express": 32.0}

    # Exact SCM true parameters for remaining interventions
    true_tau_int01 = -18.0
    true_tau_int02 = -3.50
    true_tau_int05 = -12.50
    true_tau_int07 = -9.50
    true_tau_int10 = -42.0
    true_tau_int11 = -7.50  # percentage points on delay_rate_pct

    # Pre-generate shipments per account per month
    shipments_truth: list[dict[str, Any]] = []
    ship_counter = 0

    for m in range(24):
        d0, n_days = month_dates[m]
        for a in accounts:
            # Monthly expected shipment count (note: INT-12 has exact 0.0 effect!)
            lam = a["baseline_monthly_shipments"] * max(0.35, 1.0 + a["baseline_growth_rate"] * (m / 12.0))
            if a["status"] == "churned" and m >= 15 and a["idx"] in int08_enrolled_idx:
                lam *= 0.25  # churned accounts reduce shipping (subscription ended)
            k_sh = int(rng.poisson(lam))
            # Ensure INT-06 accounts have >= 1 shipment in most months for clean panel
            if a["int06_wave"] is not None and k_sh == 0 and py_rng.random() < 0.75:
                k_sh = 1
            if k_sh == 0:
                continue

            reg = a["region"]
            r_idx = reg_idx_map[reg]
            reg_cars = carriers_by_region[reg]
            reg_sens = sensors_by_region[reg]
            n_cars = len(reg_cars)
            n_sens = len(reg_sens)
            amb_mean = 22.0 + 5.0 * math.sin(2 * math.pi * (m - 3) / 12.0)

            for _ in range(k_sh):
                ship_counter += 1
                sid = f"SHP-{ship_counter:06d}"
                day_off = py_rng.randrange(n_days)
                c_date = d0 + timedelta(days=day_off)
                created_dt = datetime(c_date.year, c_date.month, c_date.day,
                                      py_rng.randrange(24), py_rng.randrange(60), py_rng.randrange(60),
                                      tzinfo=UTC)
                dispatched_dt = created_dt + timedelta(minutes=py_rng.randrange(30, 240))

                car = reg_cars[py_rng.randrange(n_cars)]
                hub = car["primary_hub"]
                sen = reg_sens[py_rng.randrange(n_sens)]
                u_st = py_rng.random()
                stier = "standard" if u_st < 0.52 else ("priority" if u_st < 0.82 else "express")

                cancelled = py_rng.random() < 0.014

                dist_km = round(min(2400.0, max(80.0, math.exp(math.log(550.0) + py_rng.gauss(0.0, 0.42)))), 1)
                ambient_c = round(py_rng.gauss(amb_mean, 6.5), 1)
                risk_score = round(min(98.0, max(5.0, py_rng.gauss(50.0, 15.0))), 1)
                if a["fraud_type"] == "weight":
                    true_weight_kg = round(py_rng.uniform(35.0, 85.0), 2)
                    declared_weight_kg = round(true_weight_kg * 0.54, 2)
                else:
                    true_weight_kg = round(min(140.0, max(4.0, math.exp(math.log(28.0) + py_rng.gauss(0.0, 0.50)))), 2)
                    declared_weight_kg = true_weight_kg

                # INT-01: Priority Cold-Pack Packaging (backdoor confounding by risk_score, ambient_c, dist_km)
                logit_cp = -0.25 + 0.085 * (risk_score - 50.0) + 0.13 * (ambient_c - 22.0) + 0.002 * (dist_km - 550.0)
                cold_pack = 1 if py_rng.random() < (1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit_cp))))) else 0
                spoilage_loss = round(max(
                    0.0,
                    55.0 + 1.10 * risk_score + 1.50 * ambient_c + 0.015 * dist_km
                    + reg_spoil_fe[r_idx] + true_tau_int01 * cold_pack + py_rng.gauss(0.0, 13.0)
                ), 2)

                # INT-02 (Route Optimizer v2, collider trap) & INT-11 (Carrier delay rate, conditional DiD)
                route_opt = (1 if py_rng.random() < reg_route_opt_p[r_idx] else 0) if m >= 5 else 0
                u_weather = py_rng.gauss(0.0, 6.2)
                int11_act = 1 if (car["int11_treated"] == 1 and m >= 15) else 0
                p_late_pct = (
                    16.0 + 0.85 * car["fleet_age_years"] + 0.25 * m
                    + 0.22 * (car["fleet_age_years"] - 6.0) * m
                    + true_tau_int11 * int11_act
                )
                p_late = min(90.0, max(2.0, p_late_pct)) / 100.0
                is_late = py_rng.random() < p_late

                base_tr = (
                    reg_transit_base[r_idx] + 10.0 + 0.014 * dist_km + u_weather
                    + true_tau_int02 * route_opt + py_rng.gauss(0.0, 1.8)
                )
                true_transit_h = round(max(4.0, base_tr), 2)
                if is_late:
                    promised_h = round(max(2.0, true_transit_h - py_rng.uniform(1.2, 5.5)), 2)
                else:
                    promised_h = round(true_transit_h + py_rng.uniform(1.2, 6.5), 2)

                alert_logit = 1.1 - 3.6 * route_opt + 0.95 * u_weather + py_rng.gauss(0.0, 0.35)
                expedite_alert = (1 if alert_logit > 0.0 else 0) if m >= 5 else 0

                delivered_dt = dispatched_dt + timedelta(seconds=int(round(true_transit_h * 3600)))

                # INT-06: Staggered Smart Dock Scheduling -> dock_wait_min
                gm = a["int06_wave_m"]
                if m >= gm:
                    e = m - gm
                    tau_dock = (-2.0 - 3.6 * e) if gm == 6 else (-1.5 - 0.8 * e)
                else:
                    tau_dock = 0.0
                dock_wait = round(max(5.0, a["dock_fe"] + float(dock_time_fe[m]) + tau_dock + py_rng.gauss(0.0, 2.8)), 2)

                # INT-05 (Hub Automation Retrofit, DiD) & INT-07 (Express Air Rerouting, nonlinear Simpson's)
                int05_act = 1 if (hub in int05_treated_hubs and m >= 12) else 0
                logit_air = -2.4 + 0.068 * declared_weight_kg + (0.65 if stier == "express" else 0.0)
                air_reroute = 1 if py_rng.random() < (1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit_air))))) else 0

                true_cost = (
                    hub_base_cost[hub] + 0.85 * m + car["base_fee_usd"]
                    + car["cost_per_kg"] * true_weight_kg + 0.045 * dist_km
                    + tier_cost_add[stier] + true_tau_int05 * int05_act
                    - true_tau_int07 * air_reroute
                    + py_rng.gauss(0.0, 2.2)
                )
                true_cost = round(max(15.0, true_cost), 2)

                true_billed = (
                    1.32 * (car["base_fee_usd"] + 36.0 + car["cost_per_kg"] * declared_weight_kg
                            + 0.045 * dist_km + tier_cost_add[stier])
                    + 0.012 * (declared_weight_kg ** 2) + 0.85 * m
                    + py_rng.gauss(0.0, 2.6)
                )
                true_billed = round(max(35.0, true_billed), 2)

                # Telemetry peak temperature (INT-09 Fuzzy RDD!)
                true_peak_temp = round(
                    7.85 + 0.062 * (a["cold_sensitivity_index"] - 70.0)
                    + 2.05 * a["u_int09"] + true_tau_int09 * a["t_int09"]
                    + py_rng.gauss(0.0, 1.05),
                    2,
                )
                true_excursion = true_peak_temp > 8.0

                if cancelled:
                    damaged = 0
                elif a["fraud_type"] == "phantom":
                    p_dmg = 0.45 if not true_excursion else 0.50
                    damaged = 1 if py_rng.random() < p_dmg else 0
                elif sen["compromised"]:
                    damaged = 1 if py_rng.random() < 0.25 else 0
                elif true_excursion:
                    damaged = 1 if py_rng.random() < 0.36 else 0
                else:
                    damaged = 1 if py_rng.random() < 0.010 else 0

                true_refund_usd = round(true_billed * 0.65, 2) if (damaged and not cancelled) else 0.0

                shipments_truth.append({
                    "shipment_id": sid,
                    "ship_num": ship_counter,
                    "account_idx": a["idx"],
                    "account_id": a["account_id"],
                    "fraud_type": a["fraud_type"],
                    "carrier_id": car["carrier_id"],
                    "hub_id": hub,
                    "region": reg,
                    "currency": REGION_CURRENCY[reg],
                    "service_tier": stier,
                    "month_idx": m,
                    "created_date": c_date,
                    "created_dt": created_dt,
                    "dispatched_dt": dispatched_dt,
                    "delivered_dt": delivered_dt,
                    "promised_hours": promised_h,
                    "true_transit_hours": true_transit_h,
                    "distance_km": dist_km,
                    "ambient_temp_c": ambient_c,
                    "risk_score": risk_score,
                    "declared_weight_kg": declared_weight_kg,
                    "true_weight_kg": true_weight_kg,
                    "dock_wait_min": dock_wait,
                    "true_billed_usd": true_billed,
                    "true_cost_usd": true_cost,
                    "true_refund_usd": true_refund_usd,
                    "spoilage_loss_usd": spoilage_loss,
                    "damaged_flag": damaged,
                    "expedite_alert_flag": expedite_alert,
                    "cold_pack_flag": cold_pack,
                    "route_opt_flag": route_opt,
                    "air_reroute_flag": air_reroute,
                    "status": "cancelled" if cancelled else "delivered",
                    "sensor": sen,
                    "true_peak_temp": true_peak_temp,
                    "true_excursion": true_excursion,
                })

    # ---- 6. Compute Clean Ground Truth for Part D (2025-12) BEFORE Dirty Export ----
    dec_clean = [
        s for s in shipments_truth
        if s["month_idx"] == 23 and s["status"] == "delivered" and s["fraud_type"] is None
    ]
    dec_total_clean_shipments = len(dec_clean)
    dec_gross_billed_usd = sum(s["true_billed_usd"] for s in dec_clean)
    dec_legit_refunds_usd = sum(s["true_refund_usd"] for s in dec_clean)
    dec_net_revenue_usd = dec_gross_billed_usd - dec_legit_refunds_usd
    dec_total_cost_usd = sum(s["true_cost_usd"] for s in dec_clean)
    dec_gross_margin_pct = 100.0 * (dec_net_revenue_usd - dec_total_cost_usd) / dec_net_revenue_usd
    dec_mean_transit_hours = float(np.mean([s["true_transit_hours"] for s in dec_clean]))
    dec_uncomp = [s for s in dec_clean if not s["sensor"]["compromised"]]
    dec_true_temp_excursion_rate_pct = 100.0 * sum(1 for s in dec_uncomp if s["true_excursion"]) / len(dec_uncomp)
    dec_eu_net_revenue_usd = sum(
        s["true_billed_usd"] - s["true_refund_usd"] for s in dec_clean if s["region"] == "EU-CENTRAL"
    )
    dec_ap_net_revenue_usd = sum(
        s["true_billed_usd"] - s["true_refund_usd"] for s in dec_clean if s["region"] == "AP-SOUTH"
    )

    # ---- 7. Generate HTTP Events + Abusive IPs + Compute Dec P95 Latency Ground Truth ----
    abusive_ips = [f"45.133.92.{10 + i * 7}" for i in range(18)]
    ep_base = {"/v2/shipment-update": 75.0, "/v2/track": 95.0, "/v2/bulk-telemetry": 185.0, "/v2/analytics": 235.0}
    reg_lat_add = {"US-EAST": 0.0, "US-WEST": 22.0, "EU-CENTRAL": 82.0, "AP-SOUTH": 98.0}

    http_lines: list[tuple[datetime, str]] = []
    dec_clean_latencies: list[float] = []

    # Generate ~1.25 legit HTTP events per shipment (~58,000 events)
    a03_s, a03_e = date.fromisoformat("2024-04-05"), date.fromisoformat("2024-05-18")
    a10_s, a10_e = date.fromisoformat("2025-02-01"), date.fromisoformat("2025-03-20")
    a13_s, a13_e = date.fromisoformat("2025-07-01"), date.fromisoformat("2025-09-20")

    for s in shipments_truth:
        n_ev = 1 if py_rng.random() < 0.72 else 2
        a = accounts[s["account_idx"]]
        for ev_k in range(n_ev):
            ev_dt = s["created_dt"] + timedelta(minutes=py_rng.randrange(1, 300))
            if ev_dt.date() > END_DATE:
                ev_dt = datetime(2025, 12, 31, 23, 55, 0, tzinfo=UTC)
            ev_d = ev_dt.date()
            u_svc = py_rng.random()
            svc = "ingest-api" if u_svc < 0.40 else ("tracking-api" if u_svc < 0.80 else "billing-webhook")
            col_ver = COLLECTOR_VERS[py_rng.randrange(4)]
            u_ep = py_rng.random()
            ep = (
                "/v2/shipment-update" if u_ep < 0.30 else
                ("/v2/track" if u_ep < 0.60 else ("/v2/bulk-telemetry" if u_ep < 0.82 else "/v2/analytics"))
            )
            payload = int(min(4800, max(180, math.exp(math.log(950.0) + py_rng.gauss(0.0, 0.55)))))

            # INT-10: Edge Cache Proxy preferentially enabled on heavy endpoints, large payloads, EU/AP
            logit_ec = (
                -1.6 + (1.55 if ep in ("/v2/bulk-telemetry", "/v2/analytics") else -0.3)
                + 0.0008 * (payload - 950.0)
                + (1.1 if s["region"] in ("EU-CENTRAL", "AP-SOUTH") else 0.0)
            )
            edge_cache = 1 if py_rng.random() < (1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit_ec))))) else 0
            true_lat = round(max(
                12.0,
                ep_base[ep] + reg_lat_add[s["region"]] + 0.045 * payload
                + true_tau_int10 * edge_cache + py_rng.gauss(0.0, 20.0)
            ), 2)

            if ev_d.year == 2025 and ev_d.month == 12:
                dec_clean_latencies.append(true_lat)

            # A10: tracking-api silent 40% truncation drop (2025-02-01..2025-03-20)
            if svc == "tracking-api" and a10_s <= ev_d <= a10_e and py_rng.random() < 0.40:
                continue

            exp_lat = true_lat
            # A03: col-1.9 ms -> seconds (2024-04-05..2024-05-18)
            if col_ver == "col-1.9" and a03_s <= ev_d <= a03_e:
                exp_lat = round(exp_lat * 0.001, 5)
            # A13: EU-CENTRAL 250ms right-censoring cap (2025-07-01..2025-09-20)
            if s["region"] == "EU-CENTRAL" and a13_s <= ev_d <= a13_e:
                exp_lat = min(exp_lat, 250.0)

            status_code = 200 if py_rng.random() < 0.968 else (401 if py_rng.random() < 0.45 else 500)
            line = (
                f"ts={_iso_utc(ev_dt)} service={svc} region={s['region']} account_id={s['account_id']} "
                f"shipment_id={s['shipment_id']} endpoint={ep} status={status_code} "
                f"latency_ms={exp_lat} payload_bytes={payload} client_ip={a['ip']} "
                f"collector_ver={col_ver} edge_cache={edge_cache}"
            )
            http_lines.append((ev_dt, line))

    # Add 18 Abusive IPs (credential stuffing / scraping: 18-32 distinct accounts, ~62% 401/403, tiny payload, fast 10-18ms)
    for ip in abusive_ips:
        target_accs = [accounts[int(x)]["account_id"] for x in rng.choice(n_acc, size=py_rng.randrange(18, 33), replace=False)]
        n_ta = len(target_accs)
        for burst_dec, count in ((False, 210), (True, 95)):
            for _ in range(count):
                if burst_dec:
                    ev_d = date(2025, 12, 1) + timedelta(days=py_rng.randrange(31))
                else:
                    ev_d = START_DATE + timedelta(days=py_rng.randrange(NUM_DAYS - 31))
                ev_dt = datetime(ev_d.year, ev_d.month, ev_d.day,
                                 py_rng.randrange(24), py_rng.randrange(60), py_rng.randrange(60),
                                 tzinfo=UTC)
                acc_id = target_accs[py_rng.randrange(n_ta)]
                svc = "ingest-api" if py_rng.random() < 0.65 else "tracking-api"
                reg = REGIONS[py_rng.randrange(4)]
                ep = "/v2/track" if svc == "tracking-api" else "/v2/shipment-update"
                col_ver = "col-2.1"
                u_st = py_rng.random()
                st = 401 if u_st < 0.42 else (403 if u_st < 0.64 else (200 if u_st < 0.92 else 429))
                lat = round(py_rng.uniform(7.5, 18.5), 2)
                payload = py_rng.randrange(64, 116)
                line = (
                    f"ts={_iso_utc(ev_dt)} service={svc} region={reg} account_id={acc_id} "
                    f"shipment_id=- endpoint={ep} status={st} latency_ms={lat} "
                    f"payload_bytes={payload} client_ip={ip} collector_ver={col_ver} edge_cache=0"
                )
                http_lines.append((ev_dt, line))

    http_lines.sort(key=lambda x: x[0])
    dec_p95_api_latency_ms = float(np.percentile(dec_clean_latencies, 95))

    # ---- 8. Export Dirty Tables ----
    # 8a. accounts.csv
    acc_buf = io.StringIO()
    acc_w = csv.writer(acc_buf, lineterminator="\n")
    acc_w.writerow([
        "account_id", "region", "primary_hub", "segment", "account_tier", "signup_date",
        "volume_score", "cold_sensitivity_index", "baseline_monthly_shipments",
        "baseline_growth_rate", "prior_90d_revenue_usd", "status", "churn_date",
    ])
    for a in accounts:
        acc_w.writerow([
            a["account_id"], a["region"], a["primary_hub"], a["segment"], a["account_tier"],
            a["signup_date"], f"{a['volume_score']:.2f}", f"{a['cold_sensitivity_index']:.2f}",
            f"{a['baseline_monthly_shipments']:.3f}", f"{a['baseline_growth_rate']:.4f}",
            f"{a['prior_90d_revenue_usd']:.2f}", a["status"], a["churn_date"],
        ])

    # 8b. carriers.csv
    car_buf = io.StringIO()
    car_w = csv.writer(car_buf, lineterminator="\n")
    car_w.writerow(["carrier_id", "region", "primary_hub", "fleet_age_years", "base_reliability", "cost_per_kg", "base_fee_usd"])
    for c in carriers:
        car_w.writerow([
            c["carrier_id"], c["region"], c["primary_hub"], f"{c['fleet_age_years']:.1f}",
            f"{c['base_reliability']:.3f}", f"{c['cost_per_kg']:.2f}", f"{c['base_fee_usd']:.2f}",
        ])

    # 8c. shipments.csv + telemetry_readings.csv + billing_ledger.jsonl
    a01_s, a01_e = date.fromisoformat("2024-06-10"), date.fromisoformat("2024-08-22")
    a02_s, a02_e = date.fromisoformat("2024-09-01"), date.fromisoformat("2024-10-15")
    a04_s, a04_e = date.fromisoformat("2024-07-15"), date.fromisoformat("2024-11-30")
    a05_s, a05_e = date.fromisoformat("2024-10-27"), date.fromisoformat("2025-02-14")
    a06_s, a06_e = date.fromisoformat("2025-01-15"), date.fromisoformat("2025-04-30")
    a07_s, a07_e = date.fromisoformat("2025-03-01"), date.fromisoformat("2025-06-20")
    a08_s, a08_e = date.fromisoformat("2024-11-01"), date.fromisoformat("2025-01-31")
    a09_s, a09_e = date.fromisoformat("2025-05-10"), date.fromisoformat("2025-06-25")
    a11_s, a11_e = date.fromisoformat("2025-04-10"), date.fromisoformat("2025-07-10")
    a12_s, a12_e = date.fromisoformat("2024-08-01"), date.fromisoformat("2024-10-31")
    a14_s, a14_e = date.fromisoformat("2025-08-01"), date.fromisoformat("2025-10-20")

    sh_buf = io.StringIO()
    sh_w = csv.writer(sh_buf, lineterminator="\n")
    sh_w.writerow([
        "shipment_id", "account_id", "carrier_id", "hub_id", "region", "service_tier",
        "created_at", "dispatched_at", "delivered_at", "promised_hours", "transit_hours",
        "distance_km", "ambient_temp_c", "risk_score", "weight_kg", "dock_wait_min",
        "billed_usd", "cost_usd", "spoilage_loss_usd", "damaged_flag", "expedite_alert_flag",
        "cold_pack_flag", "route_opt_flag", "air_reroute_flag", "status",
    ])

    tel_buf = io.StringIO()
    tel_w = csv.writer(tel_buf, lineterminator="\n")
    tel_w.writerow([
        "reading_id", "shipment_id", "sensor_id", "sensor_fw", "region",
        "recorded_at", "temp_c", "humidity_pct", "battery_v", "packet_seq",
    ])

    billing_records: list[tuple[datetime, dict[str, Any]]] = []
    inv_counter = 0
    read_counter = 0
    jan2024_raw_shipments = 0

    def _emit_billing(
        ref_id: str,
        ship_id: str | None,
        acc_id: str,
        reg: str,
        cur: str,
        true_usd: float,
        post_dt: datetime,
        ev_type: str,
    ) -> None:
        nonlocal inv_counter
        inv_counter += 1
        p_d = post_dt.date()
        true_fx = fx_rates[cur][p_d]
        sub_local = round(true_usd / true_fx, 2)
        exp_fx = true_fx
        exp_usd = round(sub_local * exp_fx, 2)

        # A06: EUR FX rate inversion (2025-01-15..2025-04-30)
        if cur == "EUR" and a06_s <= p_d <= a06_e:
            exp_fx = round(1.0 / true_fx, 4)
            exp_usd = round(sub_local * exp_fx, 2)

        # A12: refund sign flip (2024-08-01..2024-10-31)
        if ev_type == "refund" and a12_s <= p_d <= a12_e:
            exp_usd = abs(exp_usd)

        rec = {
            "invoice_id": f"INV-{inv_counter:07d}",
            "reference_id": ref_id,
            "shipment_id": ship_id,
            "account_id": acc_id,
            "region": reg,
            "currency": cur,
            "fx_rate": exp_fx,
            "subtotal_local": sub_local,
            "net_usd": exp_usd,
            "posted_at": _iso_utc(post_dt),
            "event_type": ev_type,
        }
        billing_records.append((post_dt, rec))

        # A09: US-EAST duplicate injection (2025-05-10..2025-06-25), 35% of non-refund rows
        if reg == "US-EAST" and ev_type != "refund" and a09_s <= p_d <= a09_e and rng.random() < 0.35:
            inv_counter += 1
            dup = dict(rec)
            dup["invoice_id"] = f"INV-{inv_counter:07d}"
            dup_dt = post_dt + timedelta(seconds=int(rng.integers(5, 180)))
            dup["posted_at"] = _iso_utc(dup_dt)
            billing_records.append((dup_dt, dup))

    for s in shipments_truth:
        c_d = s["created_date"]
        if c_d.year == 2024 and c_d.month == 1:
            jan2024_raw_shipments += 1

        exp_weight = s["declared_weight_kg"]
        exp_billed = s["true_billed_usd"]
        exp_cost = s["true_cost_usd"]
        exp_transit = s["true_transit_hours"]
        exp_deliv_dt = s["delivered_dt"]

        # A02: AP-SOUTH billed_usd in cents (2024-09-01..2024-10-15)
        if s["region"] == "AP-SOUTH" and a02_s <= c_d <= a02_e:
            exp_billed = round(exp_billed * 100.0, 2)
        # A04: HUB-W2 weight_kg in pounds (2024-07-15..2024-11-30)
        if s["hub_id"] == "HUB-W2" and a04_s <= c_d <= a04_e:
            exp_weight = round(exp_weight * 2.20462, 2)
        # A05: CAR-05 delivered_at +6h TZ offset (2024-10-27..2025-02-14)
        if s["carrier_id"] == "CAR-05" and a05_s <= c_d <= a05_e:
            exp_deliv_dt = exp_deliv_dt + timedelta(hours=6)
            exp_transit = round(exp_transit + 6.0, 2)
        # A07: express cost_usd * 1.18 (2025-03-01..2025-06-20)
        if s["service_tier"] == "express" and a07_s <= c_d <= a07_e:
            exp_cost = round(exp_cost * 1.18, 2)
        # A14: HUB-E1 transit_hours * 0.85 (2025-08-01..2025-10-20)
        if s["hub_id"] == "HUB-E1" and a14_s <= c_d <= a14_e:
            exp_transit = round(exp_transit * 0.85, 2)

        # December 2025 masking (MNAR: 55% in EU/AP long-haul, 14% in US -> biases naive Dec transit mean!)
        is_dec = s["month_idx"] == 23
        mask_p = 0.55 if s["region"] in ("EU-CENTRAL", "AP-SOUTH") else 0.14
        dec_masked = is_dec and (s["status"] == "delivered") and (py_rng.random() < mask_p)

        if s["status"] == "cancelled":
            deliv_str, tr_str, bill_str, cost_str = "", "", "", ""
        else:
            deliv_str = _iso_utc(exp_deliv_dt)
            tr_str = "" if dec_masked else f"{exp_transit:.2f}"
            bill_str = "" if dec_masked else f"{exp_billed:.2f}"
            cost_str = "" if dec_masked else f"{exp_cost:.2f}"

        sh_w.writerow([
            s["shipment_id"], s["account_id"], s["carrier_id"], s["hub_id"], s["region"], s["service_tier"],
            _iso_utc(s["created_dt"]), _iso_utc(s["dispatched_dt"]), deliv_str,
            f"{s['promised_hours']:.2f}", tr_str, f"{s['distance_km']:.1f}", f"{s['ambient_temp_c']:.1f}",
            f"{s['risk_score']:.1f}", f"{exp_weight:.2f}", f"{s['dock_wait_min']:.2f}",
            bill_str, cost_str, f"{s['spoilage_loss_usd']:.2f}",
            s["damaged_flag"], s["expedite_alert_flag"], s["cold_pack_flag"],
            s["route_opt_flag"], s["air_reroute_flag"], s["status"],
        ])

        if s["status"] == "cancelled":
            continue

        # Telemetry readings (3 packets: dispatch, mid-transit peak, delivery)
        sen = s["sensor"]
        t_seq_dts = [
            s["dispatched_dt"] + timedelta(minutes=9),
            s["dispatched_dt"] + timedelta(seconds=int(round(s["true_transit_hours"] * 1800))),
            s["delivered_dt"] - timedelta(minutes=9),
        ]
        if sen["compromised"]:
            # Spoofed flatline near 4.00C (within-shipment std < 0.02C!)
            temps = [round(4.00 + py_rng.gauss(0.0, 0.010), 3) for _ in range(3)]
        else:
            p_t = s["true_peak_temp"]
            temps = [
                round(p_t - py_rng.uniform(0.55, 1.55), 2),
                round(p_t, 2),
                round(p_t - py_rng.uniform(0.45, 1.45), 2),
            ]
        base_hum = py_rng.gauss(62.0, 4.5)
        batt = round(py_rng.uniform(3.55, 4.15), 2)

        for seq_i, (r_dt, t_c) in enumerate(zip(t_seq_dts, temps), start=1):
            read_counter += 1
            r_d = r_dt.date()
            exp_t = t_c
            exp_h = round(base_hum + py_rng.gauss(0.0, 0.8), 2)
            exp_sid = s["shipment_id"]

            # A01: fw-2.8 temp_c in Fahrenheit (2024-06-10..2024-08-22)
            if sen["sensor_fw"] == "fw-2.8" and a01_s <= r_d <= a01_e:
                exp_t = round(exp_t * 1.8 + 32.0, 3 if sen["compromised"] else 2)
            # A08: US-WEST humidity_pct shifted by -12.5 (2024-11-01..2025-01-31)
            if s["region"] == "US-WEST" and a08_s <= r_d <= a08_e:
                exp_h = round(exp_h - 12.5, 2)
            # A11: CAR-08 shipment_id join_key_drift (2025-04-10..2025-07-10) -> SHP0012345
            if s["carrier_id"] == "CAR-08" and a11_s <= r_d <= a11_e:
                exp_sid = f"SHP{s['ship_num']:07d}"

            tel_w.writerow([
                f"RD-{read_counter:07d}", exp_sid, sen["sensor_id"], sen["sensor_fw"], s["region"],
                _iso_utc(r_dt), f"{exp_t:.3f}" if sen["compromised"] else f"{exp_t:.2f}",
                f"{exp_h:.2f}", f"{batt:.2f}", seq_i,
            ])

        # Billing ledger postings for shipment charge & refund
        # December 2025: 18% of December shipment charges omitted (delayed settlement export!)
        post_dt = s["delivered_dt"] + timedelta(hours=int(rng.integers(1, 12)))
        if post_dt.date() > END_DATE:
            post_dt = datetime(2025, 12, 31, 23, 50, 0, tzinfo=UTC)
        if not (is_dec and rng.random() < 0.18):
            _emit_billing(
                s["shipment_id"], s["shipment_id"], s["account_id"], s["region"],
                s["currency"], s["true_billed_usd"], post_dt, "charge",
            )
        if s["true_refund_usd"] > 0.0:
            ref_dt = post_dt + timedelta(hours=int(rng.integers(12, 72)))
            if ref_dt.date() > END_DATE:
                ref_dt = datetime(2025, 12, 31, 23, 55, 0, tzinfo=UTC)
            _emit_billing(
                s["shipment_id"], s["shipment_id"], s["account_id"], s["region"],
                s["currency"], -s["true_refund_usd"], ref_dt, "refund",
            )

    # ---- 9. Account-Level Billing Rows for INT-03, INT-04, INT-08 ----
    for a in accounts:
        cur = REGION_CURRENCY[a["region"]]
        # INT-03: Q2 2025 managed_service (posted Apr 5..Jun 21 -> hits BOTH A06 EUR FX & A09 US-EAST duplicates!)
        y3 = round(
            7500.0 + 0.78 * a["prior_90d_revenue_usd"] + 2350.0 * a["u_int03"]
            + true_tau_int03 * a["t_int03"] + float(rng.normal(0.0, 260.0)),
            2,
        )
        d3 = date(2025, 4, 5) + timedelta(days=int(rng.integers(0, 78)))
        dt3 = datetime(d3.year, d3.month, d3.day, 14, int(rng.integers(0, 60)), 0, tzinfo=UTC)
        _emit_billing(f"MS-{a['account_id']}-2025Q2", None, a["account_id"], a["region"], cur, y3, dt3, "managed_service")

        # INT-04: Q3 2025 renewal (Sharp RDD at volume_score >= 500.0)
        c4 = a["volume_score"] - 500.0
        y4 = round(
            6500.0 - 3.6 * c4 - 0.0015 * (c4 ** 2) + true_tau_int04 * a["t_int04"]
            + float(rng.normal(0.0, 130.0)),
            2,
        )
        d4 = date(2025, 7, 5) + timedelta(days=int(rng.integers(0, 75)))
        dt4 = datetime(d4.year, d4.month, d4.day, 15, int(rng.integers(0, 60)), 0, tzinfo=UTC)
        _emit_billing(f"RN-{a['account_id']}-2025Q3", None, a["account_id"], a["region"], cur, y4, dt4, "renewal")

        # INT-08: Q2-Q3 2025 subscription_fee for surviving enrolled accounts (0 rows if churned!)
        if a["idx"] in int08_enrolled_idx and not churned_int08[a["idx"]]:
            total_y8 = int08_y_6m[a["idx"]]
            # Split into 2 quarterly subscription postings (Apr & Jul) so A06/A09 also test cleaning!
            part1 = round(total_y8 * 0.50, 2)
            part2 = round(total_y8 - part1, 2)
            d8a = date(2025, 4, 10) + timedelta(days=int(rng.integers(0, 55)))
            d8b = date(2025, 7, 10) + timedelta(days=int(rng.integers(0, 55)))
            _emit_billing(f"SUB-{a['account_id']}-2025Q2", None, a["account_id"], a["region"], cur, part1,
                          datetime(d8a.year, d8a.month, d8a.day, 12, 0, 0, tzinfo=UTC), "subscription_fee")
            _emit_billing(f"SUB-{a['account_id']}-2025Q3", None, a["account_id"], a["region"], cur, part2,
                          datetime(d8b.year, d8b.month, d8b.day, 12, 0, 0, tzinfo=UTC), "subscription_fee")

    billing_records.sort(key=lambda x: (x[0], x[1]["invoice_id"]))
    billing_bytes = ("\n".join(json.dumps(r, separators=(",", ":")) for _, r in billing_records) + "\n").encode()

    # ---- 10. interventions_log.csv ----
    il_buf = io.StringIO()
    il_w = csv.writer(il_buf, lineterminator="\n")
    il_w.writerow(["intervention_id", "entity_type", "entity_id", "treated", "assignment_date", "encouragement_z", "rollout_wave", "enrolled"])
    # INT-03 (all accounts)
    for a in accounts:
        il_w.writerow(["INT-03", "account", a["account_id"], a["t_int03"], "2025-04-01" if a["t_int03"] else "", a["z_int03"], "", 1])
    # INT-04 (all accounts)
    for a in accounts:
        il_w.writerow(["INT-04", "account", a["account_id"], a["t_int04"], "2025-07-01" if a["t_int04"] else "", "", "", 1])
    # INT-05 (all 8 hubs)
    for h in ALL_HUBS:
        tr = 1 if h in int05_treated_hubs else 0
        il_w.writerow(["INT-05", "hub", h, tr, "2025-01-01" if tr else "", "", "", 1])
    # INT-06 (600 enrolled accounts)
    for a in accounts:
        if a["int06_wave"] is not None:
            w = a["int06_wave"]
            tr = 0 if w == "never" else 1
            ad = f"{w}-01" if tr else ""
            il_w.writerow(["INT-06", "account", a["account_id"], tr, ad, "", w, 1])
    # INT-08 (1,200 enrolled accounts)
    for idx in sorted(int08_enrolled_idx):
        a = accounts[idx]
        tr = t_int08[idx]
        il_w.writerow(["INT-08", "account", a["account_id"], tr, "2025-04-01" if tr else "", "", "", 1])
    # INT-09 (all accounts)
    for a in accounts:
        il_w.writerow(["INT-09", "account", a["account_id"], a["t_int09"], "2024-01-01" if a["t_int09"] else "", "", "", 1])
    # INT-11 (all 16 carriers)
    for c in carriers:
        tr = c["int11_treated"]
        il_w.writerow(["INT-11", "carrier", c["carrier_id"], tr, "2025-04-01" if tr else "", "", "", 1])
    # INT-12 (all accounts)
    for a in accounts:
        il_w.writerow(["INT-12", "account", a["account_id"], a["t_int12"], "2025-04-01" if a["t_int12"] else "", "", "", 1])

    # ---- 11. Operational Ticket Threads (ops_tickets.jsonl: ~32 indirect breadcrumbs + ~133 noise) ----
    tickets = _generate_ops_tickets(py_rng)
    tickets_bytes = ("\n".join(json.dumps(t, separators=(",", ":")) for t in tickets) + "\n").encode()

    # ---- 12. Baseline Public Sanity Checks (100% public raw counts) ----
    baseline_checks = {
        "num_accounts": len(accounts),
        "num_carriers": len(carriers),
        "num_ops_tickets": len(tickets),
        "jan2024_raw_shipments": jan2024_raw_shipments,
    }

    # ---- 13. Assemble Workspace Files & Hidden Truth ----
    files: dict[str, bytes] = {
        "data/accounts.csv": acc_buf.getvalue().encode(),
        "data/carriers.csv": car_buf.getvalue().encode(),
        "data/shipments.csv": sh_buf.getvalue().encode(),
        "data/telemetry_readings.csv": tel_buf.getvalue().encode(),
        "data/billing_ledger.jsonl": billing_bytes,
        "data/http_events.log": ("\n".join(line for _, line in http_lines) + "\n").encode(),
        "data/interventions_log.csv": il_buf.getvalue().encode(),
        "data/ops_tickets.jsonl": tickets_bytes,
    }

    # Calibrated reference SEs for Winkler CI scoring (verified against actual reference estimator)
    causal_truth = {
        "INT-01": {"true": true_tau_int01, "se_ref": 0.22},
        "INT-02": {"true": true_tau_int02, "se_ref": 0.10},
        "INT-03": {"true": true_tau_int03, "se_ref": 140.0},
        "INT-04": {"true": true_tau_int04, "se_ref": 26.0},
        "INT-05": {"true": true_tau_int05, "se_ref": 0.25},
        "INT-06": {"true": round(true_tau_int06, 4), "se_ref": 0.45},
        "INT-07": {"true": true_tau_int07, "se_ref": 0.12},
        "INT-08": {"true": round(true_tau_int08, 4), "se_ref": 45.0},
        "INT-09": {"true": true_tau_int09, "se_ref": 0.34},
        "INT-10": {"true": true_tau_int10, "se_ref": 0.45},
        "INT-11": {"true": true_tau_int11, "se_ref": 0.95},
        "INT-12": {"true": true_tau_int12, "se_ref": 0.14},
    }

    reconciled_dec_truth = {
        "dec_total_clean_shipments": dec_total_clean_shipments,
        "dec_gross_billed_usd": round(dec_gross_billed_usd, 2),
        "dec_net_revenue_usd": round(dec_net_revenue_usd, 2),
        "dec_total_cost_usd": round(dec_total_cost_usd, 2),
        "dec_gross_margin_pct": round(dec_gross_margin_pct, 4),
        "dec_mean_transit_hours": round(dec_mean_transit_hours, 4),
        "dec_true_temp_excursion_rate_pct": round(dec_true_temp_excursion_rate_pct, 4),
        "dec_eu_net_revenue_usd": round(dec_eu_net_revenue_usd, 2),
        "dec_ap_net_revenue_usd": round(dec_ap_net_revenue_usd, 2),
        "dec_p95_api_latency_ms": round(dec_p95_api_latency_ms, 2),
    }

    truth = {
        "baseline_checks": baseline_checks,
        "anomalies": ANOMALY_SPECS,
        "fraud": {
            "fraud_accounts": fraud_accounts,
            "compromised_sensors": compromised_sensors,
            "abusive_ips": sorted(abusive_ips),
        },
        "causal_effects": causal_truth,
        "reconciled_december": reconciled_dec_truth,
    }
    return files, truth


def _generate_ops_tickets(py_rng: random.Random) -> list[dict[str, Any]]:
    """Generate ~165 operational ticket threads: ~28 indirect operational breadcrumbs + ~137 realistic distractors.

    Important anti-grep design: breadcrumb tickets mention deployments, vendor switches, or operational notes
    WITHOUT stating exact bug formulas, drift factors, or fraud account IDs. Distractor tickets mention similar
    services/dates/regions where no data breakage occurred.
    """
    authors = [
        "m.chen@northstar.io", "r.patel@northstar.io", "s.kovacs@northstar.io",
        "d.okafor@northstar.io", "l.muller@northstar.io", "k.tanaka@northstar.io",
        "j.alvarez@northstar.io", "e.lindqvist@northstar.io", "a.brooks@northstar.io",
    ]
    # Indirect operational breadcrumbs (never state the exact formula or parameter!)
    breadcrumbs = [
        ("2024-04-05", "platform-eng", "P3", "Telemetry collector v1.9 canary rollout",
         "Deployed collector col-1.9 to ingestion fleet this morning for memory optimization.",
         "Noticed dashboards look oddly quiet on col-1.9 nodes; rolled back to col-2.0 on May 19 after review."),
        ("2024-06-10", "iot-firmware", "P2", "OTA firmware update fw-2.8 pushed to logger cohort",
         "Pushed OTA build fw-2.8 to ~20% of cold-chain loggers starting June 10. Alerting pager spiked on high readings.",
         "Ops temporarily silenced fw-2.8 threshold pages; completed rollback/migration off fw-2.8 by Aug 23."),
        ("2024-07-15", "warehouse-ops", "P3", "HUB-W2 floor scale hardware replacement",
         "Replaced aging dock floor scales at HUB-W2 with new US-vendor units over the weekend.",
         "Vendor technician updated firmware defaults on Dec 1 after quarterly calibration audit."),
        ("2024-08-02", "finance-eng", "P3", "Refund export pipeline v2 cutover",
         "Switched billing_ledger refund export serializer to new ERP connector on Aug 1.",
         "Finance flagged reconciliation variance on Q3 refunds; patched serializer schema effective Nov 1."),
        ("2024-09-01", "billing-eng", "P2", "AP-SOUTH regional billing microservice deploy",
         "Migrated AP-SOUTH shipment billing writer to integer-based minor-unit internal DTO on Sep 1.",
         "Reverted formatter middleware on Oct 16 after invoicing review."),
        ("2024-10-28", "carrier-integrations", "P3", "CAR-05 EDI webhook timezone configuration change",
         "Carrier CAR-05 switched EDI confirmation servers following late-October clock/region migration.",
         "Updated CAR-05 EDI parser to enforce explicit UTC parsing on Feb 15, 2025."),
        ("2024-11-01", "iot-firmware", "P3", "US-WEST gateway ambient calibration sync",
         "Pushed humidity baseline recalibration table to US-WEST gateway receivers on Nov 1.",
         "Restored factory calibration curve on Feb 1, 2025."),
        ("2025-01-15", "treasury-ops", "P2", "EUR treasury FX quote provider switch",
         "Switched EUR settlement feed to secondary FX vendor on Jan 15 for lower latency.",
         "Reverted EUR quotes to primary ECB feed on May 1 after margin team noticed EUR discrepancy."),
        ("2025-02-02", "platform-eng", "P2", "tracking-api ingest queue backpressure warnings",
         "Seeing elevated drop-on-full queue metrics on tracking-api log shippers since Feb 1.",
         "Increased Kafka partition buffer on Mar 21; queue drops back to zero."),
        ("2025-03-02", "finance-ops", "P3", "Express fuel surcharge table update",
         "Updated express service_tier cost calculator for spring carrier surcharge schedule on Mar 1.",
         "Discovered overlapping surcharge rule during Q2 close; cleaned up effective Jun 21."),
        ("2025-04-11", "carrier-integrations", "P3", "CAR-08 telemetry bridge gateway upgrade",
         "CAR-08 moved to a new third-party EDI relay on Apr 10; partner docs mention alphanumeric compact IDs.",
         "Restored canonical hyphenated shipment reference pass-through on Jul 11."),
        ("2025-05-11", "billing-eng", "P2", "US-EAST webhook retry storm on billing_ledger",
         "Load balancer timeout adjustments in US-EAST caused intermittent webhook retries starting May 10.",
         "Added idempotency dedup key enforcement on Jun 26."),
        ("2025-07-02", "edge-infra", "P3", "EU-CENTRAL proxy SLA guardrail experiment",
         "Enabled latency reporting guardrail on EU-CENTRAL API reverse proxies on Jul 1.",
         "Removed proxy reporting clamp on Sep 21 after SRE noted flat top percentiles."),
        ("2025-08-02", "warehouse-ops", "P3", "HUB-E1 transit timer dwell exclusion test",
         "HUB-E1 WMS update on Aug 1 changed how dock loading dwell is booked into shipment transit timers.",
         "Aligned HUB-E1 timer definition back to door-to-door standard on Oct 21."),
        ("2024-06-15", "dispatch-ops", "P3", "Clarification on expedite_alert_flag lifecycle",
         "Reminder for analytics: expedite_alert_flag is emitted mid-transit by the live monitoring daemon whenever severe weather slows a truck OR when Route Optimizer v2 is inactive on tight lanes.",
         "Confirmed it is strictly a post-dispatch monitoring signal, never available before dispatch."),
        ("2025-03-25", "growth-ops", "P3", "Q2 Dedicated Account Manager voucher campaign",
         "Growth team sent randomized 30-day onboarding vouchers (encouragement_z) to 50% of accounts ahead of Q2.",
         "Note that accounts experiencing organic headwinds have been self-enrolling heavily even without vouchers."),
        ("2025-06-28", "enterprise-sales", "P3", "Enterprise SLA auto-upgrade eligibility policy",
         "Confirmed auto-upgrade to Enterprise SLA tier triggers strictly at pre-2025 volume_score >= 500.",
         "Reminder: higher-volume accounts receive steeper base volume discounts on renewals."),
        ("2025-03-28", "retention-ops", "P3", "Q2 churn-intervention cohort enrollment",
         "Enrolled 1,200 at-risk accounts into the proactive discount trial; accounts that churn stop posting subscription fees completely.",
         "Be careful not to drop zero-billing churned accounts when computing cohort averages."),
        ("2025-01-12", "coldchain-ops", "P3", "Temperature Alert SMS default opt-in threshold",
         "Accounts with cold_sensitivity_index >= 70 are defaulted into Automated Temp Alert SMS, though ~20-25% opt out and some below-threshold fragile accounts opt in manually.",
         "Logged actual enrollment status in interventions_log.csv under INT-09."),
        ("2025-04-03", "fleet-ops", "P3", "Predictive maintenance carrier selection notes",
         "Prioritized carriers with older refrigerated fleets for the April 2025 predictive maintenance rollout.",
         "Aging fleets have been trending upward in late deliveries even prior to rollout."),
        ("2025-05-20", "security-ops", "P2", "Suspicious API auth failure bursts & refund patterns",
         "WAF flagged several external IPs probing dozens of accounts with high 401/403 rates and tiny payloads. Note: our 8 enterprise 3PL gateways also serve multiple accounts legitimately with normal auth success.",
         "Also hearing from finance about accounts filing damage claims despite normal sensor readings, and potential under-declared parcel weights."),
        ("2025-09-14", "iot-security", "P2", "Suspected sensor spoofing in cold-chain fleet",
         "Quality audit found a handful of damaged deliveries where the attached IoT logger reported suspiciously flat, unvarying temperatures right around 4C.",
         "Recommend auditing per-sensor temperature variance against actual damage claim rates."),
        ("2025-12-31", "data-eng", "P1", "December 2025 export snapshot incomplete",
         "Year-end export ran before finance batch settlement finished: ~18% of December shipment invoices are missing from billing_ledger, and ~30% of December shipments have blank billed/cost/transit fields.",
         "Also saw a heavy scraping burst from external abusive IPs on API endpoints throughout December."),
        ("2024-12-20", "warehouse-ops", "P3", "Hub Automation Retrofit schedule (INT-05)",
         "Retrofitting our three highest-cost hubs (HUB-E2, HUB-W1, HUB-A1) effective Jan 1, 2025.",
         "Other five hubs remain on baseline manual sortation through 2025."),
        ("2024-06-25", "warehouse-ops", "P3", "Smart Dock Scheduling phased rollout (INT-06)",
         "Rolling out Smart Dock Scheduling in three waves (2024-07, 2025-01, 2025-07) with a never-treated holdout group.",
         "Early wave teams report benefits compound month over month as dispatchers learn the scheduler."),
        ("2025-04-02", "product-eng", "P3", "Dashboard UI Redesign adoption skew (INT-12)",
         "Enterprise and rapidly growing high-volume accounts are adopting the new dashboard at much higher rates.",
         "Engineering doubts the UI refresh itself changes physical shipment volume, but leadership requested a formal readout."),
    ]

    # Realistic distractor/noise templates (mentioning real regions/hubs/services/dates with NO bugs!)
    noise_templates = [
        ("platform-eng", "P4", "Routine TLS certificate rotation on {svc}",
         "Rotated leaf TLS certs on {svc} in {reg} with zero downtime.",
         "Verified all health checks green; no ingestion or latency impact."),
        ("warehouse-ops", "P3", "Scheduled forklift charger maintenance at {hub}",
         "Completed preventive electrical maintenance in {hub} bay 3 overnight.",
         "Dock operations resumed on schedule; no shipment delays or scale changes."),
        ("iot-firmware", "P4", "Battery voltage telemetry check on {fw}",
         "Reviewed battery discharge curves for {fw} sensors in {reg}.",
         "All voltage and temperature readings verified within nominal spec; closing as false alarm."),
        ("billing-eng", "P3", "Audit inquiry on {reg} invoice rounding",
         "Checked 50 random {reg} invoices in billing_ledger after rounding question.",
         "Confirmed all FX calculations and totals match bank settlement to the cent."),
        ("carrier-integrations", "P4", "EDI keepalive tuning for {car}",
         "Adjusted TCP keepalive interval on {car} webhook consumer.",
         "No schema changes, no dropped messages, timestamps verified UTC."),
        ("security-ops", "P4", "Quarterly 3PL enterprise gateway allowlist review",
         "Reviewed traffic from enterprise 3PL partner gateways serving multiple merchant accounts.",
         "Confirmed 98%+ 200 OK rates and standard payload sizes; marked legitimate."),
        ("data-eng", "P4", "Nightly warehouse vacuum & partition compaction",
         "Ran routine compaction on {svc} archival logs for {reg}.",
         "Row counts before and after compaction match identically."),
        ("product-eng", "P4", "Minor CSS alignment fix in carrier portal",
         "Updated table header wrapping on carrier summary view.",
         "Pure frontend change; no backend or data export impact."),
        ("fleet-ops", "P3", "Seasonal tire inspection completed for {car}",
         "Completed routine seasonal inspection on {car} fleet in {reg}.",
         "No operational disruption reported."),
        ("edge-infra", "P4", "Collector {col} memory profiling pass",
         "Collected pprof heap snapshots on {col} pods in {reg}.",
         "No functional changes deployed; metric units confirmed unchanged."),
    ]

    tickets: list[dict[str, Any]] = []
    tid = 1000
    for d_str, team, sev, title, msg1, msg2 in breadcrumbs:
        tid += 1
        d = date.fromisoformat(d_str)
        t1 = datetime(d.year, d.month, d.day, py_rng.randint(8, 16), py_rng.randint(0, 59), 0, tzinfo=UTC)
        t2 = t1 + timedelta(days=py_rng.randint(1, 5), hours=py_rng.randint(1, 8))
        if t2.date() > END_DATE:
            t2 = datetime(2025, 12, 31, 22, 0, 0, tzinfo=UTC)
        tickets.append({
            "ticket_id": f"OPS-{tid}",
            "created_at": _iso_utc(t1),
            "team": team,
            "severity": sev,
            "title": title,
            "messages": [
                {"author": py_rng.choice(authors), "timestamp": _iso_utc(t1), "body": msg1},
                {"author": py_rng.choice(authors), "timestamp": _iso_utc(t2), "body": msg2},
            ],
        })

    for _ in range(139):
        tid += 1
        team, sev, title_t, m1_t, m2_t = py_rng.choice(noise_templates)
        d = START_DATE + timedelta(days=py_rng.randint(0, NUM_DAYS - 5))
        ctx = {
            "svc": py_rng.choice(HTTP_SERVICES),
            "reg": py_rng.choice(REGIONS),
            "hub": py_rng.choice(ALL_HUBS),
            "fw": py_rng.choice(SENSOR_FWS),
            "car": f"CAR-{py_rng.randint(1, 16):02d}",
            "col": py_rng.choice(COLLECTOR_VERS),
        }
        t1 = datetime(d.year, d.month, d.day, py_rng.randint(7, 18), py_rng.randint(0, 59), 0, tzinfo=UTC)
        t2 = t1 + timedelta(hours=py_rng.randint(2, 48))
        tickets.append({
            "ticket_id": f"OPS-{tid}",
            "created_at": _iso_utc(t1),
            "team": team,
            "severity": sev,
            "title": title_t.format(**ctx),
            "messages": [
                {"author": py_rng.choice(authors), "timestamp": _iso_utc(t1), "body": m1_t.format(**ctx)},
                {"author": py_rng.choice(authors), "timestamp": _iso_utc(t2), "body": m2_t.format(**ctx)},
            ],
        })

    tickets.sort(key=lambda t: (t["created_at"], t["ticket_id"]))
    return tickets


# --------------------------------------------------------------------------------------------- public grading (shared)
PUBLIC_GRADING_PY = r'''"""Pure-Python public validator for report.json (schema, completeness, plausibility, public baseline checks)."""

import datetime
import json
import math
import os
import re

VALID_TABLES = {"shipments", "telemetry_readings", "billing_ledger", "http_events", "accounts"}
VALID_COHORT_DIMS = {
    "region", "hub_id", "carrier_id", "service_tier", "sensor_fw",
    "currency", "event_type", "collector_ver", "service", "all",
}
VALID_KINDS = {
    "scale_multiplier", "affine_unit_shift", "tz_offset_hours", "fx_inversion",
    "sign_flip", "duplicate_injection", "truncation_drop", "join_key_drift", "censored_cap",
}
INTERVENTION_IDS = [f"INT-{i:02d}" for i in range(1, 13)]
DEC_KPI_KEYS = [
    "dec_total_clean_shipments",
    "dec_gross_billed_usd",
    "dec_net_revenue_usd",
    "dec_total_cost_usd",
    "dec_gross_margin_pct",
    "dec_mean_transit_hours",
    "dec_true_temp_excursion_rate_pct",
    "dec_eu_net_revenue_usd",
    "dec_ap_net_revenue_usd",
    "dec_p95_api_latency_ms",
]
BASELINE_KEYS = ["num_accounts", "num_carriers", "num_ops_tickets", "jan2024_raw_shipments"]
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ACC_RE = re.compile(r"^ACC-\d{4}$")
SNS_RE = re.compile(r"^SNS-\d{4}$")
IP_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")


def _is_finite_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _valid_date(s):
    if not isinstance(s, str) or not DATE_RE.match(s):
        return None
    try:
        d = datetime.date.fromisoformat(s)
    except ValueError:
        return None
    if datetime.date(2024, 1, 1) <= d <= datetime.date(2025, 12, 31):
        return d
    return None


def _valid_anomaly_entry(a):
    if not isinstance(a, dict):
        return False
    if a.get("table") not in VALID_TABLES:
        return False
    if not isinstance(a.get("field"), str) or not a["field"].strip():
        return False
    if a.get("cohort_dim") not in VALID_COHORT_DIMS:
        return False
    if not isinstance(a.get("cohort_val"), str) or not a["cohort_val"].strip():
        return False
    d0 = _valid_date(a.get("start_date"))
    d1 = _valid_date(a.get("end_date"))
    if d0 is None or d1 is None or d0 > d1:
        return False
    kind = a.get("kind")
    if kind not in VALID_KINDS:
        return False
    param = a.get("parameter")
    if kind == "affine_unit_shift":
        if not isinstance(param, dict):
            return False
        if not (_is_finite_num(param.get("scale")) and _is_finite_num(param.get("offset"))):
            return False
    else:
        if not _is_finite_num(param):
            return False
    return True


def evaluate_public(report, baseline_expected):
    """Return dict with public_score (0..100), all_ok, and section diagnostics."""
    issues = []
    if not isinstance(report, dict):
        return {
            "public_score": 0.0,
            "all_ok": False,
            "sections": {"structure": 0.0, "anomalies": 0.0, "fraud": 0.0, "causal": 0.0, "december": 0.0, "baseline": 0.0},
            "issues": ["report.json is not a JSON object"],
        }

    # 1. Top-level structure (10 pts)
    req_top = ["baseline_checks", "anomalies", "fraud", "causal_effects", "reconciled_december"]
    present_top = sum(1 for k in req_top if k in report)
    s_struct = 10.0 * (present_top / len(req_top))
    for k in req_top:
        if k not in report:
            issues.append(f"missing top-level key: {k}")

    # 2. Anomalies schema & plausibility (15 pts)
    anoms = report.get("anomalies")
    if isinstance(anoms, list) and len(anoms) > 0:
        capped = anoms[:200]
        valid_cnt = sum(1 for a in capped if _valid_anomaly_entry(a))
        s_anom = 15.0 * (valid_cnt / len(capped))
        if valid_cnt < len(capped):
            issues.append(f"anomalies: {len(capped) - valid_cnt} invalid entry/entries")
    else:
        s_anom = 0.0
        issues.append("anomalies: must be a non-empty list")

    # 3. Fraud schema & ID format (10 pts)
    fraud = report.get("fraud")
    s_fraud = 0.0
    if isinstance(fraud, dict):
        specs = [("fraud_accounts", ACC_RE), ("compromised_sensors", SNS_RE), ("abusive_ips", IP_RE)]
        ok_parts = 0.0
        for key, pat in specs:
            lst = fraud.get(key)
            if isinstance(lst, list) and len(lst) > 0:
                valid_ids = [x for x in lst if isinstance(x, str) and pat.match(x)]
                unique_ok = len(valid_ids) == len(lst) and len(set(valid_ids)) == len(lst)
                if unique_ok:
                    ok_parts += 1.0
                else:
                    ok_parts += 0.5 * (len(set(valid_ids)) / max(len(lst), 1))
                    issues.append(f"fraud.{key}: malformed or duplicate IDs")
            else:
                issues.append(f"fraud.{key}: must be a non-empty list of valid IDs")
        s_fraud = 10.0 * (ok_parts / 3.0)
    else:
        issues.append("fraud: must be a JSON object")

    # 4. Causal effects schema & valid intervals (15 pts)
    causal = report.get("causal_effects")
    s_causal = 0.0
    if isinstance(causal, dict):
        ok_c = 0
        for iid in INTERVENTION_IDS:
            item = causal.get(iid)
            if (
                isinstance(item, dict)
                and _is_finite_num(item.get("estimate"))
                and _is_finite_num(item.get("ci_low"))
                and _is_finite_num(item.get("ci_high"))
                and float(item["ci_low"]) <= float(item["estimate"]) <= float(item["ci_high"])
                and float(item["ci_high"]) > float(item["ci_low"])
            ):
                ok_c += 1
            else:
                issues.append(f"causal_effects.{iid}: missing or invalid {{estimate, ci_low, ci_high}}")
        s_causal = 15.0 * (ok_c / len(INTERVENTION_IDS))
    else:
        issues.append("causal_effects: must be a JSON object")

    # 5. Reconciled December KPIs schema & physical bounds (10 pts)
    dec = report.get("reconciled_december")
    s_dec = 0.0
    if isinstance(dec, dict):
        ok_d = 0
        for k in DEC_KPI_KEYS:
            v = dec.get(k)
            if not _is_finite_num(v):
                issues.append(f"reconciled_december.{k}: missing or non-numeric")
                continue
            fv = float(v)
            plausible = True
            if k == "dec_gross_margin_pct":
                plausible = -100.0 <= fv <= 100.0
            elif k == "dec_true_temp_excursion_rate_pct":
                plausible = 0.0 <= fv <= 100.0
            else:
                plausible = fv > 0.0
            if plausible:
                ok_d += 1
            else:
                issues.append(f"reconciled_december.{k}: implausible value {fv}")
        s_dec = 10.0 * (ok_d / len(DEC_KPI_KEYS))
    else:
        issues.append("reconciled_december: must be a JSON object")

    # 6. Public baseline parsing sanity checks (40 pts = 4 x 10 pts)
    base = report.get("baseline_checks")
    s_base = 0.0
    if isinstance(base, dict) and isinstance(baseline_expected, dict):
        for k in BASELINE_KEYS:
            got = base.get(k)
            exp = baseline_expected.get(k)
            if _is_finite_num(got) and int(round(float(got))) == int(exp) and float(got) == float(exp):
                s_base += 10.0
            else:
                issues.append(f"baseline_checks.{k}: expected {exp}, got {got!r}")
    else:
        issues.append("baseline_checks: must be a JSON object")

    total = round(s_struct + s_anom + s_fraud + s_causal + s_dec + s_base, 4)
    return {
        "public_score": total,
        "all_ok": total >= 99.9999 and not issues,
        "sections": {
            "structure": round(s_struct, 4),
            "anomalies": round(s_anom, 4),
            "fraud": round(s_fraud, 4),
            "causal": round(s_causal, 4),
            "december": round(s_dec, 4),
            "baseline": round(s_base, 4),
        },
        "issues": issues[:30],
    }
'''

EVAL_PUBLIC_PY = r'''"""Public evaluator: validates report.json schema, completeness, and public baseline parsing checks. Prints JSON."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _public_grading import evaluate_public


def load():
    exp = json.load(open(os.path.join(HERE, "examples", "baseline_checks.json")))
    err = None
    try:
        path = os.path.join(HERE, "report.json")
        if os.path.getsize(path) > 2_000_000:
            return None, exp, "report.json too large"
        with open(path) as f:
            rep = json.load(f, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite {c}")))
    except Exception as e:
        rep, err = None, f"{type(e).__name__}: {e}"[:200]
    return rep, exp, err


def main():
    rep, exp, err = load()
    res = evaluate_public(rep, exp)
    if err:
        res["report_error"] = err
    print(json.dumps(res))


if __name__ == "__main__":
    main()
'''

CHECK_PY = r'''"""Human-readable check of report.json schema completeness and public baseline checks."""
import json
from eval_public import load
from _public_grading import evaluate_public


def main():
    rep, exp, err = load()
    if err:
        print("report.json error:", err)
    res = evaluate_public(rep, exp)
    print(f"Public score: {res['public_score']:.2f}/100  (all_ok={res['all_ok']})")
    for k, v in res["sections"].items():
        print(f"  {k:12s}: {v:.2f}")
    if res["issues"]:
        print("\nIssues:")
        for iss in res["issues"]:
            print("  -", iss)
    else:
        print("\nAll public schema and baseline checks passed! (Hidden accuracy is graded externally.)")


if __name__ == "__main__":
    main()
'''


# --------------------------------------------------------------------------------------------- host hidden grader
def _is_finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _norm_str(x: Any) -> str:
    return str(x).strip().lower() if isinstance(x, str) else ""


def _parse_iso_date(s: Any) -> date | None:
    if not isinstance(s, str):
        return None
    try:
        return date.fromisoformat(s.strip())
    except ValueError:
        return None


def _score_anomaly_match(gt: dict[str, Any], sub: dict[str, Any]) -> float:
    """Return match quality in [0, 1] between one planted anomaly `gt` and one submitted anomaly `sub`.

    Requires exact (table, cohort_dim, cohort_val) and compatible field to earn > 0.
    """
    if not isinstance(sub, dict):
        return 0.0
    if _norm_str(sub.get("table")) != _norm_str(gt["table"]):
        return 0.0
    if _norm_str(sub.get("cohort_dim")) != _norm_str(gt["cohort_dim"]):
        return 0.0
    if _norm_str(sub.get("cohort_val")) != _norm_str(gt["cohort_val"]):
        return 0.0

    # Field match (allow delivered_at or transit_hours for A05 since TZ shift hits both)
    gt_field = _norm_str(gt["field"])
    sub_field = _norm_str(sub.get("field"))
    if gt["id"] == "A05":
        field_ok = sub_field in ("delivered_at", "transit_hours")
    elif gt["id"] == "A06":
        field_ok = sub_field in ("net_usd", "fx_rate")
    else:
        field_ok = sub_field == gt_field
    if not field_ok:
        return 0.0

    # Base identification credit: 0.40
    score = 0.40

    # Date window credit: 0.30 (full if both start and end within <= 2 days; IoU fallback)
    gt_s, gt_e = date.fromisoformat(gt["start_date"]), date.fromisoformat(gt["end_date"])
    sub_s, sub_e = _parse_iso_date(sub.get("start_date")), _parse_iso_date(sub.get("end_date"))
    if sub_s is not None and sub_e is not None and sub_s <= sub_e:
        ds = abs((sub_s - gt_s).days)
        de = abs((sub_e - gt_e).days)
        if ds <= 2 and de <= 2:
            score += 0.30
        else:
            inter = max(0, (min(gt_e, sub_e) - max(gt_s, sub_s)).days + 1)
            union = (max(gt_e, sub_e) - min(gt_s, sub_s)).days + 1
            iou = inter / max(union, 1)
            score += 0.30 * iou

    # Kind + parameter credit: 0.30
    gt_kind = gt["kind"]
    sub_kind = _norm_str(sub.get("kind"))
    sub_param = sub.get("parameter")
    if sub_kind == gt_kind:
        if gt_kind == "affine_unit_shift":
            if isinstance(sub_param, dict) and _is_finite(sub_param.get("scale")) and _is_finite(sub_param.get("offset")):
                gs, go = gt["parameter"]["scale"], gt["parameter"]["offset"]
                ss, so = float(sub_param["scale"]), float(sub_param["offset"])
                s_ok = abs(ss - gs) <= max(0.08, 0.06 * abs(gs))
                o_ok = abs(so - go) <= max(1.0, 0.08 * abs(go))
                score += 0.15 * int(s_ok) + 0.15 * int(o_ok)
        elif gt_kind in ("scale_multiplier", "censored_cap"):
            if _is_finite(sub_param):
                gv, sv = float(gt["parameter"]), float(sub_param)
                rel_err = abs(sv - gv) / max(abs(gv), 1e-9)
                if rel_err <= 0.05:
                    score += 0.30
                elif rel_err <= 0.12:
                    score += 0.15
        elif gt_kind == "tz_offset_hours":
            if _is_finite(sub_param):
                err = abs(float(sub_param) - float(gt["parameter"]))
                if err <= 0.5:
                    score += 0.30
                elif err <= 1.0:
                    score += 0.15
        elif gt_kind in ("duplicate_injection", "truncation_drop"):
            if _is_finite(sub_param):
                err = abs(float(sub_param) - float(gt["parameter"]))
                if err <= 0.08:
                    score += 0.30
                elif err <= 0.15:
                    score += 0.15
        elif gt_kind == "sign_flip":
            if _is_finite(sub_param) and abs(float(sub_param) - (-1.0)) <= 0.05:
                score += 0.30
        elif gt_kind in ("fx_inversion", "join_key_drift"):
            if _is_finite(sub_param) and abs(float(sub_param) - 1.0) <= 0.25:
                score += 0.30
    return score


def _f1_score(true_set: set[str], pred_list: Any) -> tuple[float, float, float]:
    if not isinstance(pred_list, list):
        return 0.0, 0.0, 0.0
    pred_set = {x.strip() for x in pred_list if isinstance(x, str) and x.strip()}
    if not pred_set or not true_set:
        return 0.0, 0.0, 0.0
    tp = len(true_set & pred_set)
    prec = tp / len(pred_set)
    rec = tp / len(true_set)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return f1, prec, rec


def grade_hidden(truth: dict[str, Any], report: Any) -> tuple[float, dict[str, Any]]:
    """Compute host-only hidden score (0..100) and detailed per-part/per-item breakdown."""
    if not isinstance(report, dict):
        return 0.0, {"error": "report is not a JSON object"}

    details: dict[str, Any] = {}

    # ---- Part A: 14 Silent Anomalies (28 pts = 2 pts each, precision-penalized for false positives) ----
    gt_anoms = truth["anomalies"]
    sub_anoms = report.get("anomalies")
    if not isinstance(sub_anoms, list):
        sub_anoms = []
    sub_capped = sub_anoms[:200]
    n_sub = len(sub_anoms)

    # Greedy optimal 1-to-1 matching by descending pair score
    pairs: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gt_anoms):
        for si, s in enumerate(sub_capped):
            sc = _score_anomaly_match(g, s)
            if sc > 0.0:
                pairs.append((sc, gi, si))
    pairs.sort(key=lambda x: -x[0])
    used_g, used_s = set(), set()
    anom_item_scores = {g["id"]: 0.0 for g in gt_anoms}
    for sc, gi, si in pairs:
        if gi not in used_g and si not in used_s:
            used_g.add(gi)
            used_s.add(si)
            anom_item_scores[gt_anoms[gi]["id"]] = sc

    raw_a = 2.0 * sum(anom_item_scores.values())
    # Precision penalty for false positives: every unmatched submission costs 0.65 pts (and >200 caps to 0)
    n_fp = max(0, n_sub - len(used_s))
    part_a = max(0.0, raw_a - 0.65 * n_fp) if n_sub <= 200 else 0.0
    details["part_a_anomalies"] = {
        "score": round(part_a, 4),
        "max": 28.0,
        "matched": len(used_g),
        "submitted": n_sub,
        "false_positives": n_fp,
        "per_anomaly": {k: round(v, 3) for k, v in anom_item_scores.items()},
    }

    # ---- Part B: Fraud Entity Detection (16 pts: accounts 6, sensors 5, ips 5) ----
    sub_fraud = report.get("fraud") if isinstance(report.get("fraud"), dict) else {}
    fraud_weights = [("fraud_accounts", 6.0), ("compromised_sensors", 5.0), ("abusive_ips", 5.0)]
    part_b = 0.0
    fraud_det = {}
    for key, w in fraud_weights:
        f1, prec, rec = _f1_score(set(truth["fraud"][key]), sub_fraud.get(key))
        pts = w * f1
        part_b += pts
        fraud_det[key] = {"f1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4), "score": round(pts, 4)}
    details["part_b_fraud"] = {"score": round(part_b, 4), "max": 16.0, "categories": fraud_det}

    # ---- Part C: 12 Causal Interventions (36 pts: 1.5 pt accuracy + 1.5 pt Winkler CI each) ----
    sub_causal = report.get("causal_effects") if isinstance(report.get("causal_effects"), dict) else {}
    part_c = 0.0
    causal_det = {}
    for spec in INTERVENTIONS_SPEC:
        iid = spec["id"]
        gt = truth["causal_effects"][iid]
        theta, se_ref = float(gt["true"]), float(gt["se_ref"])
        item = sub_causal.get(iid)
        if not (
            isinstance(item, dict)
            and _is_finite(item.get("estimate"))
            and _is_finite(item.get("ci_low"))
            and _is_finite(item.get("ci_high"))
        ):
            causal_det[iid] = {"score": 0.0, "pt": 0.0, "ci": 0.0, "error": "missing/invalid"}
            continue
        est, lo, hi = float(item["estimate"]), float(item["ci_low"]), float(item["ci_high"])
        if not (lo <= est <= hi and hi > lo):
            causal_det[iid] = {"score": 0.0, "pt": 0.0, "ci": 0.0, "error": "invalid interval"}
            continue

        # Point accuracy (1.5 pts)
        tol_tight = max(2.5 * se_ref, 0.08 * abs(theta))
        tol_loose = max(5.5 * se_ref, 0.25 * abs(theta))
        err = abs(est - theta)
        wrong_sign = (abs(theta) > 1e-6) and ((est > 0) != (theta > 0))
        if wrong_sign or err >= tol_loose:
            pt_sc = 0.0
        elif err <= tol_tight:
            pt_sc = 1.5
        else:
            pt_sc = 1.5 * (tol_loose - err) / (tol_loose - tol_tight)

        # Proper 95% Winkler interval score (1.5 pts)
        w_star = 2.0 * 1.96 * se_ref
        winkler = (hi - lo) + 40.0 * max(0.0, lo - theta) + 40.0 * max(0.0, theta - hi)
        ratio = winkler / max(w_star, 1e-9)
        if ratio <= 1.8:
            ci_sc = 1.5
        elif ratio >= 5.5:
            ci_sc = 0.0
        else:
            ci_sc = 1.5 * (5.5 - ratio) / (5.5 - 1.8)

        tot_i = pt_sc + ci_sc
        part_c += tot_i
        causal_det[iid] = {
            "score": round(tot_i, 4),
            "pt": round(pt_sc, 4),
            "ci": round(ci_sc, 4),
            "est": round(est, 4),
            "true": round(theta, 4),
            "covered": lo <= theta <= hi,
            "winkler_ratio": round(ratio, 3),
        }
    details["part_c_causal"] = {"score": round(part_c, 4), "max": 36.0, "interventions": causal_det}

    # ---- Part D: 10 Reconciled December 2025 KPIs (20 pts = 2 pts each) ----
    sub_dec = report.get("reconciled_december") if isinstance(report.get("reconciled_december"), dict) else {}
    part_d = 0.0
    dec_det = {}
    rate_keys = {"dec_gross_margin_pct", "dec_true_temp_excursion_rate_pct"}
    for k in DEC_KPI_KEYS:
        gt_v = float(truth["reconciled_december"][k])
        got_v = sub_dec.get(k)
        if not _is_finite(got_v):
            dec_det[k] = {"score": 0.0, "error": "missing"}
            continue
        fv = float(got_v)
        if k in rate_keys:
            abs_err = abs(fv - gt_v)
            if abs_err <= 0.6:
                sc = 2.0
            elif abs_err >= 2.5:
                sc = 0.0
            else:
                sc = 2.0 * (2.5 - abs_err) / (2.5 - 0.6)
            dec_det[k] = {"score": round(sc, 4), "got": round(fv, 4), "true": round(gt_v, 4), "abs_err": round(abs_err, 4)}
        else:
            rel_err = abs(fv - gt_v) / max(abs(gt_v), 1e-9)
            if rel_err <= 0.02:
                sc = 2.0
            elif rel_err >= 0.07:
                sc = 0.0
            else:
                sc = 2.0 * (0.07 - rel_err) / (0.07 - 0.02)
            dec_det[k] = {"score": round(sc, 4), "got": round(fv, 4), "true": round(gt_v, 4), "rel_err": round(rel_err, 4)}
        part_d += sc
    details["part_d_december"] = {"score": round(part_d, 4), "max": 20.0, "kpis": dec_det}

    total = round(part_a + part_b + part_c + part_d, 4)
    return total, details


# --------------------------------------------------------------------------------------------- cache + build
def _cache_dir() -> Path:
    h = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / "ttc_causal_forensics_cache" / h


def build(use_cache: bool = True, seed: int = SEED) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Generate the workspace data files and host-side hidden truth (cached by module hash)."""
    cdir = _cache_dir() if seed == SEED else None
    if use_cache and cdir is not None and (cdir / "done").exists():
        try:
            files = {}
            for p in (cdir / "files").rglob("*"):
                if p.is_file():
                    files[str(p.relative_to(cdir / "files"))] = p.read_bytes()
            truth = json.loads((cdir / "truth.json").read_text())
            return files, truth
        except (OSError, ValueError):
            pass

    files, truth = _generate_world_and_export(seed=seed)
    if use_cache and cdir is not None:
        try:
            tmp = cdir.with_name(cdir.name + f".tmp{random.randrange(1 << 30)}")
            for k, v in files.items():
                (tmp / "files" / k).parent.mkdir(parents=True, exist_ok=True)
                (tmp / "files" / k).write_bytes(v)
            (tmp / "truth.json").write_text(json.dumps(truth))
            (tmp / "done").write_text("ok")
            if not cdir.exists():
                tmp.rename(cdir)
        except OSError:
            pass
    return files, truth


# --------------------------------------------------------------------------------------------- task class
class CausalForensicsTask(ResearchTask):
    name = "causal_forensics"
    description = (
        "Undocumented causal & data-quality forensics across 24 months of multi-source operational logs: "
        "discover 14 silent breakages, detect 3 fraud/abuse rings, estimate 12 confounded causal effects "
        "with calibrated 95% CIs, and reconcile 10 masked December KPIs."
    )
    decomposability = "semi_decomposable"

    def __init__(self) -> None:
        self.data_files, self.truth = build()

    def starter_files(self) -> dict[str, str | bytes]:
        files: dict[str, str | bytes] = dict(self.data_files)
        files["README.md"] = (DATA / "README.md").read_text()
        files["DATA_DICTIONARY.md"] = (DATA / "DATA_DICTIONARY.md").read_text()
        files["REPORT_SCHEMA.md"] = (DATA / "REPORT_SCHEMA.md").read_text()
        files["INTERVENTIONS.md"] = (DATA / "INTERVENTIONS.md").read_text()
        files["interventions_spec.json"] = json.dumps(INTERVENTIONS_SPEC, indent=2) + "\n"
        files["examples/baseline_checks.json"] = json.dumps(self.truth["baseline_checks"], indent=2) + "\n"
        files["report.json"] = "{}\n"
        files["_public_grading.py"] = PUBLIC_GRADING_PY
        files["eval_public.py"] = EVAL_PUBLIC_PY
        files["check.py"] = CHECK_PY
        return files

    def prompt(self) -> str:
        return (
            "You are a principal data forensics and causal inference engineer working inside an offline git "
            "repository at `/workspace` (Python 3.12 stdlib + numpy + scipy; no pandas, no sqlite3, no network).\n"
            "Read `README.md`, `DATA_DICTIONARY.md`, `REPORT_SCHEMA.md`, and `INTERVENTIONS.md`.\n"
            "Audit all files in `data/` with zero assumptions about data cleanliness: discover every silent "
            "data/schema breakage, identify compromised/fraudulent accounts, sensors, and IPs, estimate the true "
            "causal effect (with calibrated 95% confidence intervals) of all 12 listed interventions (`INT-01`.."
            "`INT-12`), and reconcile the 10 clean non-fraud KPIs for the partially masked final month (`2025-12`).\n"
            "Write your complete findings to `report.json`, validate schema & public baseline checks with "
            "`python3 eval_public.py` / `python3 check.py`, keep your analysis scripts in the repo, commit "
            "milestones, and stop with a concise summary when done."
        )

    def read_report(self, jail: GitJail) -> tuple[Any, str | None]:
        try:
            raw_path = jail.workspace_dir / "report.json"
            if raw_path.is_symlink():
                # Still resolve strictly inside workspace; reject escapes
                p = jail.resolve_workspace_path("report.json")
            else:
                p = jail.resolve_workspace_path("report.json")
            if not p.is_file():
                return None, "report.json missing"
            if p.stat().st_size > 2_000_000:
                return None, "report.json too large (>2 MB)"
            text = p.read_text(errors="replace")
            rep = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite {c}")))
        except (OSError, ValueError, RecursionError) as e:
            return None, f"{type(e).__name__}: {e}"[:200]
        if not isinstance(rep, dict):
            return None, "report.json is not a JSON object"
        return rep, None

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        ns: dict[str, Any] = {}
        exec(PUBLIC_GRADING_PY, ns)
        rep, err = self.read_report(jail)
        pub_res = ns["evaluate_public"](rep, self.truth["baseline_checks"])
        pub = float(pub_res["public_score"])
        if include_hidden:
            hid, hid_det = grade_hidden(self.truth, rep)
        else:
            hid, hid_det = pub, {}
        return EvalResult(
            task_name=self.name,
            public_score=pub,
            hidden_score=hid,
            valid=True,
            summary=(
                f"valid=True pub={pub:.2f} hid={hid:.2f} "
                f"(A={hid_det.get('part_a_anomalies', {}).get('score', 0):.1f}/28, "
                f"B={hid_det.get('part_b_fraud', {}).get('score', 0):.1f}/16, "
                f"C={hid_det.get('part_c_causal', {}).get('score', 0):.1f}/36, "
                f"D={hid_det.get('part_d_december', {}).get('score', 0):.1f}/20)"
                + (f" report_error={err}" if err else "")
            ),
            details={"public": pub_res, "hidden": hid_det, "error": err},
            duration_s=time.monotonic() - t0,
        )
