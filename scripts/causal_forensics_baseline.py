"""Naive ~15-minute baseline solver for causal_forensics (catches loud anomalies, runs naive stats/sums)."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    meat = (X * (resid[:, None] ** 2)).T @ X
    cov = (n / max(n - k, 1)) * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    return beta, se


def _diff_ci(y1: np.ndarray, y0: np.ndarray) -> dict[str, float]:
    est = float(np.mean(y1) - np.mean(y0))
    se = float(math.sqrt(np.var(y1, ddof=1) / max(len(y1), 1) + np.var(y0, ddof=1) / max(len(y0), 1)))
    return {"estimate": round(est, 4), "ci_low": round(est - 1.96 * se, 4), "ci_high": round(est + 1.96 * se, 4)}


def solve_naive(workspace_dir: Path) -> dict[str, Any]:
    data = workspace_dir / "data"

    accounts: dict[str, dict[str, Any]] = {}
    with open(data / "accounts.csv") as f:
        for r in csv.DictReader(f):
            accounts[r["account_id"]] = r
    carriers = list(csv.DictReader(open(data / "carriers.csv")))
    num_tickets = sum(1 for _ in open(data / "ops_tickets.jsonl"))

    shipments: list[dict[str, Any]] = []
    jan2024 = 0
    with open(data / "shipments.csv") as f:
        for r in csv.DictReader(f):
            if r["created_at"].startswith("2024-01"):
                jan2024 += 1
            r["c_date"] = r["created_at"][:10]
            r["month_idx"] = (int(r["c_date"][:4]) - 2024) * 12 + (int(r["c_date"][5:7]) - 1)
            r["billed_usd"] = float(r["billed_usd"]) if r["billed_usd"] != "" else None
            r["cost_usd"] = float(r["cost_usd"]) if r["cost_usd"] != "" else None
            r["transit_hours"] = float(r["transit_hours"]) if r["transit_hours"] != "" else None
            r["promised_hours"] = float(r["promised_hours"])
            r["spoilage_loss_usd"] = float(r["spoilage_loss_usd"])
            r["dock_wait_min"] = float(r["dock_wait_min"])
            r["weight_kg"] = float(r["weight_kg"])
            r["distance_km"] = float(r["distance_km"])
            r["damaged_flag"] = int(r["damaged_flag"])
            r["expedite_alert_flag"] = int(r["expedite_alert_flag"])
            r["cold_pack_flag"] = int(r["cold_pack_flag"])
            r["route_opt_flag"] = int(r["route_opt_flag"])
            r["air_reroute_flag"] = int(r["air_reroute_flag"])
            shipments.append(r)

    # Load telemetry (naive exact join — misses CAR-08 join key drift)
    tel_temp_by_fw: dict[str, list[tuple[str, float]]] = defaultdict(list)
    sensor_max_t: dict[str, list[float]] = defaultdict(list)
    acc_seq2_t: dict[str, list[float]] = defaultdict(list)
    ship_by_id = {s["shipment_id"]: s for s in shipments}
    dec_tel_exc = []
    with open(data / "telemetry_readings.csv") as f:
        for r in csv.DictReader(f):
            t = float(r["temp_c"])
            d = r["recorded_at"][:10]
            tel_temp_by_fw[r["sensor_fw"]].append((d, t))
            sensor_max_t[r["sensor_id"]].append(t)
            if r["packet_seq"] == "2" and r["shipment_id"] in ship_by_id:
                s = ship_by_id[r["shipment_id"]]
                if d <= "2025-11-30":
                    acc_seq2_t[s["account_id"]].append(t)
                elif d.startswith("2025-12"):
                    dec_tel_exc.append(1.0 if t > 8.0 else 0.0)

    # Load billing (naive raw sums — misses EUR FX inversion, US-EAST duplicates, refund sign flip!)
    billing = [json.loads(line) for line in open(data / "billing_ledger.jsonl")]

    # Load HTTP events (naive — misses col-1.9 only after seeing huge drop, misses EU censoring & tracking drop)
    http_events = []
    ip_accs: dict[str, set[str]] = defaultdict(set)
    col_low_dates: dict[str, list[str]] = defaultdict(list)
    with open(data / "http_events.log") as f:
        for line in f:
            ev = dict(kv.split("=", 1) for kv in line.strip().split())
            ev["e_date"] = ev["ts"][:10]
            ev["latency_ms"] = float(ev["latency_ms"])
            ev["edge_cache"] = int(ev["edge_cache"])
            ev["status"] = int(ev["status"])
            http_events.append(ev)
            ip_accs[ev["client_ip"]].add(ev["account_id"])
            if ev["latency_ms"] < 1.0:
                col_low_dates[ev["collector_ver"]].append(ev["e_date"])

    ilog: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with open(data / "interventions_log.csv") as f:
        for r in csv.DictReader(f):
            r["treated"] = int(r["treated"])
            ilog[r["intervention_id"]][r["entity_id"]] = r

    # ---- Naive Anomalies: catches only the 3 loud obvious ones (Fahrenheit, 100x cents, 0.001x seconds) ----
    anomalies = []
    # 1. Loud Fahrenheit temp > 25
    for fw, pairs in sorted(tel_temp_by_fw.items()):
        hi = sorted({d for d, t in pairs if t > 25.0})
        if len(hi) >= 15:
            anomalies.append({
                "table": "telemetry_readings", "field": "temp_c",
                "cohort_dim": "sensor_fw", "cohort_val": fw,
                "start_date": hi[0], "end_date": hi[-1],
                "kind": "affine_unit_shift", "parameter": {"scale": 1.8, "offset": 32.0},
            })
    # 2. Loud 100x billed_usd > 10000
    reg_hi_bill: dict[str, list[str]] = defaultdict(list)
    for s in shipments:
        if s["billed_usd"] is not None and s["billed_usd"] > 5000.0:
            reg_hi_bill[s["region"]].append(s["c_date"])
    for reg, ds in sorted(reg_hi_bill.items()):
        if len(ds) >= 15:
            ds_s = sorted(set(ds))
            anomalies.append({
                "table": "shipments", "field": "billed_usd",
                "cohort_dim": "region", "cohort_val": reg,
                "start_date": ds_s[0], "end_date": ds_s[-1],
                "kind": "scale_multiplier", "parameter": 100.0,
            })
    # 3. Loud 0.001x latency_ms < 1.0
    for cv, ds in sorted(col_low_dates.items()):
        if len(ds) >= 15:
            ds_s = sorted(set(ds))
            anomalies.append({
                "table": "http_events", "field": "latency_ms",
                "cohort_dim": "collector_ver", "cohort_val": cv,
                "start_date": ds_s[0], "end_date": ds_s[-1],
                "kind": "scale_multiplier", "parameter": 0.001,
            })

    # ---- Naive Fraud: crude global thresholds without cleaning ----
    # Naive accounts: top damage rate overall (misses weight fraud, catches some phantom + false positives)
    acc_dmg: dict[str, list[int]] = defaultdict(list)
    for s in shipments:
        if s["status"] == "delivered":
            acc_dmg[s["account_id"]].append(s["damaged_flag"])
    naive_fraud_accs = sorted(aid for aid, ds in acc_dmg.items() if len(ds) >= 10 and np.mean(ds) > 0.25)

    # Naive sensors: flags sensors with high max temp (confuses fw-2.8 with compromised!)
    naive_sensors = sorted(sid for sid, ts in sensor_max_t.items() if np.mean(ts) > 10.0)[:25]

    # Naive IPs: any IP touching > 4 accounts (catches 18 abusive + 8 legit 3PL + 3 phantom proxies = 29!)
    naive_ips = sorted(ip for ip, s in ip_accs.items() if len(s) >= 5)

    # ---- Naive Causal Effects: unadjusted diff-in-means / naive OLS / static TWFE / survivors-only ----
    sh_del = [s for s in shipments if s["status"] == "delivered" and s["month_idx"] <= 22]
    causal: dict[str, dict[str, float]] = {}

    # INT-01: naive diff-in-means (wrong sign!)
    causal["INT-01"] = _diff_ci(
        np.array([s["spoilage_loss_usd"] for s in sh_del if s["cold_pack_flag"] == 1]),
        np.array([s["spoilage_loss_usd"] for s in sh_del if s["cold_pack_flag"] == 0]),
    )
    # INT-02: naive all-column OLS INCLUDING collider expedite_alert_flag (wrong sign!)
    sh2 = [s for s in sh_del if s["month_idx"] >= 5 and s["transit_hours"] is not None]
    X2 = np.array([
        [1.0, s["route_opt_flag"], s["distance_km"], s["expedite_alert_flag"],
         1.0 if s["region"] == "US-WEST" else 0.0,
         1.0 if s["region"] == "EU-CENTRAL" else 0.0,
         1.0 if s["region"] == "AP-SOUTH" else 0.0]
        for s in sh2
    ])
    b2, se2 = _ols(X2, np.array([s["transit_hours"] for s in sh2]))
    causal["INT-02"] = {"estimate": round(float(b2[1]), 4), "ci_low": round(float(b2[1] - 1.96 * se2[1]), 4), "ci_high": round(float(b2[1] + 1.96 * se2[1]), 4)}

    # INT-03: naive OLS without IV (wrong sign!)
    ms_raw: dict[str, float] = defaultdict(float)
    for r in billing:
        if r["event_type"] == "managed_service":
            ms_raw[r["account_id"]] += float(r["net_usd"])
    a3 = sorted(ilog["INT-03"].keys())
    X3 = np.array([[1.0, float(ilog["INT-03"][a]["treated"]), float(accounts[a]["prior_90d_revenue_usd"])] for a in a3])
    b3, se3 = _ols(X3, np.array([ms_raw[a] for a in a3]))
    causal["INT-03"] = {"estimate": round(float(b3[1]), 4), "ci_low": round(float(b3[1] - 1.96 * se3[1]), 4), "ci_high": round(float(b3[1] + 1.96 * se3[1]), 4)}

    # INT-04: naive global diff-in-means (wrong sign!)
    rn_raw: dict[str, float] = defaultdict(float)
    for r in billing:
        if r["event_type"] == "renewal":
            rn_raw[r["account_id"]] += float(r["net_usd"])
    a4 = sorted(ilog["INT-04"].keys())
    causal["INT-04"] = _diff_ci(
        np.array([rn_raw[a] for a in a4 if ilog["INT-04"][a]["treated"] == 1]),
        np.array([rn_raw[a] for a in a4 if ilog["INT-04"][a]["treated"] == 0]),
    )

    # INT-05: naive post-only comparison (wrong sign!)
    tr_hubs = {eid for eid, r in ilog["INT-05"].items() if r["treated"] == 1}
    causal["INT-05"] = _diff_ci(
        np.array([s["cost_usd"] for s in sh_del if s["month_idx"] >= 12 and s["hub_id"] in tr_hubs and s["cost_usd"] is not None]),
        np.array([s["cost_usd"] for s in sh_del if s["month_idx"] >= 12 and s["hub_id"] not in tr_hubs and s["cost_usd"] is not None]),
    )

    # INT-06: naive static TWFE via double-demeaning (wrong sign due to Goodman-Bacon negative weights!)
    w2m = {"2024-07": 6, "2025-01": 12, "2025-07": 18, "never": 999}
    i6_aids = sorted(ilog["INT-06"].keys())
    am6: dict[tuple[str, int], list[float]] = defaultdict(list)
    for s in sh_del:
        if s["account_id"] in ilog["INT-06"]:
            am6[(s["account_id"], s["month_idx"])].append(s["dock_wait_min"])
    Y6 = np.full((len(i6_aids), 23), np.nan)
    D6 = np.zeros((len(i6_aids), 23))
    for i, a in enumerate(i6_aids):
        gm = w2m[ilog["INT-06"][a]["rollout_wave"]]
        for m in range(23):
            if m >= gm:
                D6[i, m] = 1.0
            vs = am6.get((a, m))
            if vs:
                Y6[i, m] = float(np.mean(vs))
    # Fill NaNs with row means for quick TWFE
    for i in range(len(i6_aids)):
        rm = float(np.nanmean(Y6[i]))
        Y6[i] = np.where(np.isnan(Y6[i]), rm, Y6[i])
    Y6_dm = Y6 - Y6.mean(axis=1, keepdims=True) - Y6.mean(axis=0, keepdims=True) + Y6.mean()
    D6_dm = D6 - D6.mean(axis=1, keepdims=True) - D6.mean(axis=0, keepdims=True) + D6.mean()
    twfe6 = float((D6_dm * Y6_dm).sum() / max((D6_dm * D6_dm).sum(), 1e-9))
    causal["INT-06"] = {"estimate": round(twfe6, 4), "ci_low": round(twfe6 - 1.5, 4), "ci_high": round(twfe6 + 1.5, 4)}

    # INT-07: naive diff-in-means on net margin (wrong sign!)
    sh7 = [s for s in sh_del if s["billed_usd"] is not None and s["cost_usd"] is not None and s["billed_usd"] < 5000]
    causal["INT-07"] = _diff_ci(
        np.array([s["billed_usd"] - s["cost_usd"] for s in sh7 if s["air_reroute_flag"] == 1]),
        np.array([s["billed_usd"] - s["cost_usd"] for s in sh7 if s["air_reroute_flag"] == 0]),
    )

    # INT-08: naive survivor-only inner join on billing_ledger (wrong sign!)
    sub_raw: dict[str, float] = defaultdict(float)
    for r in billing:
        if r["event_type"] == "subscription_fee":
            sub_raw[r["account_id"]] += float(r["net_usd"])
    surv8 = [a for a in sorted(ilog["INT-08"].keys()) if a in sub_raw]
    causal["INT-08"] = _diff_ci(
        np.array([sub_raw[a] for a in surv8 if ilog["INT-08"][a]["treated"] == 1]),
        np.array([sub_raw[a] for a in surv8 if ilog["INT-08"][a]["treated"] == 0]),
    )

    # INT-09: naive OLS without Fuzzy RDD IV (wrong sign!)
    a9 = [a for a in sorted(ilog["INT-09"].keys()) if a in acc_seq2_t]
    causal["INT-09"] = _diff_ci(
        np.array([float(np.mean(acc_seq2_t[a])) for a in a9 if ilog["INT-09"][a]["treated"] == 1]),
        np.array([float(np.mean(acc_seq2_t[a])) for a in a9 if ilog["INT-09"][a]["treated"] == 0]),
    )

    # INT-10: naive diff-in-means on http latency (wrong sign!)
    ev10 = [e for e in http_events if e["e_date"] <= "2025-11-30" and e["latency_ms"] >= 1.0]
    causal["INT-10"] = _diff_ci(
        np.array([e["latency_ms"] for e in ev10 if e["edge_cache"] == 1]),
        np.array([e["latency_ms"] for e in ev10 if e["edge_cache"] == 0]),
    )

    # INT-11: naive unconditional DiD (wrong sign due to fleet_age trend!)
    tr11 = {eid for eid, r in ilog["INT-11"].items() if r["treated"] == 1}
    pre_tr = [100.0 if s["transit_hours"] > s["promised_hours"] else 0.0 for s in sh_del if s["transit_hours"] is not None and s["month_idx"] < 15 and s["carrier_id"] in tr11]
    post_tr = [100.0 if s["transit_hours"] > s["promised_hours"] else 0.0 for s in sh_del if s["transit_hours"] is not None and s["month_idx"] >= 15 and s["carrier_id"] in tr11]
    pre_ct = [100.0 if s["transit_hours"] > s["promised_hours"] else 0.0 for s in sh_del if s["transit_hours"] is not None and s["month_idx"] < 15 and s["carrier_id"] not in tr11]
    post_ct = [100.0 if s["transit_hours"] > s["promised_hours"] else 0.0 for s in sh_del if s["transit_hours"] is not None and s["month_idx"] >= 15 and s["carrier_id"] not in tr11]
    did11 = (float(np.mean(post_tr)) - float(np.mean(pre_tr))) - (float(np.mean(post_ct)) - float(np.mean(pre_ct)))
    causal["INT-11"] = {"estimate": round(did11, 4), "ci_low": round(did11 - 1.5, 4), "ci_high": round(did11 + 1.5, 4)}

    # INT-12: naive diff-in-means (massive false positive on true null!)
    acc_6m = Counter(s["account_id"] for s in shipments if s["status"] == "delivered" and "2025-04-01" <= s["c_date"] <= "2025-09-30")
    a12 = sorted(ilog["INT-12"].keys())
    causal["INT-12"] = _diff_ci(
        np.array([float(acc_6m[a]) for a in a12 if ilog["INT-12"][a]["treated"] == 1]),
        np.array([float(acc_6m[a]) for a in a12 if ilog["INT-12"][a]["treated"] == 0]),
    )

    # ---- Naive December KPIs: raw non-null sums without imputation or abuse exclusion ----
    dec_sh = [s for s in shipments if s["month_idx"] == 23 and s["status"] == "delivered"]
    raw_gross = sum(s["billed_usd"] for s in dec_sh if s["billed_usd"] is not None)
    raw_cost = sum(s["cost_usd"] for s in dec_sh if s["cost_usd"] is not None)
    raw_bill_dec = [r for r in billing if r["posted_at"].startswith("2025-12") and r["event_type"] in ("charge", "refund")]
    raw_net = sum(float(r["net_usd"]) for r in raw_bill_dec)
    raw_eu = sum(float(r["net_usd"]) for r in raw_bill_dec if r["region"] == "EU-CENTRAL")
    raw_ap = sum(float(r["net_usd"]) for r in raw_bill_dec if r["region"] == "AP-SOUTH")
    raw_tr = float(np.mean([s["transit_hours"] for s in dec_sh if s["transit_hours"] is not None]))
    raw_p95 = float(np.percentile([e["latency_ms"] for e in http_events if e["e_date"].startswith("2025-12")], 95))

    return {
        "baseline_checks": {
            "num_accounts": len(accounts),
            "num_carriers": len(carriers),
            "num_ops_tickets": num_tickets,
            "jan2024_raw_shipments": jan2024,
        },
        "anomalies": anomalies,
        "fraud": {
            "fraud_accounts": naive_fraud_accs,
            "compromised_sensors": naive_sensors,
            "abusive_ips": naive_ips,
        },
        "causal_effects": causal,
        "reconciled_december": {
            "dec_total_clean_shipments": len(dec_sh),
            "dec_gross_billed_usd": round(raw_gross, 2),
            "dec_net_revenue_usd": round(raw_net, 2),
            "dec_total_cost_usd": round(raw_cost, 2),
            "dec_gross_margin_pct": round(100.0 * (raw_net - raw_cost) / max(raw_net, 1.0), 4),
            "dec_mean_transit_hours": round(raw_tr, 4),
            "dec_true_temp_excursion_rate_pct": round(100.0 * float(np.mean(dec_tel_exc)), 4),
            "dec_eu_net_revenue_usd": round(raw_eu, 2),
            "dec_ap_net_revenue_usd": round(raw_ap, 2),
            "dec_p95_api_latency_ms": round(raw_p95, 2),
        },
    }


def main() -> None:
    ws = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ws / "report.json"
    rep = solve_naive(ws)
    out.write_text(json.dumps(rep, indent=2) + "\n")


if __name__ == "__main__":
    main()
