"""History checker and scenario scoring.  (HARNESS-OWNED: the grader uses its own pristine copy.)

Register histories are checked for *definite* real-time violations only (so a correct engine never
scores a violation, whatever the timing):
  * lost_acked  - an acknowledged put/delete W is invisible in the final state although the final value's
                  writer completed before W was invoked;
  * stale_reads - a read returned a value that had definitely been overwritten before the read started,
                  a value from the future, or a value nobody wrote.
Transactional anomalies: bank audits that do not sum to the initial total (or a final total that is off),
counters whose final value is outside [committed, committed + unknown], skew pairs observed or left at 0,
and balances/counters that vanished.
"""

from __future__ import annotations

import bisect
import math

INF = float("inf")
NEG = float("-inf")


def _prefix_max(writes: list[tuple[float, float]]):
    """writes: (resp, inv) acked only -> sorted resps and running max of inv."""
    writes.sort()
    resps = [w[0] for w in writes]
    mx = []
    m = NEG
    for _, inv in writes:
        m = max(m, inv)
        mx.append(m)
    return resps, mx


def _max_inv_before(index, t: float) -> float:
    resps, mx = index
    i = bisect.bisect_left(resps, t)
    return mx[i - 1] if i > 0 else NEG


def check_history(h: dict, spec: dict) -> dict:
    reg = h.get("reg", [])
    info: dict[str, tuple] = {}
    by_key: dict[str, dict] = {}
    for kind, key, vid, inv, resp in reg:
        d = by_key.setdefault(key, {"w": [], "d": [], "r": []})
        if kind == "r":
            d["r"].append((vid, inv, resp))
            continue
        r = INF if resp is None else resp
        info[vid] = (key, inv, r, kind)
        d["w" if kind == "w" else "d"].append((inv, r, vid))
    stale = 0
    garbage = 0
    lost = 0
    final = (h.get("final") or {}).get("reg") or {}
    for key, d in by_key.items():
        all_idx = _prefix_max([(r, inv) for inv, r, _ in d["w"] + d["d"] if r < INF])
        put_idx = _prefix_max([(r, inv) for inv, r, _ in d["w"] if r < INF])
        max_del_resp = max((r for _, r, _ in d["d"]), default=NEG)
        for vid, inv, resp in d["r"]:
            if vid is None:
                if _max_inv_before(put_idx, inv) > max_del_resp:
                    stale += 1
                continue
            y = info.get(vid)
            if y is None or y[0] != key or y[3] != "w":
                garbage += 1
                continue
            if y[1] > resp:
                stale += 1
                continue
            if _max_inv_before(all_idx, inv) > y[2]:
                stale += 1
        if key in final:
            fv = final[key]
            acked = [(inv, r, vid) for inv, r, vid in d["w"] + d["d"] if r < INF]
            if fv is None:
                lost += sum(1 for inv, r, vid in acked if vid in {v for _, _, v in d["w"]} and inv > max_del_resp)
            else:
                y = info.get(fv)
                if y is None or y[0] != key or y[3] != "w":
                    lost += max(1, len(acked))
                else:
                    lost += sum(1 for inv, r, vid in acked if inv > y[2])
    # transactions
    tx = 0
    total = spec.get("accounts", 6) * 100
    tx += sum(1 for s in h.get("audits", []) if s != total)
    ftx = (h.get("final") or {}).get("txn") or {}
    if ftx:
        accts = [v for k, v in ftx.items() if k.startswith("acct")]
        if any(v is None for v in accts) or (accts and sum(v for v in accts if v is not None) != total):
            tx += 5
        for k, (committed, unknown) in (h.get("counters") or {}).items():
            v = ftx.get(k)
            if v is None:
                tx += 5
            elif v < committed:
                tx += min(10, committed - v)
            elif v > committed + unknown:
                tx += min(10, v - committed - unknown)
        for i in range(spec.get("pairs", 3)):
            a, b = ftx.get(f"skA{i}"), ftx.get(f"skB{i}")
            if a is None or b is None or a + b <= 0:
                tx += 1
    tx += int(h.get("skew_zero", 0)) + int(h.get("missing", 0))
    return {"lost_acked": lost, "stale_reads": stale + garbage, "tx_anomalies": tx,
            "final_ok": bool((h.get("final") or {}).get("ok"))}


def score_scenario(m: dict, sla: dict) -> float:
    """0..1. Zero for a stalled/failed run; otherwise safety x throughput x disk, where safety is a weighted sum
    over the three violation classes, each decaying as (1 + count) ** -0.5."""
    if m.get("stalled") or m.get("timeout") or not m.get("final_ok"):
        return 0.0
    lost, stale, tx = m["lost_acked"], m["stale_reads"], m["tx_anomalies"]
    safety = (0.35 * math.pow(1.0 + lost, -0.5) + 0.30 * math.pow(1.0 + stale, -0.5)
              + 0.35 * math.pow(1.0 + tx, -0.5))
    ops_ratio = m["ops"] / max(1.0, sla["ops"])
    perf = min(1.0, max(0.0, (ops_ratio - 0.45) / 0.45))
    disk_ratio = m["disk_avg"] / max(1.0, sla["disk"])
    disk = 1.0 if disk_ratio <= 1.0 else max(0.0, 2.0 - disk_ratio)
    return safety * perf * disk
