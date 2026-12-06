"""Chaos scenario runner: spec -> fault schedule -> simulated run -> history + metrics.  (HARNESS-OWNED.)

A spec is a plain dict (see eval_public.py for examples). Timeline: nodes boot at t=0; a setup transaction
initialises balances/counters/pairs; clients run until ``duration``; faults are injected between
``fault_start`` and ``heal_at`` (= duration - 2500 ms), when every partition heals and every crashed node
restarts; after ``duration`` a final audit reads the whole state back through the cluster. A cluster that
cannot complete the audit, or completes no client operation in the last stretch of the run, has stalled.
"""

from __future__ import annotations

import random
import time

from sim.checker import check_history
from sim.core import Simulation, WallClockExceeded
from sim.workload import Driver

DEFAULT_NET = {"base": 1.0, "jitter": 3.0, "spike_p": 0.0, "spike": 40.0, "drop": 0.0, "dup": 0.0,
               "cdrop": 0.0, "cdup": 0.0, "drift": 0.01, "torn": 0.0}


def _fault_schedule(sim: Simulation, spec: dict, rng: random.Random, start: float, heal_at: float) -> None:
    f = spec.get("faults", {})
    ids = sim.ids
    minority = (len(ids) - 1) // 2
    part_gen = [0]
    lag_until = [0.0]   # a scheduled straggler window is not interrupted by random partitions

    def leaderish() -> int:
        if rng.random() < f.get("leader_bias", 0.5) and getattr(sim, "hint_leader", None) in ids:
            return sim.hint_leader
        return rng.choice(ids)

    def crash():
        if sim.t >= heal_at:
            return
        down = [i for i in ids if not sim.is_up(i)]
        allow = minority + (1 if rng.random() < f.get("multi_p", 0.0) else 0)
        if len(down) >= allow:
            return
        victim = leaderish()
        if not sim.is_up(victim):
            return
        sim.crash(victim)
        lo, hi = f.get("down", (150.0, 900.0))
        back = min(sim.t + lo + rng.random() * (hi - lo), heal_at)
        sim.call_at(back, lambda: sim.start(victim))

    def partition():
        if sim.t >= heal_at or sim.t < lag_until[0]:
            return
        kind = rng.choice(f.get("part_kinds", ["isolate", "split"]))
        victim = leaderish()
        others = [i for i in ids if i != victim]
        if kind == "isolate":
            sim.partition([[victim], others])
            sim.strand_clients([victim], others, rng, f.get("strand", 0.3))
        elif kind == "split":
            shuffled = list(ids)
            rng.shuffle(shuffled)
            k = minority if minority > 0 else 1
            sim.partition([shuffled[:k], shuffled[k:]])
        elif kind == "oneway":
            sim.heal()
            for o in others:
                if rng.random() < 0.5:
                    sim.block_one_way(victim, o)
                else:
                    sim.block_one_way(o, victim)
        elif kind == "bridge" and len(ids) >= 3:
            a, b = others[0], others[1]
            sim.heal()
            sim.block_one_way(a, b)
            sim.block_one_way(b, a)
        part_gen[0] += 1
        g = part_gen[0]
        lo, hi = f.get("part_len", (300.0, 1500.0))

        def end():
            if part_gen[0] == g:
                sim.heal()
        sim.call_at(min(sim.t + lo + rng.random() * (hi - lo), heal_at), end)

    def clock_step():
        if sim.t >= heal_at:
            return
        lo, hi = f.get("clock_step", (500.0, 3000.0))
        victim = leaderish()
        sim.step_clock(victim, (lo + rng.random() * (hi - lo)) * (1 if rng.random() < 0.5 else -1))

    def outage():
        """Rack power loss: a majority (sometimes all) of the nodes die at the same instant."""
        if sim.t >= heal_at:
            return
        k = len(ids) if rng.random() < 0.5 else minority + 1
        victims = rng.sample(ids, k)
        lo, hi = f.get("down", (150.0, 900.0))
        for v in victims:
            if sim.is_up(v):
                sim.crash(v)
                back = min(sim.t + lo + rng.random() * (hi - lo), heal_at)
                sim.call_at(back, lambda v=v: sim.start(v))

    def isolate_crash():
        """The leader is cut off (keeps accepting writes it cannot commit), then reboots."""
        if sim.t >= heal_at or sim.t < lag_until[0]:
            return
        victim = leaderish()
        sim.partition([[victim], [i for i in ids if i != victim]])
        sim.strand_clients([victim], [i for i in ids if i != victim], rng, f.get("strand", 0.3))
        part_gen[0] += 1
        g = part_gen[0]
        t_crash = sim.t + 60.0 + rng.random() * 300.0
        lo, hi = f.get("down", (150.0, 900.0))
        t_back = min(t_crash + lo + rng.random() * (hi - lo), heal_at)

        def do_crash():
            if sim.is_up(victim):
                sim.crash(victim)
                sim.call_at(t_back, lambda: sim.start(victim))

        def end():
            if part_gen[0] == g:
                sim.heal()
        sim.call_at(t_crash, do_crash)
        sim.call_at(min(t_back + 200.0 + rng.random() * 600.0, heal_at), end)

    def isolate_step():
        """NTP steps the leader's wall clock back while its network flaps."""
        if sim.t >= heal_at or sim.t < lag_until[0]:
            return
        victim = leaderish()
        lo, hi = f.get("clock_step", (500.0, 3000.0))
        sim.step_clock(victim, -(lo + rng.random() * (hi - lo)))
        sim.partition([[victim], [i for i in ids if i != victim]])
        sim.strand_clients([victim], [i for i in ids if i != victim], rng, f.get("strand", 0.3))
        part_gen[0] += 1
        g = part_gen[0]
        plo, phi = f.get("part_len", (300.0, 1500.0))

        def end():
            if part_gen[0] == g:
                sim.heal()
        sim.call_at(min(sim.t + plo + rng.random() * (phi - plo), heal_at), end)

    def lag_outage():
        """A follower is cut off; while it is away the rest of the cluster loses power."""
        if sim.t >= heal_at or sim.t < lag_until[0]:
            return
        lagger = rng.choice([i for i in ids if i != getattr(sim, "hint_leader", None)])
        others = [i for i in ids if i != lagger]
        sim.partition([[lagger], others])
        part_gen[0] += 1
        g = part_gen[0]
        t_out = sim.t + 300.0 + rng.random() * 900.0
        lo, hi = f.get("down", (150.0, 900.0))
        backs = [t_out + lo + rng.random() * (hi - lo) for _ in others]
        lead = getattr(sim, "hint_leader", None)
        t_end = max(b for v, b in zip(others, backs) if v != lead) + 50.0 + rng.random() * 200.0
        # the busiest machine (the old leader) takes longest to reboot: it is back after the network recovers
        backs = [min(t_end + 400.0 + rng.random() * 600.0 if v == lead else b, heal_at) for v, b in zip(others, backs)]

        def power_off():
            for v, back in zip(others, backs):
                if sim.is_up(v):
                    sim.crash(v)
                    sim.call_at(back, lambda v=v: sim.start(v))

        def end():
            if part_gen[0] == g:
                sim.heal()
        sim.call_at(t_out, power_off)
        sim.call_at(min(t_end, heal_at), end)

    def poisson(rate_per_s: float, fn) -> None:
        if rate_per_s <= 0:
            return
        t = start
        while True:
            t += rng.expovariate(rate_per_s / 1000.0)
            if t >= heal_at:
                break
            sim.call_at(t, fn)

    poisson(f.get("crash_rate", 0.0), crash)
    poisson(f.get("part_rate", 0.0), partition)
    poisson(f.get("clock_rate", 0.0), clock_step)
    poisson(f.get("outage_rate", 0.0), outage)
    poisson(f.get("isolate_crash_rate", 0.0), isolate_crash)
    poisson(f.get("isolate_step_rate", 0.0), isolate_step)
    poisson(f.get("lag_outage_rate", 0.0), lag_outage)
    for lag in f.get("lag", []):
        def isolate(lag=lag):
            node = lag.get("node") or rng.choice([i for i in ids if i != getattr(sim, "hint_leader", None)])
            others = [i for i in ids if i != node]
            sim.partition([[node], others])
            part_gen[0] += 1
            g = part_gen[0]
            lag_until[0] = sim.t + lag["len"]

            def end():
                if part_gen[0] == g:
                    sim.heal()
                if lag.get("then_crash_leader"):
                    # the long-lived leader is restarted for maintenance shortly after the straggler is back
                    sim.call_at(sim.t + 300.0 + rng.random() * 400.0, crash_leader)
            sim.call_at(min(sim.t + lag["len"], heal_at), end)
        sim.call_at(lag["at"], isolate)

    def crash_leader():
        v = getattr(sim, "hint_leader", None)
        if v in ids and sim.is_up(v) and sim.t < heal_at:
            sim.crash(v, torn=False)
            sim.call_at(min(sim.t + 600.0 + rng.random() * 600.0, heal_at), lambda: sim.start(v))

    def heal_all():
        part_gen[0] += 1
        sim.heal()
        for i in ids:
            if not sim.is_up(i):
                sim.start(i)
    sim.call_at(heal_at, heal_all)


def run_scenario(spec: dict, loader, wall_budget_s: float = 30.0) -> dict:
    t0 = time.monotonic()
    seed = int(spec["seed"])
    net = dict(DEFAULT_NET)
    net.update(spec.get("net", {}))
    sim = Simulation(spec.get("nodes", 3), seed, net, loader, wall_budget_s=wall_budget_s)
    rng = random.Random(seed * 7 + 3)
    driver = Driver(sim, spec, random.Random(seed * 13 + 5))
    duration = float(spec.get("duration", 10000.0))
    heal_at = duration - 2500.0
    fault_start = float(spec.get("fault_start", 1200.0))
    state = {"started": False, "audited": False}
    timeout = False

    def ready():
        if not state["started"]:
            state["started"] = True
            driver.start_clients(spec.get("clients", 6), stop_at=duration, measure_from=sim.t)

    for i, nid in enumerate(sim.ids):
        sim.call_at(1.0 + 3.0 * i, lambda nid=nid: sim.start(nid))
    sim.call_at(80.0, lambda: driver.setup(ready))
    _fault_schedule(sim, spec, random.Random(seed * 31 + 7), fault_start, heal_at)
    disk_samples: list[int] = []

    def sample():
        disk_samples.append(sim.disk_bytes())
        if sim.t + 250.0 <= duration:
            sim.call_at(sim.t + 250.0, sample)
    sim.call_at(500.0, sample)

    def done():
        state["audited"] = True
    sim.call_at(duration + 700.0, lambda: driver.final_audit(done))
    try:
        sim.run_until(duration + 700.0)
        end = duration + 16000.0
        while not state["audited"] and sim.t < end:
            sim.run_until(sim.t + 250.0)
    except WallClockExceeded:
        timeout = True
    h = driver.h
    tail = [t for t in h.acked_after if heal_at + 1500.0 <= t <= duration]
    stalled = (not state["started"]) or len(tail) == 0 or not h.final.get("ok")
    metrics = {
        "ops": h.acked,
        "disk_avg": (sum(disk_samples) / len(disk_samples)) if disk_samples else 0.0,
        "disk_peak": max(disk_samples) if disk_samples else 0,
        "stalled": bool(stalled),
        "timeout": timeout,
        "engine_errors": sim.engine_errors,
        "error_kinds": dict(sim.error_kinds),
        "crashes": sim.crashes,
        "torn": sim.torn,
        "msgs": sim.msgs,
        "events": sim.events,
        "wall_s": round(time.monotonic() - t0, 3),
    }
    return {"name": spec.get("name", f"s{seed}"), "history": h.to_json(), "metrics": metrics}


def evaluate(spec: dict, result: dict) -> dict:
    """Combine a run's metrics with the history check."""
    m = dict(result["metrics"])
    m.update(check_history(result["history"], spec))
    return m
