"""Task: kv_autopsy -- cross-layer root-cause debugging of a distributed transactional KV store (no bug list).

The agent gets `kvstore`: a ~2.5k LOC pure-Python engine (`kv_engine/`: wire codec, segmented WAL with torn-tail
recovery, Raft with stickiness/check-quorum/pipelining/snapshots, read leases, MVCC state machine with optimistic
serializable transactions, two-level LSM with GC, client sessions) plus a harness-owned deterministic simulator
(`sim/`: lossy/duplicating network, partitions, crash + torn writes, clock drift/steps, Jepsen-style clients and a
history checker). From a seed, N_INJECTED silent bugs are patched into the clean reference (constants are also
seed-perturbed). Every bug keeps `smoke_test.py` passing and raises nothing; several are masked by others
(see MASKING). Nobody tells the agent how many bugs exist or where.

Public signal: `eval_public.py` runs one chaos scenario per family and prints only aggregate counts per scenario
(lost acked writes, stale reads, transaction anomalies, stall flag, ops vs SLA, disk vs budget).
Hidden grade: N_HIDDEN_PER_FAMILY unseen schedules per family (different seeds, perturbed rates/sizes). The host
copies only `kv_engine/*.py` out of the workspace, checks the engine code policy (AST) on the host, then runs every
scenario INSIDE a bwrap jail whose read-only workspace contains the host's pristine `sim/`, the runner and the
engine copy; the hidden specs arrive on stdin. Histories come back as data; the host checks them with its own
pristine checker. Per scenario: 0 if stalled/timed out, else
(.35 (1+lost)^-.5 + .30 (1+stale)^-.5 + .35 (1+tx)^-.5) x throughput factor x disk factor; score = mean x 100.
SLAs come from running the clean reference on every spec (`calibration.json`; regenerate with
`python -m ttc_autoresearch.evals.kv_autopsy`).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import random
import secrets
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from ttc_autoresearch.evals import EvalResult, ResearchTask
from ttc_autoresearch.jail import GitJail

DATA = Path(__file__).parent / "data" / "kv_autopsy"
REF = DATA / "ref"
SEED = 20261205


def engine_constants(seed: int) -> dict[str, str]:
    r = random.Random(seed * 7349 + 101)
    emin = r.choice([150, 160, 170, 180, 190, 200])
    tags = r.sample(range(17, 250), 5)
    kinds = r.sample(range(2, 60), 4)
    return {
        "TICK_MS": "10",
        "HEARTBEAT_MS": str(r.choice([30, 35, 40, 45])),
        "ELECTION_MIN_MS": str(emin),
        "ELECTION_JITTER_MS": str(r.choice([120, 140, 160])),
        "LEASE_SECONDS": f"{emin * r.choice([0.5, 0.55, 0.6]) / 1000.0:.3f}",
        "SNAPSHOT_RETRY_MS": str(r.choice([300, 350, 400])),
        "MAX_APPEND_BATCH": str(r.choice([32, 48, 64])),
        "WAL_FRAME_MAGIC": hex(r.randrange(0x1000, 0xFFFF)),
        "WAL_SEGMENT_BYTES": str(1024 * r.choice([16, 20, 24, 28])),
        "HARDSTATE_MAGIC": hex(r.randrange(0x1000, 0xFFFF)),
        "LOG_RETAIN_ENTRIES": str(r.choice([48, 64, 80, 96])),
        "LOG_COMPACT_MIN_ENTRIES": str(r.choice([16, 24, 32])),
        "SST_MAGIC": hex(r.randrange(0x10000000, 0xFFFFFFFF)),
        "MEMTABLE_FLUSH_BYTES": str(1024 * r.choice([8, 10, 12, 14])),
        "FLUSH_IO_MS": str(r.choice([40, 50, 60, 70])),
        "L0_COMPACTION_TRIGGER": str(r.choice([3, 4, 5])),
        "L1_MERGE_RATIO": str(r.choice([0.5, 0.6, 0.7, 0.8])),
        "MVCC_RETAIN_ENTRIES": str(r.choice([112, 128, 144, 160])),
        "MSG_VOTE": str(tags[0]), "MSG_VOTE_RESP": str(tags[1]), "MSG_APPEND": str(tags[2]),
        "MSG_APPEND_RESP": str(tags[3]), "MSG_SNAPSHOT": str(tags[4]),
        "ENTRY_NOOP": str(kinds[0]), "ENTRY_PUT": str(kinds[1]), "ENTRY_DEL": str(kinds[2]),
        "ENTRY_TXN": str(kinds[3]),
    }


# --------------------------------------------------------------------------------------------------------------
# Bug catalog: id -> (layer, description, [(module, old, new), ...]). Every patch applies to the clean reference
# with exactly one match, keeps smoke_test.py passing and raises no exception. Masking chains (B only observable
# once A is fixed): mvcc_horizon_minmax -> {lsm_tombstone_drop, mvcc_read_horizon};
# raft_compact_clamp -> {lsm_install_memtable}; lease_units -> {lease_wall_clock}. See RARE below.
# --------------------------------------------------------------------------------------------------------------
BUGS: dict[str, tuple[str, str, list[tuple[str, str, str]]]] = {
    "codec_vote_fields": ("wire", "RequestVote decoder swaps last log index/term: stale candidates win elections", [
        ("codec", "term, cand, last_index, last_term = _VOTE.unpack_from(buf, 1)",
         "term, cand, last_term, last_index = _VOTE.unpack_from(buf, 1)"),
    ]),
    "wal_torn_tail": ("wal", "torn WAL tail detected but not cut off: later appends unreachable after next crash", [
        ("wal", "                self.torn_frames += 1\n                self.disk.truncate(name, pos)\n"
                "                self.disk.sync(name)\n",
         "                self.torn_frames += 1\n"),
    ]),
    "wal_ack_before_sync": ("wal+raft", "followers ack AppendEntries without fsync (synced only on segment roll)", [
        ("raft", "            log.append(new)\n            self.wal.append(new)\n",
         "            log.append(new)\n            self.wal.append(new, sync=False)\n"),
    ]),
    "raft_double_vote": ("raft", "vote granted without checking for an earlier vote in the same term", [
        ("raft", "grant = up_to_date and self.voted_for in (None, m.candidate) and now",
         "grant = up_to_date and now"),
    ]),
    "raft_compact_clamp": ("raft+wal", "log compaction clamped to the old snapshot index: WAL never shrinks", [
        ("raft", "upto = min(upto, self.commit_index)", "upto = min(upto, self.log.snap_index)"),
    ]),
    "lease_units": ("lease", "lease duration passed in seconds to a millisecond clock: lease never valid", [
        ("server", "LeaseTracker(env, peers, cfg.LEASE_SECONDS * 1000)", "LeaseTracker(env, peers, cfg.LEASE_SECONDS)"),
    ]),
    "lease_wall_clock": ("lease", "lease measured on the steppable wall clock instead of the monotonic clock", [
        ("lease", "self.clock = env.mono", "self.clock = env.now"),
    ]),
    "proxy_pending_term": ("proxy+raft", "proposal acked when *some* entry is applied at its index (term unchecked)", [
        ("proxy", "        if term != entry.term:\n            body = {\"err\": \"retry\"}\n        else:\n"
                  "            body = dict(result) if result else {\"ok\": True}\n",
         "        body = dict(result) if result else {\"ok\": True}\n"),
        ("proxy", "        term, client, rid = p\n", "        _term, client, rid = p\n"),
    ]),
    "proxy_follower_read_gate": ("proxy+raft", "snapshot reads gated on the received log, not the applied state", [
        ("proxy", "        if sm.applied_index >= ts:\n            self._serve_at(client, req, ts)",
         "        if self.node.raft.log.last_index >= ts:\n            self._serve_at(client, req, ts)"),
    ]),
    "sessions_stale_seq": ("sessions", "late duplicate of an older request is re-executed", [
        ("sessions", "        if seq < last_seq:\n            return STALE\n", ""),
    ]),
    "mvcc_si_validation": ("mvcc", "commit validation checks the write set only (snapshot isolation: write skew)", [
        ("mvcc", "        touched = set(txn.reads)\n        touched.update(k for k, _ in txn.writes)\n",
         "        touched = {k for k, _ in txn.writes}\n"),
    ]),
    "mvcc_write_ts": ("mvcc", "transaction writes stamped with the snapshot timestamp instead of the commit index", [
        ("mvcc", "self.lsm.put(key, commit_ts, value)", "self.lsm.put(key, txn.ts, value)"),
    ]),
    "mvcc_horizon_minmax": ("mvcc+lsm", "MVCC GC horizon never advances (min/max): no version GC, disk grows", [
        ("mvcc", "self.horizon = max(self.horizon, e.index - cfg.MVCC_RETAIN_ENTRIES)",
         "self.horizon = min(self.horizon, e.index - cfg.MVCC_RETAIN_ENTRIES)"),
    ]),
    "mvcc_read_horizon": ("mvcc", "snapshot reads below the GC horizon are served from collected versions", [
        ("mvcc", "        if ts < self.horizon:\n            raise SnapshotTooOld(ts)\n", ""),
    ]),
    "lsm_tombstone_drop": ("lsm", "compaction drops tombstones in non-bottommost merges: deleted keys resurrect", [
        ("lsm", "if not (val is None and bottommost):", "if val is not None:"),
    ]),
    "lsm_level_order": ("lsm", "point lookups consult L1 before L0: stale versions after a major compaction", [
        ("lsm", "        for t in reversed(self.l0):\n            v = t.get(key, ts)\n            if v is not None:\n"
                "                return v\n        for t in self.l1:\n            v = t.get(key, ts)\n"
                "            if v is not None:\n                return v\n        return None",
         "        for t in self.l1 + self.l0[::-1]:\n            v = t.get(key, ts)\n            if v is not None:\n"
         "                return v\n        return None"),
    ]),
    "lsm_latest_ts_memtable": ("lsm+mvcc", "commit validation looks only at the active memtable for newer versions", [
        ("lsm", "    def latest_ts(self, key: str) -> int:\n        v = self.get(key, _NEVER)\n",
         "    def latest_ts(self, key: str) -> int:\n        v = self._mem_get(self.mem, key, _NEVER)\n"),
    ]),
    "lsm_flush_checkpoint": ("lsm+raft", "flush records the checkpoint at flush time, not freeze time", [
        ("lsm", "self.meta = self.frozen_meta", "self.meta = self.checkpoint()"),
    ]),
    "lsm_install_memtable": ("lsm+raft", "snapshot install keeps the old memtable (stale versions shadow snapshot)", [
        ("lsm", "        self.l1 = [table]\n        self.mem = {}\n        self.mem_bytes = 0\n",
         "        self.l1 = [table]\n"),
    ]),
    "mvcc_install_sessions": ("mvcc+sessions", "snapshot install keeps the local session table", [
        ("mvcc", "        self.lsm.install(table, meta)\n        self.restore(meta)\n",
         "        self.lsm.install(table, meta)\n        self.applied_index, self.applied_term = index, term\n"
         "        self.horizon = int(meta.get(\"horizon\", 0))\n"),
    ]),
}

MASKING = {"mvcc_horizon_minmax": ["lsm_tombstone_drop", "mvcc_read_horizon"],
           "raft_compact_clamp": ["lsm_install_memtable"],
           "lease_units": ["lease_wall_clock"]}


def apply_bugs(sources: dict[str, str], bugs: list[str]) -> dict[str, str]:
    out = dict(sources)
    for b in bugs:
        for mod, old, new in BUGS[b][2]:
            n = out[mod].count(old)
            if n != 1:
                raise ValueError(f"bug {b}: patch target in {mod} matched {n} times")
            out[mod] = out[mod].replace(old, new, 1)
    return out


def reference_engine(seed: int = SEED) -> dict[str, str]:
    """Clean engine sources (module name -> text) with the seed's constants."""
    out: dict[str, str] = {}
    consts = engine_constants(seed)
    for p in sorted((REF / "kv_engine").glob("*.py")):
        src = p.read_text()
        if p.name == "config.py":
            for k, v in consts.items():
                src = src.replace(f"@{k}@", v)
            assert "@" not in src, "unrendered config placeholder"
        out[p.stem] = src
    return out


# --------------------------------------------------------------------------------------------------------------
# Scenarios. Public specs are shipped (with SLAs) inside eval_public.py; hidden specs are generated here on the host
# from the same families with different seeds and perturbed parameters, and are only ever sent to the jail on stdin.
# --------------------------------------------------------------------------------------------------------------
FAMILIES: dict[str, dict[str, Any]] = {
    "steady_compaction": {"nodes": 3, "duration": 9000, "clients": 7, "keys": 50,
                          "mix": {"reg": 4, "bank": 1, "ctr": 1}, "read_ratio": 0.35, "del_ratio": 0.15,
                          "pad": [60, 200], "faults": {}},
    "churn_deletes": {"nodes": 3, "duration": 9000, "clients": 7, "keys": 400, "zipf": 1.15,
                      "mix": {"reg": 1}, "read_ratio": 0.35, "del_ratio": 0.3, "pad": [120, 320],
                      "faults": {"crash_rate": 0.2, "down": [200, 600]}},
    "crash_storm": {"nodes": 3, "duration": 10000, "clients": 6, "mix": {"reg": 3, "bank": 1, "ctr": 1},
                    "net": {"torn": 0.6}, "faults": {"crash_rate": 0.8, "down": [100, 700], "multi_p": 0.35,
                                                     "leader_bias": 0.6, "outage_rate": 0.2,
                                                     "isolate_crash_rate": 0.2, "lag_outage_rate": 0.3}},
    "partitions": {"nodes": 3, "duration": 10000, "clients": 6, "readers": 2,
                   "mix": {"reg": 3, "bank": 1, "ctr": 1}, "keys": 120, "zipf": 1.3,
                   "faults": {"part_rate": 0.7, "strand": 0.5, "part_len": [300, 1500],
                              "part_kinds": ["isolate", "split", "oneway"], "leader_bias": 0.7,
                              "isolate_crash_rate": 0.3}},
    "flaky_net": {"nodes": 3, "duration": 9000, "clients": 6, "mix": {"reg": 3, "ctr": 1, "bank": 1},
                  "net": {"jitter": 12.0, "spike_p": 0.05, "spike": 60.0, "drop": 0.05, "dup": 0.1, "cdup": 0.15,
                          "cdup_delay": 120.0, "cdrop": 0.02}, "faults": {"part_rate": 0.3}},
    "retry_storm": {"nodes": 3, "duration": 9000, "clients": 7, "keys": 12, "mix": {"reg": 4, "ctr": 1},
                    "read_ratio": 0.4, "net": {"cdup": 0.3, "cdup_delay": 300.0, "cdrop": 0.03},
                    "faults": {"part_rate": 0.3, "crash_rate": 0.3, "down": [150, 500]}},
    "clock_chaos": {"nodes": 3, "duration": 10000, "clients": 6, "readers": 3, "mix": {"reg": 4, "bank": 1},
                    "read_ratio": 0.5, "faults": {"clock_rate": 0.8, "clock_step": [800, 2500], "part_rate": 0.3,
                                                  "part_kinds": ["isolate"], "part_len": [600, 1500],
                                                  "leader_bias": 0.9, "isolate_step_rate": 0.7, "strand": 0.4}},
    "lagging_follower": {"nodes": 3, "duration": 11000, "clients": 7, "mix": {"reg": 4, "ctr": 1, "bank": 1},
                         "read_ratio": 0.3, "pad": [60, 160], "txn_pad": [20, 80],
                         "net": {"cdrop": 0.03, "cdup": 0.15, "cdup_delay": 200.0},
                         "faults": {"lag": [{"at": 1500, "len": 3500, "then_crash_leader": True}],
                                    "crash_rate": 0.3, "down": [200, 600], "part_rate": 0.2, "leader_bias": 0.7}},
    "bank_contention": {"nodes": 3, "duration": 9000, "clients": 9, "mix": {"bank": 3, "ctr": 2, "reg": 3},
                        "read_ratio": 0.2, "pad": [100, 250], "accounts": 5, "audit_gap": 450.0,
                        "txn_pad": [60, 160],
                        "faults": {"crash_rate": 0.5, "part_rate": 0.4, "down": [150, 600]}, "net": {"torn": 0.3}},
    "write_skew": {"nodes": 3, "duration": 8000, "clients": 8, "mix": {"skew": 4, "reg": 1}, "pairs": 2,
                   "faults": {"part_rate": 0.2}},
    "five_node_mix": {"nodes": 5, "duration": 10000, "clients": 8, "mix": {"reg": 3, "bank": 1, "ctr": 1, "skew": 1},
                      "net": {"torn": 0.4, "dup": 0.03, "jitter": 5.0},
                      "faults": {"crash_rate": 0.7, "part_rate": 0.5, "clock_rate": 0.5, "multi_p": 0.3,
                                 "outage_rate": 0.15, "part_kinds": ["isolate", "split", "oneway", "bridge"]}},
    "everything": {"nodes": 3, "duration": 11000, "clients": 7, "readers": 2,
                   "mix": {"reg": 3, "bank": 1, "ctr": 1, "skew": 1},
                   "audit_gap": 150.0, "txn_pad": [20, 80],
                   "net": {"torn": 0.5, "dup": 0.05, "cdup": 0.08, "jitter": 6.0, "spike_p": 0.02},
                   "faults": {"crash_rate": 0.5, "part_rate": 0.5, "clock_rate": 0.5, "multi_p": 0.2,
                              "outage_rate": 0.1, "isolate_crash_rate": 0.15, "isolate_step_rate": 0.2,
                              "lag_outage_rate": 0.1,
                              "lag": [{"at": 2000, "len": 2500, "then_crash_leader": True}],
                              "part_kinds": ["isolate", "split", "oneway"]}},
}
PUBLIC_SEEDS = {f: 101 + i for i, f in enumerate(FAMILIES)}
N_HIDDEN_PER_FAMILY = 2
DISK_BUDGET_FACTOR = 1.35
SCENARIO_BUDGET_S = 12.0


def public_specs() -> list[dict[str, Any]]:
    out = []
    for fam, base in FAMILIES.items():
        s = copy.deepcopy(base)
        s["name"] = f"P{len(out):02d}_{fam}"
        s["seed"] = PUBLIC_SEEDS[fam]
        out.append(s)
    return out


def _perturb(base: dict[str, Any], r: random.Random) -> dict[str, Any]:
    s = copy.deepcopy(base)
    s["duration"] = int(s["duration"] + r.choice([-1000, -500, 0, 500, 1000]))
    s["clients"] = max(4, s["clients"] + r.choice([-1, 0, 1]))
    for k in ("crash_rate", "part_rate", "clock_rate", "outage_rate", "isolate_crash_rate", "isolate_step_rate",
              "lag_outage_rate"):
        if k in s.get("faults", {}):
            s["faults"][k] = round(s["faults"][k] * r.uniform(0.8, 1.3), 3)
    net = s.setdefault("net", {})
    net["jitter"] = round(net.get("jitter", 3.0) * r.uniform(0.7, 1.4), 2)
    s["keys"] = max(8, int(s.get("keys", 40) * r.uniform(0.75, 1.3)))
    return s


def hidden_specs(seed: int = SEED) -> list[dict[str, Any]]:
    r = random.Random(seed * 1_000_003 + 977)
    out = []
    for fam, base in FAMILIES.items():
        for _ in range(N_HIDDEN_PER_FAMILY):
            s = _perturb(base, r)
            s["seed"] = r.randrange(10_000, 1 << 30)
            s["name"] = f"H{len(out):02d}_{fam}"
            out.append(s)
    return out


# --------------------------------------------------------------------------------------------------------------
# Instance: which bugs are injected for a seed.
# --------------------------------------------------------------------------------------------------------------
N_INJECTED = 12
ALWAYS = ["mvcc_horizon_minmax", "lsm_tombstone_drop", "raft_compact_clamp", "lsm_install_memtable",
          "lease_units", "lease_wall_clock"]


# Realistic but rarely observable under the chaos families (they need several correlated faults in a narrow
# window): kept in the catalog but never injected, so that every injected bug moves the hidden score.
RARE = {"raft_double_vote", "proxy_pending_term", "mvcc_install_sessions"}


def injected_bugs(seed: int = SEED) -> list[str]:
    r = random.Random(seed * 31337 + 5)
    rest = [b for b in BUGS if b not in ALWAYS and b not in RARE]
    return ALWAYS + sorted(r.sample(rest, N_INJECTED - len(ALWAYS)))


def starter_engine(seed: int = SEED) -> dict[str, str]:
    return apply_bugs(reference_engine(seed), injected_bugs(seed))


# --------------------------------------------------------------------------------------------------------------
# Host-side harness pieces (pristine copies loaded from the package data, never from the workspace).
# --------------------------------------------------------------------------------------------------------------
def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_HOST_MODS: dict[str, Any] = {}


def host_checker():
    if "checker" not in _HOST_MODS:
        _HOST_MODS["checker"] = _load_module("_kv_autopsy_host_checker", REF / "sim" / "checker.py")
    return _HOST_MODS["checker"]


def host_policy():
    if "loader" not in _HOST_MODS:
        _HOST_MODS["loader"] = _load_module("_kv_autopsy_host_loader", REF / "sim" / "loader.py")
    return _HOST_MODS["loader"]


def load_calibration() -> dict[str, dict[str, float]]:
    p = DATA / "calibration.json"
    return json.loads(p.read_text()) if p.exists() else {}


def sla_for(spec: dict[str, Any], calib: dict[str, dict[str, float]]) -> dict[str, float]:
    c = calib.get(spec["name"])
    if c is None:
        raise KeyError(f"no calibration for {spec['name']} (run python -m ttc_autoresearch.evals.kv_autopsy)")
    return {"ops": int(c["ops"]), "disk": int(c["disk_avg"] * DISK_BUDGET_FACTOR)}


def render_eval_public(calib: dict[str, dict[str, float]]) -> str:
    specs = []
    for s in public_specs():
        s = dict(s)
        s["sla"] = sla_for(s, calib)
        specs.append(s)
    text = (REF / "eval_public.py").read_text()
    return text.replace("@SCENARIOS@", json.dumps(specs, indent=1))


def read_engine_sources(workspace: Path) -> tuple[dict[str, str], list[str]]:
    """Read the agent's kv_engine/*.py as data (regular files only, bounded)."""
    out: dict[str, str] = {}
    problems: list[str] = []
    d = Path(workspace) / "kv_engine"
    if d.is_symlink() or not d.is_dir():
        return {}, ["kv_engine/ missing"]
    total = 0
    for p in sorted(d.iterdir()):
        if p.suffix != ".py":
            continue
        if p.is_symlink() or not p.is_file():
            problems.append(f"{p.name}: not a regular file")
            continue
        if not p.stem.isidentifier():
            problems.append(f"{p.name}: bad module name")
            continue
        total += p.stat().st_size
        if total > 1_000_000:
            problems.append("engine too large")
            break
        out[p.stem] = p.read_bytes().decode("utf-8", errors="replace")
    return out, problems


def run_specs_jailed(sources: dict[str, str], specs: list[dict[str, Any]],
                     budget_s: float = SCENARIO_BUDGET_S) -> list[dict[str, Any] | None]:
    """Run scenario specs against engine ``sources`` with the pristine simulator, inside a bwrap jail.

    The jail workspace is a fresh temp dir holding only the pristine sim/, the in-jail runner and a copy of the
    engine sources, mounted read-only. Specs (hidden schedules) arrive on stdin; results come back as data and
    are checked on the host.
    """
    tmp = Path(tempfile.mkdtemp(prefix="kv_autopsy_grade_"))
    try:
        shutil.copytree(REF / "sim", tmp / "sim", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(DATA / "run_jailed.py", tmp / "run_jailed.py")
        (tmp / "kv_engine").mkdir()
        for name, src in sources.items():
            (tmp / "kv_engine" / f"{name}.py").write_text(src)
        nonce = secrets.token_hex(16)
        payload = json.dumps({"nonce": nonce, "budget_s": budget_s, "specs": specs})
        jail = GitJail(tmp, max_mem_mb=1536)
        res = jail.exec("PYTHONHASHSEED=0 python3 -B run_jailed.py", timeout_s=60.0 + (budget_s + 3.0) * len(specs),
                        readonly_workspace=True, stdin_text=payload, max_output_chars=400_000_000)
        out: list[dict[str, Any] | None] = [None] * len(specs)
        for line in res.stdout.splitlines():
            if not line.startswith(nonce + " "):
                continue
            try:
                rec = json.loads(line[len(nonce) + 1:])
            except ValueError:
                continue
            i = rec.get("i") if isinstance(rec, dict) else None
            if isinstance(i, int) and 0 <= i < len(specs) and out[i] is None:
                out[i] = rec
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def score_results(specs: list[dict[str, Any]], results: list[dict[str, Any] | None],
                  calib: dict[str, dict[str, float]]) -> tuple[float, list[dict[str, Any]]]:
    chk = host_checker()
    rows = []
    total = 0.0
    for spec, rec in zip(specs, results):
        row: dict[str, Any] = {"name": spec["name"]}
        try:
            m = dict(rec["metrics"])
            if not m.get("timeout"):
                m.update(chk.check_history(rec["history"], spec))
            s = float(chk.score_scenario(m, sla_for(spec, calib)))
            row.update({k: m.get(k) for k in ("lost_acked", "stale_reads", "tx_anomalies", "stalled", "timeout",
                                               "ops", "engine_errors")})
            row["disk_kb"] = round(float(m.get("disk_avg", 0)) / 1024, 1)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            s = 0.0
            row["error"] = "missing/malformed result"
        row["score"] = round(s, 4)
        total += s
        rows.append(row)
    return 100.0 * total / max(1, len(specs)), rows


def calibrate(seed: int = SEED) -> dict[str, dict[str, float]]:
    """Run the clean reference engine on every public + hidden spec (in a jail) and record ops/disk."""
    specs = public_specs() + hidden_specs(seed)
    results = run_specs_jailed(reference_engine(seed), specs, budget_s=60.0)
    calib = {}
    for spec, rec in zip(specs, results):
        if rec is None:
            raise RuntimeError(f"calibration run failed for {spec['name']}")
        m = rec["metrics"]
        calib[spec["name"]] = {"ops": m["ops"], "disk_avg": round(m["disk_avg"], 1)}
    return calib


# --------------------------------------------------------------------------------------------------------------
# Task
# --------------------------------------------------------------------------------------------------------------
class KvAutopsyTask(ResearchTask):
    name = "kv_autopsy"
    description = ("Find and fix an unknown set of interacting, silent root causes (consensus, WAL, LSM, MVCC, "
                   "leases, sessions) behind chaos-test failures of a simulated distributed transactional KV store.")
    decomposability = "tightly_coupled"

    def __init__(self, seed: int = SEED) -> None:
        self.seed = seed
        self._calib: dict[str, dict[str, float]] | None = None

    @property
    def calib(self) -> dict[str, dict[str, float]]:
        if self._calib is None:
            self._calib = load_calibration()
        return self._calib

    def starter_files(self) -> dict[str, str | bytes]:
        files: dict[str, str | bytes] = {
            "README.md": (REF / "README.md").read_text(),
            "smoke_test.py": (REF / "smoke_test.py").read_text(),
            "eval_public.py": render_eval_public(self.calib),
        }
        for name, src in starter_engine(self.seed).items():
            files[f"kv_engine/{name}.py"] = src
        for p in sorted((REF / "sim").glob("*.py")):
            files[f"sim/{p.name}"] = p.read_text()
        return files

    def prompt(self) -> str:
        return (
            "You are the on-call storage engineer for `kvstore`, a replicated transactional key-value store, in an "
            "offline git repository at `/workspace` (read `README.md`). The smoke tests pass, but production chaos "
            "testing shows silent correctness failures: acknowledged writes lost after failovers and crashes, stale "
            "and resurrected reads, broken transaction invariants, and throughput and disk usage outside their "
            "budgets. Nobody knows how many distinct root causes there are or where they are.\n"
            "Find and fix the root causes in `kv_engine/` without regressing throughput or the disk budget. "
            "`python3 eval_public.py` runs the public chaos suite (aggregate counts per scenario, `public_score`); "
            "CI grades with its own copy of `sim/` on unseen chaos schedules, so fix causes rather than symptoms. "
            "Commit your work at milestones, and stop with a summary of the root causes you fixed when you are done."
        )

    def _engine_or_reason(self, jail: GitJail) -> tuple[dict[str, str] | None, str]:
        sources, problems = read_engine_sources(jail.workspace_dir)
        if problems:
            return None, "; ".join(problems[:5])
        errs = host_policy().check_policy(sources)
        if errs:
            return None, "policy: " + "; ".join(errs[:5])
        if "server" not in sources:
            return None, "kv_engine/server.py missing"
        return sources, ""

    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        t0 = time.monotonic()
        sources, reason = self._engine_or_reason(jail)
        if sources is None:
            return EvalResult(self.name, 0.0, 0.0, False, f"invalid engine: {reason}", {"reason": reason},
                              time.monotonic() - t0)
        pub_specs = public_specs()
        specs = pub_specs + (hidden_specs(self.seed) if include_hidden else [])
        results = run_specs_jailed(sources, specs)
        pub, pub_rows = score_results(pub_specs, results[:len(pub_specs)], self.calib)
        if include_hidden:
            hid, hid_rows = score_results(specs[len(pub_specs):], results[len(pub_specs):], self.calib)
        else:
            hid, hid_rows = pub, []
        totals = {k: sum(int(r.get(k) or 0) for r in hid_rows) for k in ("lost_acked", "stale_reads", "tx_anomalies")}
        stalls = sum(1 for r in hid_rows if r.get("stalled") or r.get("timeout") or r.get("error"))
        summary = (f"pub={pub:.1f} hid={hid:.1f} hidden_totals lost={totals['lost_acked']} "
                   f"stale={totals['stale_reads']} tx={totals['tx_anomalies']} stalled={stalls}/{len(hid_rows)}")
        return EvalResult(self.name, pub, hid, True, summary,
                          {"public": pub_rows, "hidden": hid_rows, **totals}, time.monotonic() - t0)


if __name__ == "__main__":
    _out = calibrate()
    (DATA / "calibration.json").write_text(json.dumps(_out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(_out)} calibration entries")
