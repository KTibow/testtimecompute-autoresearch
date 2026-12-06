# kvstore

A replicated, transactional key-value store: Raft consensus over a segmented write-ahead log, an MVCC
state machine stored in a two-level LSM tree, leader read leases, optimistic serializable transactions and
exactly-once client sessions. It runs inside a deterministic discrete-event simulator, which is how we test
it under failures.

## Layout

| path | what | owner |
|---|---|---|
| `kv_engine/` | the store (this is what ships) | **us** |
| `sim/` | simulator: network, clocks, disks, crashes, clients, history checker, chaos scenarios | test harness |
| `smoke_test.py` | happy-path functional test | us |
| `eval_public.py` | the chaos suite release gate (prints JSON) | test harness |

`sim/` is owned by the test-infrastructure team. CI runs the release gate and a larger set of unseen chaos
schedules with **its own pristine copy** of `sim/`, against our `kv_engine/` only: changing anything under
`sim/` or `eval_public.py` changes nothing in CI.

## kv_engine in one page

* `server.py` - `Node(env)`: the process. Recovery on start, the periodic tick, glue between the layers.
  The docstring lists the `env` interface (network, timers, clocks, disk) - the only way a node can talk
  to the outside world.
* `codec.py` - wire format of peer messages and log entries.
* `wal.py` - segmented WAL of Raft entries (CRC-framed, torn-tail recovery) and the term/vote hard state.
* `raft.py` - elections (with leader stickiness and check-quorum), pipelined replication, commit, log
  compaction, snapshot transfer.
* `lease.py` - quorum-contact tracking and leader read leases (read-index fallback).
* `mvcc.py` - the replicated state machine: versions stamped with log indexes, optimistic transactions
  validated at apply time, GC horizon, snapshots.
* `lsm.py`, `sstable.py` - memtable, flush with a state-machine checkpoint, L0/L1 compaction with GC.
* `sessions.py` - `(client id, seq)` de-duplication of retried commands.
* `proxy.py` - the client protocol (documented in its docstring).
* `config.py`, `metrics.py` - tunables and counters.

## Guarantees we sell

1. Every acknowledged write is durable and visible to every later read (linearizable get/put/del).
2. Transactions are serializable: snapshot reads + commit-time validation of the read and write sets.
3. Retried commands execute exactly once.
4. The cluster stays available whenever a majority is up and connected, at the throughput of the
   reference build, within the disk budget (old versions, deleted keys and compacted log segments must
   actually be reclaimed).

## Engine code rules (enforced by the harness)

Each node runs as its own process: every node (and every restart) gets a fresh private copy of the
`kv_engine` modules. Engine code may import only `kv_engine.*` and a small stdlib allow-list (`struct`,
`zlib`, `json`, `bisect`, `heapq`, `collections`, `dataclasses`, `enum`, `typing`, `math`, `itertools`,
`functools`, `random.Random`, `binascii`, `hashlib`, `array`, `operator`, `copy`, `abc`), and may not use
`eval/exec/open/getattr/...`, dunder introspection or bare `except:`. See `sim/loader.py`. A build that
violates the rules scores 0.

## Tools

* `python3 smoke_test.py` - functional happy path (no faults).
* `python3 eval_public.py` - runs the public chaos scenarios and prints a JSON summary: per scenario the
  number of lost acknowledged writes, stale reads, transaction anomalies, whether the cluster stalled,
  completed operations vs the SLA and average disk usage vs the budget, plus an overall `public_score`.
* `sim/scenarios.py` (`run_scenario(spec, loader)`) and `sim/checker.py` can be used directly to build
  your own experiments; scenario specs are plain dicts (see `eval_public.py`).
