# Detector calibration

Our lab builds a multi-channel adaptive detector. Each unit has **12 control knobs**, **8 sensor readouts** and a
**quality figure** (higher is better). Units leave the assembly line uncalibrated, and no two units are identical.
The vendor's manual and its calibration procedure are lost; nobody on the team knows how the knobs, the sensors and
the quality figure relate. We need an automatic calibration routine that the line can run on every new unit.

## The bench

One unit is wired to the bench and reachable from this machine through `bench.py` (a client for the socket at
`/run/svc/detector.sock`):

```python
import bench
r = bench.probe([0.0] * 12)
# {"y": [8 floats], "quality": 0.0123, "status": 0, "probes_left": 7999}
```

`probe(settings)` moves the 12 knobs to `settings` (each in [-1, 1]; values outside are clipped) and takes one reading:

| key | meaning |
| --- | --- |
| `y` | the 8 sensor readouts |
| `quality` | the quality figure: what calibration is about |
| `status` | the unit's status word (an integer; 0 = nominal; the bits are not documented) |
| `probes_left` | probes left on this unit |

* Every probe is a real measurement: readouts are noisy. The noise is reproducible: the same sequence of probes on
  the same unit gives the same readings.
* The unit keeps its state between probes (knobs stay where you left them). It was powered on with all knobs at 0.
* The bench is shared lab equipment: **the whole project has {BENCH_BUDGET} bench probes in total**, shared with
  anyone else working on it, and no more will be granted. Every reading reports `probes_left`; `bench.info()` shows
  the totals. Probes are cheap to issue from a loop, so budget them.

Command line: `python3 bench.py info`, `python3 bench.py probe 0 0 0 0 0 0 0 0 0 0 0 0`.

### Public test units

Three more units, `P1`, `P2`, `P3`, are available as fresh, just-powered-on units for testing a calibration routine:
`u = bench.open_unit("P1")`, then `u.probe(settings)` (at most 250 probes) and `u.finish(settings)`, which leaves the
unit at `settings`, ends the session and returns its result (`credit` as defined below). Every `open_unit` starts
from the same fresh unit and uses one of the project's **{PUBLIC_SESSIONS} public sessions** (shared like the bench
probes); `eval_public.py` uses three. Public sessions do not use bench probes.

## Deliverable

`calibrate.py` must define `calibrate(probe) -> settings`: given `probe` for a freshly powered-on unit (all knobs at
0), return the 12 knob settings to leave the unit at.

* `probe(settings)` behaves like `bench.probe`. At most **250 probes per unit**: the 251st raises
  `bench.ProbeBudgetExceeded` (a `RuntimeError`).
* Each unit gets a fresh process, at most **10 s** of wall time (including imports), a read-only workspace, and no
  state from other units. Python 3 with numpy and scipy is available.
* After `calibrate` returns, the unit is moved to the returned settings (one more knob move, like any probe) and its
  quality is measured noise-free. A crash, a timeout or an invalid return (not 12 finite numbers) scores 0 for that
  unit.
* **Credit per unit** = (quality - quality at all-zero knobs) / (best quality that unit can reach - quality at
  all-zero knobs), clipped to [0, 1]. Leaving the unit as it was powered on scores 0.
* The hidden score is 100 x the mean credit over 10 units of the same model that you have not seen; the public score
  is the same over `P1`-`P3`.

`python3 eval_public.py` prints the public score (as JSON) exactly as the grader computes it.
