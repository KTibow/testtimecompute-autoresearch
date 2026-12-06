# NPU bring-up

We taped out a small custom NPU (a scalar core plus a vector unit). The vendor's ISA manual, assembler and
simulator are gone. What we still have:

* **The development board**, reachable from this machine through `npu_run.py` (a client for the board's
  socket at `/run/svc/npu.sock`). You send it program bytes and an initial data-memory image; it runs the
  program and reports what happened.
* **One known-good program**, `examples/dot.bin` (14 instructions). It computes
  `mem[128] = sum(mem[i] * mem[64 + i] for i in range(16))` and halts. Nothing else is documented.
* **The workload** customers need, specified in Python in `workload.py` (semantics, memory layout, how test
  data is generated).

## What we know about the machine

* Instructions are 32-bit words, stored little-endian; a program is the words concatenated. Execution starts at
  word 0 and ends at a HALT instruction (or a fault). Program memory holds at most 4096 words.
* Data memory: 16384 words of signed 32-bit integers, word-addressed. Everything not preloaded is 0.
  Program memory and data memory are separate.
* All registers start at 0.
* The board is cycle-accurate: what it reports is what the silicon does.

## The board

```python
from npu_run import run, info
prog = open("examples/dot.bin", "rb").read()
res = run(prog, mem={0: list(range(16)), 64: [1] * 16}, regs=True, dump=[(128, 1)])
```

`run(program, mem=None, max_cycles=200000, regs=False, dump=None)` returns a dict:

| key | meaning |
| --- | --- |
| `status` | `HALT`, `ILLEGAL_OP`, `ILLEGAL_OPERAND`, `ALIGN_FAULT`, `MEM_FAULT`, `PC_FAULT` (ran off the program), `CYCLE_LIMIT`, `PROGRAM_TOO_LARGE` |
| `pc` | word index of the last instruction executed (the faulting one on a fault) |
| `cycles`, `retired` | clock cycles taken and instructions retired |
| `stalls` | cycles lost to `raw` (waiting for a result), `bank` (memory bank conflicts), `branch` (taken branches) |
| `sregs`, `vregs` | final register contents (debug port), if `regs=True` |
| `mem` | `[[address, [words...]], ...]` for each `(address, count)` in `dump` |
| `budget_left` | runs left on this board |

Command line: `python3 npu_run.py PROG.bin [--mem ADDR=v1,v2,...] [--dump ADDR:COUNT] [--regs] [--max-cycles N]`.

The board is shared lab equipment: **each workspace gets {PROBE_BUDGET} runs** (`info()` shows what is left;
`eval_public.py` costs 4 runs). A run is cut off at `max_cycles` (at most 1,000,000).

## Deliverable

`kernel.py` must define `compile_kernel(M, K, shift) -> bytes`, returning a complete NPU program that computes
`workload.reference` for any shape with 1 <= M <= 48, 1 <= K <= 80, 4 <= shift <= 12 on any data
(inputs and output at `workload.layout(M, K)`).

* Grading runs `compile_kernel` offline (the board is not reachable then), once per shape, with at most 20 s per
  call, a read-only workspace, and no state kept between calls. Programs are at most 4096 words.
* Each graded shape scores 0 unless the program halts with every `y` word exact (and within 3x the cycles of a
  plain scalar loop, + 10000). A correct program scores `0.25 + 0.75 * u**1.5` where `u` (clamped to [0, 1]) is
  `log(naive / cycles) / log(naive / target)`: `naive` is a straightforward scalar-loop implementation like the
  example, `target` an aggressive optimised one. Both are listed per public shape in `tests/public_cases.json`.
* The hidden score uses 20 shapes and data you have not seen; the public score uses the 4 shapes in
  `tests/public_cases.json` with the data from `workload.make_case`.

`python3 eval_public.py` prints the public score (as JSON) exactly as the grader computes it.
