# KL compiler for Kestrel-8

Kestrel-8 is our new VLIW accelerator: per bundle 2 scalar + 2 vector (8 x int32) + 2 memory + 1 DMA + 1 branch
slots, exposed multi-cycle latencies (interlocked: a bad schedule is slow, never wrong), a 32K-word scratchpad split
into 8 banks, and an asynchronous DMA engine that is the only way to reach DRAM. Our users write kernels in **KL**,
a small loop language (`LANGUAGE.md`), and `compile.py` turns them into Kestrel-8 assembly.

The current compiler (`cc/`) is correct but naive: it copies every input array into the scratchpad and waits for all
of it, then runs plain scalar code with one operation per bundle, then copies the outputs back. We need an
optimising compiler: **every** KL program must still compile to exactly correct code, and the code should run in as
few cycles as possible.

## Files

| Path | What |
|---|---|
| `LANGUAGE.md` | The KL language. |
| `ISA.md` | The hardware manual: instructions, latencies, bank conflicts, DMA timing, assembly syntax, calling convention. |
| `compile.py` | The compiler's command-line interface (see below). |
| `cc/` | The compiler (starter version: `cc/codegen.py`). |
| `kestrel/asm.py`, `kestrel/sim.py` | Assembler and deterministic cycle-accurate simulator (the ground truth). |
| `kestrel/lang.py` | KL parser/checker and reference interpreter (the semantics). |
| `kestrel/harness.py` | Test-case construction (input data, DRAM layout, registers), running, checking and scoring. |
| `programs/*.kl` | Public example programs, representative of what our users write. |
| `tests/public_cases.json` | Public cases: program, data seed, and the naive/target cycle counts used for credit. |
| `eval_public.py` | Public score (JSON). |
| `check.py` | Per-program results, cycles, credit and stall breakdown; can also run any KL file you write. |

## The compiler interface

The grader runs exactly

    python3 compile.py <program.kl> <output.s>

from the repository root, on a **read-only** checkout of your final commit (write temporary files only under
`/tmp`), once per program, with no network. Limits: 20 seconds per program and 300 seconds for all programs of a
grading run (about 60 programs); at most 1 MiB of assembly and 8192 bundles. The grader then assembles and simulates
`output.s` with its own copy of `kestrel/`. Python 3.12 with numpy is available.

## Scoring

Your compiler is graded on **hidden programs**: other programs of the kinds in `programs/` (different loop bodies,
shapes - often not multiples of 8 - and value ranges) with hidden input data. For each program:

* any wrong output word, a simulator fault, running over the cycle limit (2 x naive + 10000 cycles), or no
  assembly at all gives **0** for that program;
* a correct program earns `0.1 + 0.9 * clamp(u, 0, 1) ** 1.5` with
  `u = log(naive_cycles / your_cycles) / log(naive_cycles / target_cycles)`,

where `naive_cycles` is what the starter compiler's code takes and `target_cycles` is an aggressive target from our
best optimising compiler. The score is 100 x the mean over programs. Correctness alone earns 0.1 per program; speed
earns the rest, and each further halving of the cycle count is worth more than the previous one. The starter
compiler scores 10. `python3 eval_public.py` computes exactly this on the public programs.

## Workflow tips

* `python3 check.py` shows every public program's cycles, credit and where cycles go (`dependency`, `dma_wait`,
  `bank_conflict`, `branch`); `python3 check.py matmul_1 --asm` also prints the assembly.
* `python3 check.py --file my_test.kl --seed 3` compiles and runs any KL program (expected outputs from the reference
  interpreter, random inputs within the declared ranges). Hidden programs are not the public ones: write your own
  test programs, including awkward shapes and edge cases, and test them.
* Commit working versions often.
