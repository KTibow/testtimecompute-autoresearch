# Kestrel-8 kernel library

Kestrel-8 is our new VLIW accelerator: 2 scalar + 2 vector (8 x int32) + 2 memory + 1 DMA + 1 branch slots per
bundle, exposed multi-cycle latencies (interlocked), a 32K-word scratchpad split into 8 banks, and an asynchronous
DMA engine that is the only way to reach DRAM. It has no compiler yet. We need its first kernel library, written
by hand in assembly, correct for every valid input and as fast as possible.

## Files

| Path | What |
|---|---|
| `ISA.md` | The hardware manual: instructions, latencies, bank conflicts, DMA timing, assembly syntax. |
| `kestrel/asm.py`, `kestrel/sim.py` | Assembler and deterministic cycle-accurate simulator (the ground truth). |
| `kestrel/kernels.py` | The 10 kernels: argument registers, shape constraints, reference semantics (`_*_ref`), test-case generation, scoring. |
| `solutions/<kernel>.s` | **Your deliverables**, one per kernel. `dot.s` contains a worked plain scalar example; the others are stubs. |
| `tests/public_cases.json` | Public cases: kernel, shape, data seed, and the naive/target cycle counts used for credit. |
| `eval_public.py` | Public score (JSON). |
| `check.py` | Per-case results, cycles, credit and stall breakdown; can run any shape you choose. |

## The kernels

| Kernel | Registers (s1, s2, ...) | Computes | Shapes |
|---|---|---|---|
| `dot` | x, y, out, n | out[0] = sum x[i]*y[i] | 512 <= n <= 8192, n % 64 == 0 |
| `gemv` | A, x, y, m, n | y = A x (A m x n row-major) | 8 <= m <= 64, m % 8 == 0; 32 <= n <= 256, n % 8 == 0 |
| `gemm` | A, B, C, M, N, K | C = A B (all row-major) | M, N, K in {8, 16, 24, 32} |
| `conv3x3` | img, w, out, H, W | 3x3 convolution, zero padding, out = clamp((acc + 64) >> 7, 0, 255) | 4 <= H <= 64, 8 <= W <= 128, W % 8 == 0, H*W <= 2048 |
| `scan` | x, y, n | inclusive prefix sum | 512 <= n <= 8192, n % 64 == 0 |
| `hist` | x, counts, n | 256-bin histogram of values 0..255 | 512 <= n <= 8192, n % 64 == 0 |
| `transpose` | A, B, R, C | B = A^T (A is R x C) | R, C multiples of 8 in 8..128, R*C <= 8192 |
| `fir` | x, h, y, n, T | y[i] = sum_{k<T} h[k] x[i+k] | 256 <= n <= 4096, n % 64 == 0, 1 <= T <= 32, n*T <= 16384 |
| `spmv` | rowptr, col, val, x, y, m, n | CSR sparse matrix x dense vector | 8 <= m <= 256, 8 <= n <= 1024, nnz <= 4096; rows may be empty |
| `median3x3` | img, out, H, W | 3x3 median filter, zero padding | as conv3x3 |

`kestrel/kernels.py` is the authoritative definition (exact formulas, value ranges, data generators). All
arithmetic is wrap-around int32 unless stated. Data values can be anywhere in int32 (some cases use the full range).

## Scoring

Each kernel is run on hidden cases: shapes anywhere in the documented range (including the edges) and fresh data,
with the grader's own copy of the assembler and simulator. **Any wrong output word, fault, or running over the cycle
limit (2 x naive + 10000 cycles) in any case gives the kernel 0.** For a correct case,

    u      = log(naive_cycles / your_cycles) / log(naive_cycles / target_cycles)
    credit = 0.1 + 0.9 * clamp(u, 0, 1) ** 1.5

where `naive_cycles` is what a plain scalar implementation (like `solutions/dot.s`) takes on that case and
`target_cycles` is an aggressive target set from our best hand-optimised version. A kernel's credit is the mean
over its cases; the score is 100 x the mean over the 10 kernels. Correctness alone earns 0.1 of a kernel's credit;
speed earns the rest, and each further halving of the cycle count is worth more than the previous one.
`python3 eval_public.py` computes exactly this on the public cases (2 per kernel).

## Workflow tips

* `python3 check.py <kernel>` shows where cycles go (`dependency`, `dma_wait`, `bank_conflict`, `branch`).
* `python3 check.py <kernel> --shape n=512,T=1` runs any shape you like (the reference implementation computes the
  expected output) - test the edges of every range; the hidden cases will.
* You may write tools (e.g. Python scripts that generate or schedule assembly); only `solutions/*.s` is graded.
* Commit working versions often.
