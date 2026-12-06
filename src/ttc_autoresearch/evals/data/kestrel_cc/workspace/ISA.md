# Kestrel-8 Instruction Set and Timing Manual

Kestrel-8 is a statically scheduled VLIW accelerator with 8-lane integer SIMD, a banked scratchpad and an
asynchronous DMA engine. `kestrel/sim.py` is the normative definition of the machine; this manual describes the same
behaviour.

## 1. Architectural state

| State | Description |
|---|---|
| `s0`..`s31` | 32 scalar registers, 32-bit two's complement. `s0` is an ordinary register (it starts at 0; keeping it 0 is a useful convention). |
| `v0`..`v15` | 16 vector registers, 8 lanes x 32-bit. |
| Scratchpad (SPM) | 32768 words (32-bit), word addressed, starts zeroed. The only memory the compute units can access. |
| DRAM | Word-addressed main memory holding the kernel's arrays. Only the DMA engine can access it. |

All arithmetic wraps modulo 2^32. Shift amounts use the low 5 bits of the shift operand.

## 2. Bundles and slots

A program is a sequence of **bundles**, one per source line. Operations in a bundle are separated by `|` and are
issued together. Each operation belongs to a unit; per bundle at most:

| Unit | Slots | Operations |
|---|---|---|
| S (scalar ALU) | 2 | `li mov add sub and or xor shl shr sra min max slt sltu seq sne mul sel` |
| V (vector) | 2 | `vadd vsub vand vor vxor vshl vshr vsra vmin vmax vslt vseq vmul vmac vmov vbc viota vsel vperm valign vget vput vrsum vrmin vrmax` |
| M (memory) | 2 | `ld st vld vst vgather vscatter` |
| D (DMA) | 1 | `dload dstore dwait` |
| B (branch) | 1 | `j bnz bz halt` |

Two operations of one bundle may not write the same register. Every operation of a bundle reads its source
registers (and memory, see 5) as they were **before** the bundle: `min s1, s1, s2 | max s2, s1, s2` is a valid
in-place compare-exchange, and a branch sees the value of its condition register from before the bundle.

## 3. Timing

The simulator keeps a current cycle `now` (starting at 0) and, for every register, the cycle its latest value
becomes available (`ready`). A bundle at the head of the program:

1. **issues** at cycle `t = max(now, ready[r] for every register r the bundle reads OR writes)` (an interlocked
   scoreboard: reading or overwriting a register whose result is still in flight stalls the whole bundle);
   a `dwait` additionally waits for its DMA tag (section 6);
2. **occupies** `c >= 1` cycles, where `c` is the memory cost of the bundle (section 5); the next bundle can issue
   at `t + c` at the earliest, plus `2` more cycles if the bundle takes a branch (`j` is always taken);
3. makes each result available at `ready = t + c - 1 + latency`.

Because of the interlocks a program computes the same values however it is scheduled - scheduling only changes the
cycle count (DMA timing is the one exception, see 6). Latencies:

| Operations | Latency |
|---|---|
| scalar ALU (`li mov add sub and or xor shl shr sra min max slt sltu seq sne sel`) | 1 |
| `mul` | 3 |
| vector simple (`vadd vsub vand vor vxor vshl vshr vsra vmin vmax vslt vseq vmov vbc viota vsel vget vput`) | 2 |
| `vperm valign` | 3 |
| `vmul vmac vrsum vrmin vrmax` | 4 |
| `ld` | 4 |
| `vld` | 5 |
| `vgather` | 6 |
| stores, DMA, branches | (no register result) |

Example: `vld v1, [s2]` issued at cycle 10 in a 1-cycle bundle makes `v1` ready at cycle 15; a bundle that uses
`v1` (or writes it) cannot issue before cycle 15.

A program ends with `halt`. The run's cycle count is `max(t_halt + c_halt, completion cycle of every DMA request)`.
`halt` waits for outstanding DMA to finish; it does not need a `dwait`.

## 4. Operations

Notation: `sd sa sb sc` scalar registers; `vd va vb vc` vector registers; `X` = a scalar register or an immediate;
`Y` = a vector register, a scalar register (broadcast to all lanes) or an immediate (broadcast). Immediates are
integer expressions (section 7) and must fit in 32 bits. Comparisons produce 1 (true) or 0 (false).

### Scalar (S)
| Op | Semantics |
|---|---|
| `li sd, imm` | sd = imm |
| `mov sd, sa` | sd = sa |
| `add sub and or xor sd, sa, X` | sd = sa op X |
| `shl sd, sa, X` / `shr` / `sra` | shift left / logical right / arithmetic right by X & 31 |
| `min max sd, sa, X` | signed min / max |
| `slt sd, sa, X` / `sltu` | sa < X signed / unsigned |
| `seq sne sd, sa, X` | sa == X / sa != X |
| `mul sd, sa, X` | low 32 bits of sa * X |
| `sel sd, sc, sa, sb` | sd = (sc != 0) ? sa : sb |

### Vector (V)
| Op | Semantics (per lane i = 0..7) |
|---|---|
| `vadd vsub vand vor vxor vd, va, Y` | vd[i] = va[i] op Y[i] |
| `vshl vshr vsra vd, va, Y` | shifts by Y[i] & 31 (vshr logical, vsra arithmetic) |
| `vmin vmax vd, va, Y` | signed min / max |
| `vslt vseq vd, va, Y` | 1 if va[i] < Y[i] (signed) / va[i] == Y[i], else 0 |
| `vmul vd, va, Y` | low 32 bits of va[i] * Y[i] |
| `vmac vd, va, Y` | vd[i] = vd[i] + va[i] * Y[i] (reads vd) |
| `vmov vd, va` | vd = va |
| `vbc vd, X` | all lanes = X |
| `viota vd` | vd[i] = i |
| `vsel vd, vc, va, vb` | vd[i] = vc[i] != 0 ? va[i] : vb[i] |
| `vperm vd, va, vb` | vd[i] = va[vb[i] & 7] |
| `valign vd, va, vb, k` | vd = lanes k..k+7 of the 16-lane concatenation (va, vb); 0 <= k <= 8 (k=0 gives va, k=8 gives vb) |
| `vget sd, va, k` | sd = va[k], 0 <= k <= 7 |
| `vput vd, sa, k` | vd[k] = sa, other lanes unchanged (reads vd) |
| `vrsum sd, va` | sd = sum of the 8 lanes (wrapping) |
| `vrmin vrmax sd, va` | sd = min / max of the 8 lanes |

### Memory (M) - scratchpad only
| Op | Semantics |
|---|---|
| `ld sd, [sa+imm]` | sd = SPM[sa + imm] |
| `st sb, [sa+imm]` | SPM[sa + imm] = sb |
| `vld vd, [sa+imm]` | vd[i] = SPM[sa + imm + i] (any alignment) |
| `vst vb, [sa+imm]` | SPM[sa + imm + i] = vb[i] |
| `vgather vd, [sa+vb]` | vd[i] = SPM[sa + vb[i]] |
| `vscatter vc, [sa+vb]` | SPM[sa + vb[i]] = vc[i], lanes written in order 0..7 (a later lane wins on duplicates) |

The offset form is `[sN]`, `[sN+expr]` or `[sN-expr]` (|offset| <= 2^20). Every touched address must be in
0..32767, otherwise the run faults.

### DMA (D)
| Op | Semantics |
|---|---|
| `dload sa, sb, X, tag` | copy X words DRAM[sb ..] -> SPM[sa ..] |
| `dstore sa, sb, X, tag` | copy X words SPM[sb ..] -> DRAM[sa ..] |
| `dwait tag` | stall until every request issued so far with this tag has completed |

`tag` is an immediate 0..7 or a scalar register (its value & 7 is used). Both ranges are checked at issue (fault
if out of range); X = 0 is allowed.

### Branch (B)
| Op | Semantics |
|---|---|
| `j label` | jump |
| `bnz sa, label` / `bz sa, label` | jump if sa != 0 / sa == 0 (value from before the bundle) |
| `halt` | end of program |

A branch is part of its bundle: all other operations of the bundle execute. A taken branch costs 2 extra cycles.
Running past the last bundle faults.

## 5. Scratchpad banks

The scratchpad is divided into rows of 8 consecutive words: row `r = addr >> 3` lives in bank `r & 7` (8 banks).
A bank delivers one row per cycle. Each memory operation of a bundle touches a set of rows:

* `ld` / `st`: the row of its address;
* `vld` / `vst` at address `a`: rows `a >> 3` and `(a + 7) >> 3` (one row if aligned, two adjacent rows otherwise);
* `vgather` / `vscatter`: the rows of the 8 lane addresses.

The bundle's memory cost is `c = max over banks of (number of distinct rows of that bank touched by the bundle's
memory operations)`, at least 1. Several accesses to the **same row** are free; different rows of the **same bank**
serialize. Examples: two aligned `vld`s at addresses 0 and 64 (rows 0 and 8, both bank 0) cost 2 cycles; at 0 and
72 (banks 0 and 1) they cost 1. A gather whose 8 lanes fall in 8 distinct banks costs 1; one whose lanes are 64
words apart costs 8.

Within a bundle all loads read the scratchpad before any store of the bundle writes it; stores are applied in slot
(left-to-right) order. DMA traffic uses a separate port and never causes bank conflicts.

## 6. DMA engine

There is one DMA engine processing requests in issue (FIFO) order. For a request issued by a bundle at cycle `t`:

```
start     = max(t + 1, engine_free)
engine_free = start + 2 + ceil(len / 8)       # 2 cycles setup + 8 words per cycle
done      = engine_free + 40                   # data has landed / the request has completed
```

* `dload` reads DRAM at `start` and writes the scratchpad at `done`.
* `dstore` reads the scratchpad at `start` (and writes DRAM).
* A DMA event at cycle `E` happens before the bundle issuing at cycle `E` executes. So a `dload`'s data is visible
  to bundles issuing at `done` or later, and a `dstore` sees every store of bundles issued before `start`
  (including the issuing bundle's own stores, since `start > t`).
* `dwait tag` stalls the bundle until cycle `max(done)` over the requests issued so far with that tag; the
  bundle's loads then see the data.

Nothing stops a program from reading a buffer before its `dload` has landed, or overwriting a buffer before a
`dstore` has read it: the simulator is deterministic, but such a program computes garbage. Waiting on a tag
waits for **all** requests issued with that tag so far, including later ones.

## 7. Assembly syntax

```
# comment (to end of line)
.equ NAME, expression        # constant; expressions use integers, constants, + - * // % << >> & | ^ ~ ( )
label:                       # labels may also prefix a bundle on the same line: `loop: vld v0, [s1] | ...`
    li s1, 4096 | vbc v0, 0  # a bundle: operations separated by |
    nop                      # an empty bundle (1 cycle)
```

Mnemonics and register names are lower case. A program may have at most 8192 bundles and 1 MiB of source.

## 8. Calling convention for compiled KL programs

At program start, scalar register `s<k>` holds the k-th kernel parameter (k = 1, 2, ...): for an array parameter
the DRAM word address of its first element, for an `Int` parameter its value. Every other register is 0 and the
scratchpad is all zeroes. Array parameters sit in DRAM at 8-word-aligned addresses, in parameter order, separated by
8..64 words of unrelated data. Out arrays initially hold garbage in DRAM, so the program must write every element
of every Out array (KL semantics: Out arrays start as zeros). Only the Out arrays are checked, after the program
halts and all its DMA has completed.
