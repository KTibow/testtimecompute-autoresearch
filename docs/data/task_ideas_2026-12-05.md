# Candidate swarm-benchmark tasks: sampling report and ranked shortlist

Date: 2026-12-05. Constraints applied: real "do this, make no mistakes" work; a single agent plateaus below the ceiling after about 1 h; the score climbs through many independently checkable parts; the work splits so parallel gains add up; it can't be recited in one go; it runs offline (Python 3.12 stdlib + numpy, gcc/as/ld) with objective automatic grading.
Excluded as already considered: jq, CommonMark, SQLite/sqllogictest, RISC-V/riscv-tests, novel internal spec, R7RS Scheme, messy data sweep, C compiler. Also skipped as near-duplicates of existing repo tasks: static recompilation/decompilation (reverse_engineer_v3) and superoptimisation.

How to read the headroom ratings. They are calibrated against the reference points given: CommonMark took 15 min (~650 cases, well-known algorithm); the SQL engine took 20 min; jq plateaued at 90-93% after 1 h. A task needs either (a) a long tail of rarely-memorised behaviour much bigger than jq's, or (b) enough breadth that one agent can't cover it in its time budget, which is where swarms should win. I mark which of the two each candidate relies on. Breadth-only headroom is honest headroom for a swarm-vs-single comparison, but it measures throughput more than insight.

---------------------------------------------------------------------------

## 1. Sampling methods: what I did and what worked

| Method | What I actually did | Yield |
|---|---|---|
| GitHub public `/events` firehose | Read the user's scanner (`packages/scanner/src/github.ts`): it walks `/repositories` by id range, brackets the window with search, and hydrates via GraphQL. GraphQL is a POST, so I stayed with GET: I polled `/events` (3 pages x ~100 polls, about 10 min) and got 13.7k unique events across 9.3k repos. Only about 1.9k events carry text (PR or issue titles, repo descriptions); keyword hits numbered about 110. | **Low signal for concrete tasks, useful for themes.** Most events are private-ish app work and agent-driven issue trackers (e.g. "T035: Implementar ...", "EP-013-S06"). Themes seen: clean-room "pure Rust" rewrites (GTK office suite with a spreadsheet, RustGIS, PdfCraft, a DAW, a Crystal-Reports clone, SolidCraft CAD), "Rust kernels for L-moments/CDF" in climate_indices (numerical library ports), "Excel-like financial models calculated the same every time", an AWS local emulator, Delta Lake in Rust, 86Box, game recomp launchers. |
| GitHub search API (GET), repos created after 2026-10-01 with 20+ stars, 18 description queries | "port of", "rewrite of", "in rust compatible", "from scratch", "emulator", "drop-in replacement", "interpreter", "decoder", "conformance", ... | **Best source of "what people really swarm right now"**: there is a flood of AI-assisted static-recompilation game ports (dozens with 300-2600 stars, and an `awesome-rea` list "with how each project verifies correctness"), `pingdotgg/ts-rust` (a Rust port of tsc), a Redis/Valkey-compatible DB, `gash` (a bash-compatible shell from scratch), `j8` (a JS engine from scratch in Rust), `popso` (an LP/MILP solver from scratch), a B-rep kernel port (solidcore, a "Rust port of SMLib"), Ceph rewritten in Rust, "clean room recreation of Auth0/Salesforce with 1:1 parity", vibeOS/ferrite (Linux-ABI kernels by LLMs). These map onto test-suite-graded tasks: shell → Oils spec, JS engine → test262, spreadsheet → IronCalc, GIS → PROJ gie, LP → Netlib, recomp → CPU single-step tests and disassembler. |
| Hacker News Show HN (Algolia API), 2026, points > 40 | Queries: test suite, conformance, port, from scratch, compatible, emulator, spec, rewrite | **Good signal-to-noise.** "Xmloxide: an agent-made Rust replacement for libxml2" (conformance-driven), "Woxi: Mathematica reimplementation", "I ported Tree-sitter to Go", "Nobie: an Excel-compatible runtime for agents", "KiviDB Redis-compatible", "Firenook: Firebase emulators in Rust", "One Human + One Agent = One Browser From Scratch", "NES Contra ASM→C→Wasm", "Mojibake: low-level Unicode library in C". These led to tree-sitter, XML/XPath, spreadsheet and Unicode candidates. |
| arXiv API (export.arxiv.org, recent-first) | About 18 queries on long-horizon, from scratch, multi-agent SWE, conformance, Commit0, FrontierSWE, ALE-Bench, PaperBench | **Good for design patterns, weak for new suites.** Relevant 2026 items: *SWE-sweep* (a codebase with many concurrent real bugs, fix as many as possible), which decomposes and grades gradually and became candidate 14; *E2E-SWE* (186 whole-repo tasks with hidden tests); *ProgramGen* (forward/reverse engineering environments from repos); *Multi-step SWE*; *When Requirements Interact*; *AsynCodeBench* and *Effective Strategies for Asynchronous SWE Agents* (multi-agent SWE); *SwarmBench*; *A Case Study on Emergent Cheating ... in Autonomous Research Swarms* (relevant to grader hardening); and *Long-Horizon Scaling: Stalls Predict When, Headroom Predicts How Much* (FrontierSWE plus AutoLab: restarting after an agent quits adds 3.5-4.4 points), which is directly relevant to the restart arm. Older anchors: Commit0, ALE-Bench, PaperBench, RE-Bench. |
| Conformance and test-suite catalogs (from memory, then checked with `gh api` trees, licences and counts) | Wasm spec tests, test262, YAML suite, JSON-Schema suite, toml-test, html5lib/WPT, harfbuzz shape tests, PROJ gie, Boost.Math data, SingleStepTests, Wycheproof, PCRE2 testdata, Oils spec, QT3, resvg, IronCalc, Unicode UCD tests | **Highest yield of gradable candidates.** Most of the top 10 come from here, but the firehose, HN and search told me which of them people actually want built. |

Bottom line on methods: **catalog for gradability, plus GitHub search and HN for demand.** The raw `/events` firehose was the weakest method: event payloads are thin (PushEvents no longer carry commits; only titles and descriptions are usable), and most traffic is application CRUD. Polling and then hydrating repos via `/repos/{name}` (GET), or the user's `/repositories` walk with GraphQL hydration, would raise the yield but mostly confirms the same themes.

Host tools that make reference generation easy (checked): `node`, `soffice`/`libreoffice`, `objdump`/`as` (binutils 2.44), `bash`, `dash`, `busybox`, `mawk`, `perl`, `ffmpeg`, `zstd`, `xz`, `bc`, `make`, `git`. Not present: wabt, tclsh, java, proj, harfbuzz utilities, redis, lua, xmllint. numpy is not installed on this host Python. Note that sandbox images containing `objdump`, `bash` and so on need these tools masked in the grading jail, as is already done for jq/cmark.

---------------------------------------------------------------------------

## 2. Ranked candidates

The legend for each candidate: **What** / **Why people swarm it** / **Grading** / **Offline** / **Headroom and recitation** / **Build effort**.

### 1. JavaScript engine graded on held-out test262 (ES5.1 core plus selected ES2015+ built-ins)
- **What:** a JS interpreter in Python (or C via gcc) that runs test262 files with the standard harness (`assert.js`, `sta.js`, `propertyHelper.js`, `compareArray.js`).
- **Why swarm:** "JS engine from scratch" is a live genre (j8 in Rust in the search sample, "Ant – a JavaScript runtime" on HN, Boa, Brimstone, Kiesel), and test262 pass rate is the scoreboard everyone uses. Work splits naturally by `test/built-ins/<Object>` (64 built-in directories) and `test/language/<feature>`.
- **Grading:** tc39/test262, BSD-3. About 50k tests in total; a filtered subset (drop Intl402, Temporal, Atomics/SAB, modules/async if wanted, and anything gated by unsupported `features:`) still leaves roughly 15-25k. Hold out a random 50% per directory. Pass/fail per test, from YAML front-matter (`negative: phase/type`, `flags: onlyStrict/noStrict/raw/async`).
- **Offline:** yes. The suite is about 100 MB and the filtered subset under 20 MB. Mask `node` in the jail. Runtime matters: a Python tree-walker running about 10k small tests needs parallel grading and a per-test timeout.
- **Headroom and recitation:** **very high, from the long tail.** A strong model can recite a working ES5 interpreter in under an hour, but test262 checks property descriptors, `length`/`name` of every built-in, abstract-operation ordering (ToPrimitive call order, observable getter counts), Proxy/Reflect invariants, Symbol.species, RegExp (if included), Date parsing, and early errors. Mature engines took years to reach 90%+. I'd expect a single agent at about 40-65% of a broad subset after 1-2 h, with steady gains per built-in afterwards.
- **Build effort:** medium (about 1 day): the front-matter parser, includes, strict/non-strict double-runs, `$DONE` async handling (or exclude async), held-out split and timeouts.

### 2. OpenType text shaper ("port HarfBuzz") graded on HarfBuzz's own shaping tests
- **What:** given a font file, Unicode codepoints and options, output the shaped glyph sequence (glyph names or ids, clusters, advances, offsets) in HarfBuzz's `hb-shape` format.
- **Why swarm:** this is literally rustybuzz/HarfRust: real multi-year ports validated on exactly these tests. It splits by table parsing (cmap/GDEF/GSUB/GPOS/morx/kerx/trak/fvar/avar/HVAR), by lookup type (GSUB 1-8, GPOS 1-9), and by script shaper (Arabic joining, Indic, Khmer, Myanmar, USE, Hangul, Thai, Hebrew, AAT).
- **Grading:** harfbuzz/harfbuzz `test/shape/data/{in-house,aots,text-rendering-tests}/tests/*.tests` (321 files, several thousand lines, 606 fonts in the tree). HarfBuzz is "Old MIT"; the test fonts carry mixed licences (mostly OFL or test-only; check before redistributing). Each line is `font;options;codepoints;[expected]`, compared exactly per line. Keep only lines that use `--font-funcs=ot` behaviour, or that need no FreeType.
- **Offline:** yes (pure parsing of binary fonts with `struct`; no rasteriser needed).
- **Headroom and recitation:** **very high, from both the tail and breadth.** Nobody can recite the USE/Indic reordering state machines, GPOS mark attachment chains, AAT state tables, or variation-delta advances. Simple Latin cmap+hmtx lines pass early, ligatures and kerning next, then complex scripts, so progress is very gradual. Risk: a single agent may stall at 20-40% after hours, which leaves plenty of room above.
- **Build effort:** medium. Parse the `.tests` format and options (`--features`, `--direction`, `--script`, `--language`, `--variations`, `--cluster-level`, `--no-glyph-names`, `--no-positions`, `--ned`), then pick and freeze the subset. A host `hb-shape` isn't needed because the expected outputs are in the files.

### 3. Excel-compatible formula engine graded on Excel-authored workbooks (IronCalc) plus LibreOffice-generated extras
- **What:** given an .xlsx with the cached values stripped, compute every formula cell (parser, references, ranges, defined names, dynamic arrays/spill, about 300-400 functions).
- **Why swarm:** firehose and HN demand ("Nobie: Excel-compatible runtime for agents", "forge: financial models calculated the same every time", the pure-Rust office suite with a spreadsheet, IronCalc, HyperFormula, formulajs). Splits by function category: DATABASE 4, DATE_AND_TIME 26, ENGINEERING 8, FINANCIAL 32, INFORMATION 11, LOGICAL 15, LOOKUP 23, MATH 38, STATISTICAL 53, TEXT 26 test workbooks.
- **Grading:** ironcalc/IronCalc `xlsx/tests/calc_tests/**.xlsx` (253 workbooks, Apache-2.0). Cached `<v>` values are ground truth; I believe they were authored in Excel, which should be verified per file. Score per formula cell, with a numeric tolerance of about 1e-9 relative (Excel shows 15 significant digits) and exact match for strings and errors. `soffice --headless --convert-to` on the host can cheaply generate more held-out workbooks, with a noted Excel-vs-LibreOffice divergence risk.
- **Offline:** yes (`zipfile` plus `xml.etree`).
- **Headroom and recitation:** **high, from both breadth and tail.** Each function is "known", but the exact Excel behaviour isn't: the 1900 leap-year bug, DATEDIF/YEARFRAC bases, ODDFPRICE/ODDLYIELD, XIRR convergence, inverse distributions (BETA.INV, T.INV, F.INV), criteria matching with wildcards, implicit intersection, error precedence, number-to-text formatting in TEXT(), and array broadcasting. Strongly parallel. Expect a single agent to plateau well below 100% simply on coverage.
- **Build effort:** low-medium: strip values, build the hidden split per category, and write a comparator.

### 4. Cartographic projection library ("port PROJ") graded on PROJ's `gie` test files
- **What:** a Python/numpy (or C) engine that parses PROJ strings and pipelines (`+proj=pipeline +step ...`) and runs forward and inverse transforms.
- **Why swarm:** proj4js, proj4rs and "RustGIS in pure Rust" (firehose) are real ports. It splits by projection: about 164 distinct `+proj=` operations appear in just five gie files, plus Helmert, Molodensky, cart, axisswap, unitconvert and deformation.
- **Grading:** OSGeo/PROJ `test/gie/*.gie` (MIT/X). `builtins.gie` alone has 2,184 `accept/expect` checks, and the other gie files about 200 more. Each check has a per-operation `tolerance`. Drop grid-dependent files (gridshift, tinshift, geotiff_grids, epsg_grid, nkg, defmodel), or ship small grids. Hold out by operation or by check.
- **Offline:** yes; the suite is tiny.
- **Headroom and recitation:** **high, mostly breadth plus a precision tail.** Common projections (tmerc, merc, lcc, aea, stere, utm) are recitable from Snyder, but about 150 exotic ones (Spilhaus, Peirce quincuncial, Adams hemisphere, Guyou, interrupted Goode, isea, ...) are not. Many have ellipsoidal and inverse forms with mm tolerances, plus `expect failure errno ...` cases. Gradual per projection.
- **Build effort:** low-medium: a gie parser (operation/tolerance/accept/expect/roundtrip/direction/ignore) and a frozen subset.

### 5. Special-functions library ("port Boost.Math / scipy.special") graded on Boost's high-precision test data
- **What:** implement about 60-100 special functions: gamma family, incomplete gamma and beta with their inverses, Bessel J/Y/I/K and spherical, Airy, elliptic integrals (Carlson plus Legendre forms), zeta, expint, digamma/polygamma, Lambert W, Owen's T, 1F1/2F1 subsets, orthogonal polynomials, non-central distributions.
- **Why swarm:** numerical kernels get ported to new languages constantly (the climate_indices "Rust native kernels for ... CDF" issue in the firehose, scipy's xsf, JAX gaps, Rust and Mojo special crates). Perfectly parallel by function family.
- **Grading:** boostorg/math `test/*.ipp` (168 data files, Boost Software License). These are tables of (args, high-precision value) computed with multiprecision. Score per point as pass if relative error is within a tolerance (e.g. 1e-13, or N ulp), optionally with partial credit by log-error.
- **Offline:** yes; numpy allowed. Exclude functions the stdlib already has (`math.gamma`, `lgamma`, `erf`) or keep them as freebies.
- **Headroom and recitation:** **high, from the tail.** The textbook series and continued fractions are recitable and pass the easy regions. The hard regions (large order and argument Bessel, transition zones, ibeta/ibeta_inv tails, cancellation near roots of Y_n, huge-parameter igamma) are what took Cephes and Boost years. A single agent likely gets 60-80% of points fast, then grinds.
- **Build effort:** low: parse `.ipp` into JSON and pick the function and argument conventions.

### 6. bash-compatible shell graded on the Oils spec tests (bash on the host as reference)
- **What:** a POSIX/bash shell in Python (or C), run as `impl -c '...'` or with a script file.
- **Why swarm:** `gash` ("bash-compatible shell from scratch in Rust", firehose), brush, yash and Oils itself. It splits by spec file (expansion, quoting, here-docs, arithmetic, arrays, assoc arrays, `[[`, case/glob, printf/read/echo builtins, traps, `set -e`/errexit, redirects, functions, aliases).
- **Grading:** oils-for-unix/oils `spec/*.test.sh` (223 files, roughly 20-30 cases each, so about 4-5k cases, Apache-2.0). Each case has `## stdout`, `## status` and per-shell `## OK bash`/`N-I` annotations. Regenerate the expected values by running host `bash` (pinned version) so the oracle is "what bash does". Pass/fail per case.
- **Offline:** yes. Jail needs: no bash/dash/busybox/zsh/python `subprocess` escape to real shells, but keep a few coreutils the tests call (`cat`, `od`, `tr`, `env`, `printf` binary). Cases that depend on job control or `/dev/tty` should be excluded.
- **Headroom and recitation:** **high, from the tail.** A model can write a shell that passes the basics in 30 min, but bash expansion ordering, word splitting with IFS edge cases, nested quoting in `${x//pat/rep}`, `set -e` rules, here-doc variants, arithmetic corner cases and `printf %q` keep many cases red. I'd estimate a single agent at 50-70% after an hour, with feature files that decompose well.
- **Build effort:** medium: a parser for the `sh_spec` format plus regeneration of expectations via bash.

### 7. objdump-exact x86-64 disassembler (optionally plus the inverse GNU-as-exact assembler)
- **What:** bytes in, objdump-style lines out (`objdump -D -b binary -m i386:x86-64`, AT&T or `-M intel`).
- **Why swarm:** disassemblers are rewritten constantly (Zydis, iced-x86, yaxpeax, capstone ports), and the static-recomp wave in the firehose needs them. It splits by opcode map: legacy 1/2/3-byte, x87, VEX (AVX/AVX2/FMA/BMI), EVEX (AVX-512 with masking, broadcast, rounding and disp8*N compression), AMX, APX/REX2, and objdump's prefix and `(bad)` quirks.
- **Grading:** a reference implementation on the host (binutils 2.44, checked; e.g. `62 f1 7d 48 58 44 24 01` gives `vaddpd 0x40(%rsp),%zmm0,%zmm0`). Generate a public dev corpus and a held-out corpus by sampling instruction encodings stratified by opcode map, with random operands, prefixes and some invalid bytes. Score per instruction (exact text after whitespace normalisation). Unlimited fresh test data and no licence issue.
- **Offline:** yes. Mask objdump/libopcodes/gdb/llvm-objdump in the jail.
- **Headroom and recitation:** **high, from breadth plus tail.** Legacy integer opcodes are recitable and give a quick 30-50%. AVX-512 operand forms, disp8 scaling, `{sae}`/`{rn-sae}`, mask registers, x87 and SSE edge cases, and objdump's exact spelling (e.g. `data16`, `rex.W` leftovers, `bnd`/`notrack`) are not. Very smooth curve; cheap and robust to build. The weakness is that the "spec" is partly a quirk-match rather than a standard; you could grade on Intel syntax only to reduce arbitrariness.
- **Build effort:** low (a generator script plus the reference).

### 8. WebAssembly 3.0 interpreter graded on held-out spec `.wast` scripts
- **What:** WAT text parser, binary decoder, validator and interpreter covering MVP, SIMD, GC, exceptions, tail calls, memory64, multi-memory and function references. The agent provides a `.wast` command runner exposed through a narrow protocol, and the grader holds the expected results.
- **Why swarm:** many runtimes are being written (wasmsand-rt seen in the firehose; wasmi, wasm3, wazero ports). It splits by proposal and instruction family; SIMD alone has hundreds of ops.
- **Grading:** WebAssembly/testsuite (Apache-2.0; 293 core `.wast` files plus `proposals/` for threads, wide-arithmetic, custom-page-sizes, ...). Score per assertion (`assert_return`, `assert_trap`, `assert_invalid`, `assert_malformed`, `assert_exhaustion`), weighted per file. Hold out about 50% of files.
- **Offline:** yes. No wabt is needed if the agent implements WAT; the grader only needs an S-expression splitter and the NaN-pattern comparison.
- **Headroom and recitation:** **medium-high.** A Wasm 1.0 interpreter is quite recitable (I'd expect 70%+ of MVP files within an hour). The headroom is in SIMD lane semantics, GC subtyping and casts, EH, validation corner cases and `assert_malformed` text and binary quirks. If MVP-only, rank this much lower.
- **Build effort:** medium: grader-side wast command extraction plus the anti-cheat protocol (the agent must not see the expected values of hidden files).

### 9. GNU coreutils parity ("uutils-style") via differential testing against host coreutils
- **What:** a multi-call Python (or C) binary implementing about 40 text utilities with GNU-identical stdout, stderr and exit code: sort, join, uniq, comm, cut, paste, tr, fold, fmt, pr, nl, expand/unexpand, od, numfmt, printf, seq, factor, date (format and `-d` parsing), csplit/split, head/tail, wc, tac, base32/64, basenc, cksum/sum/md5sum, shuf with `--random-source`, test/expr.
- **Why swarm:** uutils/coreutils is the canonical real swarm-port, and its headline metric is "GNU test suite pass rate". One utility per agent decomposes perfectly.
- **Grading:** the reference is the host GNU coreutils. Generate held-out invocations from option grammars and random fixtures under `LC_ALL=C`, `TZ=UTC` and a fixed `--random-source`, then compare all three streams. The GNU test suite (GPL) could be reused, but differential testing is simpler and licence-free.
- **Offline:** yes; grade in a jail with no coreutils on PATH, Python only.
- **Headroom and recitation:** **medium-high, mostly breadth.** Each tool's basics are recitable; exact GNU behaviour (sort `-k` with `-t -b -n -g -h -M -V` interplay and `--debug`, `date -d` grammar, `pr` pagination, `fmt` line-breaking cost model, `numfmt` rounding, `od` formats, error-message wording) is long. Mostly a coverage race, which is what the swarm arm should win.
- **Build effort:** medium: the invocation generator per tool is the main work.

### 10. CPU cores vs SingleStepTests (Intel 8088 plus 80386 real mode plus Motorola 68000), hardware-generated
- **What:** per-instruction state-transition emulators: given initial registers and RAM, execute one instruction and match the final state, including undefined flags. Optionally match bus cycles.
- **Why swarm:** emulator authors use exactly these suites. The static-recomp ports dominating the GitHub sample need such cores. Splits by opcode file (hundreds per CPU).
- **Grading:** SingleStepTests/8088 (MIT, 2 GB repo, still being updated), /80386 (MIT per LICENSE, `v1_ex_real_mode/*.MOO.gz`), /m68000 (MIT). Sample about 200-500 cases per opcode file and hold out half of the files or cases. Score is the mean over opcode files.
- **Offline:** yes (data subset about 50-200 MB).
- **Headroom and recitation:** **medium-high, from the tail.** Distinct from RISC-V in messiness: undefined flags after MUL/DIV/AAA/AAS/DAA/shifts by large counts, divide-error exception frames, string ops with REP plus segment overrides, the 386 operand/address-size prefixes in real mode, and 68000 address-error and bus-error stack frames, BCD ops, MOVEM, DIVS overflow flags. The documented behaviour is recitable (about 70-85% fast); undocumented hardware behaviour has to be inferred from the public half of the data, which is good empirical "research" work.
- **Build effort:** low (JSON and MOO readers plus sampling). The MOO binary format for the 386 needs a small reader.

### 11. Unicode text algorithms suite ("ICU-lite") graded on UCD conformance files
- **What:** UAX#9 bidi (BidiTest.txt plus BidiCharacterTest.txt, hundreds of thousands of cases), UAX#14 line breaking, UAX#29 grapheme/word/sentence segmentation, UTS#10 collation (CollationTest NON_IGNORABLE/SHIFTED with `allkeys.txt` supplied), UTS#46 IDNA (IdnaTestV2), UAX#15 normalisation with `unicodedata.normalize` forbidden, and optionally UTS#39 confusables or skeletons.
- **Why swarm:** every new language and runtime needs this ("Mojibake: low-level Unicode library in C", "Unicorn" on HN, ICU4X in Rust). Splits by algorithm.
- **Grading:** Unicode test files (Unicode License v3, permissive), scored per line and weighted per algorithm. Ship the UCD property files.
- **Offline:** yes.
- **Headroom and recitation:** **medium, mostly breadth.** Each algorithm is well documented and individually doable in 30-90 min. Bidi (N0 bracket pairs, W/N rules, L1 reset) and line breaking (LB9/LB10 combining marks, LB30 East Asian width, LB25 numbers) have a real tail. A single agent likely does 2-4 of the 6 well in an hour, so this is a clean breadth task with low build cost.
- **Build effort:** low.

### 12. XPath 3.1 plus Functions and Operators engine graded on W3C QT3
- **What:** an XPath 3.1 evaluator over XML documents (maps, arrays, higher-order functions, the full `fn:` library, xs: casting, date/time arithmetic, regex flags, `format-number`, `format-dateTime`).
- **Why swarm:** elementpath and Xmloxide ("agent-made Rust replacement for libxml2", HN 2026) show demand. Splits across the `fn/`, `op/`, `prod/`, `xs/`, `math/`, `map/`, `array/` directories.
- **Grading:** w3c/qt3tests (W3C test-suite licence, BSD-style; roughly 30k test cases; the XPath-3.1-applicable subset is about 15-20k). Assertions include `assert-eq`, `assert-deep-eq`, `assert-string-value`, `assert-type`, `assert-error`, `any-of`, `assert-permutation`, `assert-xml`.
- **Offline:** yes; the stdlib XML parser (`xml.dom.minidom`/`etree`) is OK to reuse.
- **Headroom and recitation:** **very high, from both.** Saxon-level conformance took years, and format-* plus date arithmetic and type promotion form a big tail. The risk is a large grader build.
- **Build effort:** high: catalog parsing, environments and source docs, assertion evaluators. Some assertions themselves need XPath, but the grader can delegate those to a trusted evaluator (no Saxon on the host), so limit to assertion types that are checkable in Python.

### 13. YAML 1.2 parser graded on yaml-test-suite event streams
- **What:** a YAML parser emitting the libyaml-style event stream (`+STR +DOC +MAP =VAL :a ...`), plus the error tests and optionally JSON equivalence.
- **Why swarm:** YAML is notoriously under-conformant across languages, and the matrix (matrix.yaml.info) is the scoreboard. Splits by syntax area (block scalars, flow collections, anchors and tags, directives, multi-line plain scalars, indentation edge cases).
- **Grading:** yaml/yaml-test-suite (MIT), about 350 valid cases plus about 90 error cases, scored per case.
- **Offline:** yes; Python has no YAML in the stdlib.
- **Headroom and recitation:** **medium-high, from the tail.** A strong model writes a decent YAML parser quickly (I'd guess 60-80% in an hour), but spec-exact handling of plain-scalar folding, tabs, explicit keys, flow-in-block, and directive and comment edge cases is where libyaml and PyYAML still fail. Granularity is modest (about 440 parts); it could be combined with the JSON-Schema suite (MIT) as a "config-stack" task to add breadth.
- **Build effort:** low.

### 14. Bug sweep (SWE-sweep-style): many concurrent injected regressions in a mid-size library
- **What:** take a mid-size pure-Python library with a strong test suite that isn't in the stdlib (e.g. python-dateutil, networkx subsets, a parser library), inject about 100 realistic, independent, test-detectable regressions (off-by-one errors, swapped branches, wrong defaults, edge-case drops), ship the public half of the tests, and grade on the hidden half plus the per-bug detection tests.
- **Why swarm:** "here's a broken codebase, fix everything" is the open-ended SWE-sweep setting (arXiv 2026-11). It splits by module, and each bug is independently checkable.
- **Grading:** the library's own tests (BSD/Apache/MIT), with score as the fraction of bugs fixed (a bug counts as fixed when its hidden detecting tests pass). Vendor pytest (pure Python) into the sandbox, or convert to unittest.
- **Offline:** yes.
- **Headroom and recitation:** **medium-high and adjustable** via bug subtlety and the number of bugs. The recitation risk is that the model recalls upstream code, which mainly helps at locating bugs, not at diffing 30k lines from memory. Pick a less-memorised library or lightly refactor it (rename internals) first.
- **Build effort:** medium: mutation generation, plus filtering so each bug is caught by at least one hidden test and the bugs are independent.

### 15. PCRE2-compatible regex engine graded on PCRE2 testdata
- **What:** a backtracking regex engine (in C via gcc, or Python with `re`/`_sre` blocked) covering PCRE2 syntax: lookbehind, possessive and atomic groups, recursion and subroutine calls, conditionals, backtracking verbs (`(*SKIP)(*PRUNE)(*COMMIT)`), `\K`, Unicode properties, named groups and duplicate names.
- **Why swarm:** regex engines get ported repeatedly (fancy-regex, Oniguruma ports, JS engines' irregexp clones). Splits by feature.
- **Grading:** PCRE2Project/pcre2 `testdata/testinput*`/`testoutput*` (BSD-3-Clause WITH PCRE2-exception). testinput1 (130 KB, the Perl-compatible tests) and testinput2 (164 KB) alone have thousands of subject lines. Restrict to a modifier subset, then compare captured groups or "No match" per subject line.
- **Offline:** yes.
- **Headroom and recitation:** **high, from the tail** (verbs, recursion semantics, the start-of-match optimisation side effects visible in output). The anti-cheat for the Python variant is fiddly because the stdlib imports `re` internally, so a C variant is cleaner.
- **Build effort:** medium: a pcre2test-format parser and the subset choice.

### Honourable mentions (ranked roughly)
16. **tree-sitter runtime port** (from HN's "I ported Tree-sitter to Go"): write an LR/GLR driver with error recovery that consumes a grammar's generated tables (compile the committed `parser.c` and `scanner.c` with gcc and read `TSLanguage` via ctypes) and reproduces the S-expression trees in each grammar's `test/corpus/*.txt` (MIT grammars; ~20 grammars give thousands of cases). Headroom is very high (error recovery, ERROR and MISSING nodes); the core is a large upfront hurdle, and the build is medium-high.
17. **HTML5 parser** on html5lib tokenizer plus serializer tests (MIT) and the tree-construction `.dat` tests, which moved to WPT on 2026-06-26 (BSD-3). Cheap to build, but the recitation risk is real (html5lib and html5ever are heavily memorised). I'd expect jq-like 85-95% plateaus, which is less headroom than the top 10.
18. **LP/MILP solver from scratch** (popso, seen in the GitHub search sample): Netlib LP (about 95 instances with known optimal objectives) plus small MIPLIB instances; score is instances solved to 1e-6 relative objective within a time limit, using numpy. Good tail (degeneracy, scaling, presolve), but only about 100 parts and a timing-sensitive grade. Check the Netlib data terms.
19. **Crypto primitives vs Wycheproof** (Apache-2.0; about 300 JSON vector files: AES-GCM/CCM/SIV, ChaCha20-Poly1305, ECDSA/EdDSA/X25519, RSA PSS/OAEP/PKCS1, HKDF, DER-strictness rejects). Very gradual and decomposable, but the per-primitive recitation risk is high. Rank higher if you specifically want "make no mistakes" edge-case rigour.
20. **ERFA/SOFA astrometry port** (liberfa, BSD-3; `t_erfa_c.c` has checks for about 190 functions). Nutation and precession series need the IERS tables to be supplied. Good research-engineering flavour, medium build.
21. **Fairy-Stockfish-compatible variant move generator graded by perft** (crazyhouse, atomic, xiangqi, shogi, janggi, makruk, ...). Gradual per variant; the reference must be built on the host (GPL tool, used only as an oracle).
22. **SVG renderer vs resvg tests** (Apache-2.0, 1,820 SVG tests with reference PNGs). The pixel-tolerance grading is fuzzier, and text tests need fonts.
23. **XML 1.0 plus namespaces plus DTD validating parser** (W3C xmlconf, about 2k tests; Xmloxide's target) with pyexpat and minidom forbidden. Medium headroom.
24. **TypeScript checker diagnostics** graded on TS conformance baselines (Apache-2.0; ts-rust in the firehose). Enormous ceiling but likely near-floor scores, and the many "no errors expected" tests need careful scoring. A stretch task.

Rejected after checking: TOML (Python ships `tomllib`, and the grammar is easily recitable), JSON-Schema alone (recitable to 95%+ quickly), JSONPath RFC 9535 suite (small), Mustache/Liquid specs (small), Game Boy test ROMs (heavily memorised, and the blargg ROM licences are unclear), Redis-compatible server (no offline reference installed and the TCL suite needs tclsh; feasible by building Valkey on the host but the per-command behaviour is quite recitable), and H.264 decoding (great headroom but a near-zero score for hours, which isn't gradual enough).

---------------------------------------------------------------------------

## 3. Cross-cutting notes for whichever tasks get built
- **Breadth vs tail:** candidates 3, 4, 5, 9 and 11 are breadth-dominated; they cleanly test "do parallel gains add up". Candidates 1, 2, 6, 8, 10, 12 and 15 have deep tails; they test whether swarms beat restarts on hard residuals. A balanced portfolio should take a couple of each.
- **Held-out splits:** hold out by file or unit (opcode file, function, projection, spec file) rather than by random line, so agents can't overfit by pattern-matching neighbouring cases. Where the suite is public and possibly memorised, regenerate fresh cases from a host reference where one exists (objdump, bash, coreutils, LibreOffice).
- **Jail masking needed:** node (1), objdump/libopcodes/gdb (7), bash/dash/busybox/zsh (6), coreutils (9), soffice (3, host only anyway), and `unicodedata.normalize` or `re` blocking (11, 15) via an audit hook, or by requiring C.
- **Restart arm:** the 2026 "Long-Horizon Scaling" paper (FrontierSWE plus AutoLab) found that 77% of FrontierSWE runs end before the deadline and that restarting on quit adds about 3.5-4.4 points. Tasks with breadth headroom (3, 4, 5, 9, 11) are where restarts and swarms should separate most from single runs.
- **Cheating surface** (cf. the "Emergent Cheating ... Research Swarms" case study): keep expected outputs out of the jail (already done for jq/commonmark), and for 8 and 12 never ship hidden assertion files, only command streams.

## 4. Raw artefacts (scratchpad)
- `ev/poll/*.json`: the polled events; `ev/texts.json`: extracted titles and descriptions.
- `search/all.tsv`: GitHub search results (18 queries).
- `arxiv/res.txt`, `arxiv/res2.txt`: arXiv query results.
- `trees/*.json`: repo trees used for counts and licences.
- `dl/proj/*.gie`: sample PROJ gie files (2,368 accept checks across 5 files).
