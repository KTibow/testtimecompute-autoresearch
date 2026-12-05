# riscv_emu suite data

- `elf.tar.gz`: riscv-tests ISA test programs (RV64, `p` and `v` environments) for rv64ui, rv64um, rv64ua, rv64uc,
  rv64uf, rv64ud, rv64uzfh, rv64uzfa (p+v) and rv64mi, rv64si (p only).
- `src.tar.gz`: the matching assembly sources plus the `p`/`v` environments and `test_macros.h` (the task copies
  only the public tests' sources into the agent workspace).
- `reference_pass.json`: written by `scripts/validate_riscv_suite.py`: tests the Spike reference simulator passes,
  Spike's retired-instruction count per test, and one mutant per test (file offset + replacement bytes of the last
  conditional branch to `fail`, and the failure `tohost` value Spike reports for the mutant, identical under the
  default config, with hardware misaligned access (`_zicclsm`) and with no debug triggers (`--triggers=0`)). Tests
  whose fail paths are not conditional branches to `fail` (or whose mutant outcome depends on those implementation
  freedoms) are dropped, as are tests Spike itself fails (`ma_data`, which needs hardware misaligned access).
  Instruction counts run from the ELF entry to the first odd store to `tohost` (Spike's boot ROM excluded).
- `LICENSE`: riscv-tests license (BSD-3-Clause, The Regents of the University of California).

## Provenance

- riscv-tests: https://github.com/riscv-software-src/riscv-tests commit `77a23fc344f6c89305c95d58aa4cf959f7d014b0`
  (env submodule `6de71edb142be36319e380ce782c3d1830c65d68`).
- Compiler: Debian trixie `gcc-riscv64-unknown-elf` 14.2.0+19 / `binutils-riscv64-unknown-elf` 2.44, using the
  stock `isa/Makefile` rules (`-static -mcmodel=medany -fvisibility=hidden -nostdlib -nostartfiles`; `v` tests also
  `-std=gnu99 -O2` with `env/v/*.c`). The `v` environment needs `<string.h>`/`<stdio.h>` declarations only; picolibc
  1.8.10 headers (`-isystem`) were used for that, no libc is linked.

  ```sh
  mkdir build && cd build
  make -f ../isa/Makefile src_dir=../isa XLEN=64 RISCV_PREFIX=riscv64-unknown-elf- \
    "RISCV_GCC_OPTS=-static -mcmodel=medany -fvisibility=hidden -nostdlib -nostartfiles -isystem <picolibc>/include" \
    rv64ui rv64um rv64ua rv64uc rv64uf rv64ud rv64uzfh rv64uzfa rv64mi rv64si
  ```
- Reference: Spike (riscv-isa-sim) commit `1d1fdefd17e5fae0f399c2f6ab716cd8c9bb92d8`, built from source, run as
  `spike --isa=rv64imafdc_zicsr_zifencei_zicntr_zfh_zfa` (default M/S/U privilege, misaligned accesses trap).
  `uv run python scripts/validate_riscv_suite.py --spike <spike> --objdump riscv64-unknown-elf-objdump --vendor
  --build-dir build --src-dir riscv-tests`.
