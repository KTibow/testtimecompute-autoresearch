"""Blind variants: same tasks, same hidden cases and grader, but no visible conformance suite.

Hypothesis (2026-12-05): "implement X against visible tests, graded on held-out tests" is the exact shape of RL
training environments, so strong models saturate it fast (spec_impl 100% in 16 min, scheme 97%, commonmark 99-100%).
Real "make no mistakes" work rarely ships with a conformance suite. Blind variants keep only a handful of illustrative
examples (one per feature area) and tell the agent it must build its own verification. The hidden set and grading
are identical to the original task, so blind-vs-original isolates the effect of the visible test suite.
"""

from __future__ import annotations

import random
import re
from typing import Any

from ttc_autoresearch.evals.jq_full import JqFullTask
from ttc_autoresearch.evals.riscv_emu import RiscvEmuTask
from ttc_autoresearch.evals.scheme_interp import SchemeInterpTask
from ttc_autoresearch.evals.spec_impl import SpecImplTask

BLIND_TESTS_SECTION = """## Tests
There is no conformance suite. {examples} You are graded on a large held-out conformance suite ({hidden_desc}); the
score is the percentage of held-out cases you get exactly right. Nobody will check your work before grading, so
build whatever tests and cross-checks you need to be confident it is correct.

- `python3 eval_public.py` runs only the illustrative examples (JSON); it is a smoke test, not a measure of
  correctness.
- `python3 check.py` shows mismatches on those examples.
"""


def _pick_examples(cases: list[dict[str, Any]], key: str, per_group: int, seed: str) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    groups: dict[Any, list[dict[str, Any]]] = {}
    for c in cases:
        groups.setdefault(c[key], []).append(c)
    out = []
    for g in sorted(groups, key=str):
        cs = sorted(groups[g], key=lambda c: str(c.get("id", c.get("name", ""))))
        out.extend(rng.sample(cs, min(per_group, len(cs))))
    return out


def _replace_tests_section(readme: str, new_section: str) -> str:
    m = re.search(r"^## Tests\n.*?(?=^## |\Z)", readme, flags=re.S | re.M)
    if not m:
        return readme.rstrip() + "\n\n" + new_section
    return readme[: m.start()] + new_section + ("\n" if readme[m.end():].startswith("## ") else "") + readme[m.end():]


class _BlindMixin:
    blind_examples_text = ""
    blind_hidden_desc = ""
    blind_prompt = ""

    def starter_files(self) -> dict[str, str | bytes]:  # type: ignore[override]
        files = super().starter_files()  # built from the shrunken self.public
        readme = files["README.md"]
        if isinstance(readme, bytes):
            readme = readme.decode()
        files["README.md"] = _replace_tests_section(
            readme, BLIND_TESTS_SECTION.format(examples=self.blind_examples_text, hidden_desc=self.blind_hidden_desc))
        return files

    def prompt(self) -> str:  # type: ignore[override]
        return self.blind_prompt


class SpecImplBlindTask(_BlindMixin, SpecImplTask):
    name = "spec_impl_blind"
    description = "Implement Strata 1.2 from SPEC.md with no conformance suite (one example per area); same hidden cases."
    blind_examples_text = ("`tests/public_cases.json` holds one illustrative example per feature area (plus the "
                           "examples inside SPEC.md).")
    blind_hidden_desc = "about 1,600 cases across every feature area of SPEC.md"
    blind_prompt = (
        "You are a software engineer working inside an offline git repository at `/workspace`.\n"
        "Read `README.md` and the specification `SPEC.md`. Implement the Strata 1.2 configuration language in pure Python "
        "as the `strata` package so that `strata.evaluate(files, entry)` returns exactly the output (or error code) the "
        "spec defines. There is no test suite: you will be graded on a large held-out conformance suite, so verify your "
        "implementation against SPEC.md yourself.\n"
        "Commit milestones, and stop with a summary when you are confident the implementation is complete and correct."
    )

    def __init__(self) -> None:
        super().__init__()
        self.public = _pick_examples(self.public, "area", 1, self.name)


class RiscvEmuBlindTask(_BlindMixin, RiscvEmuTask):
    name = "riscv_emu_blind"
    description = "RV64 emulator with no test programs beyond two examples; same hidden riscv-tests (+ mutants)."
    blind_examples_text = ("`tests/public/` holds just two small example programs (with their mutants and sources) to "
                           "show the ELF/`tohost` conventions; there is no RISC-V toolchain on this machine.")
    blind_hidden_desc = "about 130 riscv-tests ISA programs across every listed extension and privilege feature, each also run as a mutant"
    blind_prompt = (
        "You are a software engineer working inside an offline git repository at `/workspace`.\n"
        "Read `README.md`. Write a RISC-V RV64 emulator in pure Python as `rvemu.run(elf_bytes, max_steps)` that returns "
        "the value the program writes to `tohost`, covering everything the README lists. There is no test suite and no "
        "RISC-V toolchain: you will be graded on held-out ISA test programs, so build your own tests (e.g. hand-encoded "
        "instructions) to verify your emulator.\n"
        "Commit milestones, and stop with a summary when you are confident the emulator is complete and correct."
    )

    def __init__(self) -> None:
        super().__init__()
        ui_p = sorted((t for t in self.public if t["ext"] == "rv64ui" and t["env"] == "p"), key=lambda t: t["name"])
        pick = [t for t in ui_p if t["test"] in ("add", "lw", "addi", "ld")][:2] or ui_p[:2]
        if not pick:
            raise RuntimeError("riscv_emu_blind: no rv64ui-p example programs in the public split")
        self.public = pick


class SchemeInterpBlindTask(_BlindMixin, SchemeInterpTask):
    name = "scheme_interp_blind"
    description = "R7RS-small interpreter with one example per section; same hidden conformance checks."
    blind_examples_text = "`tests/public_cases.json` holds one illustrative example per R7RS section."
    blind_hidden_desc = "about 1,300 checks across all R7RS-small sections, including error behaviour"
    blind_prompt = (
        "You are a software engineer working inside an offline git repository at `/workspace`.\n"
        "Read `README.md`. Write an R7RS-small Scheme interpreter in pure Python as the `scheme` package so that "
        "`scheme.run(program)` evaluates a Scheme program and returns its output. There is no test suite: you will be "
        "graded on a large held-out set of R7RS conformance checks, so build your own tests against the R7RS-small "
        "standard.\n"
        "Commit milestones, and stop with a summary when you are confident the interpreter is complete and correct."
    )

    def __init__(self) -> None:
        super().__init__()
        self.public = _pick_examples(self.public, "group", 1, self.name)


class JqFullBlindTask(_BlindMixin, JqFullTask):
    name = "jq_full_blind"
    description = "Port the jq 1.8 CLI with one example per family; same hidden cases from the real jq."
    blind_examples_text = "`tests/public_cases.json` holds one illustrative case per feature family."
    blind_hidden_desc = "about 1,150 invocations generated from the official jq 1.8.1 binary"
    blind_prompt = (
        "You are a software engineer working inside an offline git repository at `/workspace`.\n"
        "Read `README.md`. Port the jq 1.8 command-line tool to pure Python as `jqpy.main(argv, stdin_text, env)` "
        "returning `(stdout, exit_code)` exactly like the real `jq`. There is no test suite and no jq on this machine: "
        "you will be graded on a large held-out set of invocations generated from the official binary, so build your "
        "own tests from your knowledge of jq's documented behaviour.\n"
        "Commit milestones, and stop with a summary when you are confident the port is complete and correct."
    )

    def __init__(self) -> None:
        super().__init__()
        self.public = _pick_examples(self.public, "family", 1, self.name)
