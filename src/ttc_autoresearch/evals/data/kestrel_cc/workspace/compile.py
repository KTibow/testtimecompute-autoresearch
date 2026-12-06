"""Compiler driver: python3 compile.py <program.kl> <output.s>

This command line is the compiler's interface: the grader runs exactly `python3 compile.py IN OUT` (from this
directory, with a read-only checkout of the repository and a time limit) on programs you have not seen, then
assembles and simulates OUT with its own copy of the toolchain.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cc import compile_program  # noqa: E402


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python3 compile.py <program.kl> <output.s>")
    with open(sys.argv[1]) as f:
        text = f.read()
    asm = compile_program(text)
    with open(sys.argv[2], "w") as f:
        f.write(asm)


if __name__ == "__main__":
    main()
