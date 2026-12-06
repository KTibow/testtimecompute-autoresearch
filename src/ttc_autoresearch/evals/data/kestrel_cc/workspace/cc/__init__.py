"""The KL compiler for Kestrel-8. compile_program(source text) -> assembly text."""

from __future__ import annotations

from kestrel.lang import parse

from .codegen import generate


def compile_program(text: str) -> str:
    return generate(parse(text))
