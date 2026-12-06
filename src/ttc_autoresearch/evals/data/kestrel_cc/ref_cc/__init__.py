"""Reference optimising compiler for KL on Kestrel-8 (host-side only; never shipped to the agent workspace).

compile_program(text, **flags) -> assembly. Optimisation flags (all on by default) select rungs of the score
ladder: vectorize, unroll, sched, dma, licm. On any internal failure (e.g. register pressure) it retries with less
aggressive settings and finally falls back to the starter compiler's straightforward code.
"""

from __future__ import annotations

from kestrel.asm import assemble
from kestrel.lang import parse

from .driver import LoopPressure, compile_with
from .lower import Config

MAX_BUNDLES = 8000
LAST_ERRORS: list[str] = []      # what the last compile_program call had to back off from (diagnostics)


def _attempts(cfg: Config):
    yield cfg
    if cfg.unroll:
        yield cfg.copy(max_u=min(cfg.max_u, 4))
        yield cfg.copy(max_u=min(cfg.max_u, 2), max_f=min(cfg.max_f, 2))
        yield cfg.copy(max_u=1, max_f=1, licm=False)
        yield cfg.copy(unroll=False, licm=False)
    if cfg.vectorize:
        yield cfg.copy(vectorize=False, unroll=False, licm=False)


def compile_program(text: str, verbose: bool = False, **flags) -> str:
    prog = parse(text)
    cfg = Config(**flags)
    errors = []
    for c in _attempts(cfg):
        for _retry in range(8):
            try:
                asm = compile_with(prog, c)
                bundles, _ = assemble(asm)
                if len(bundles) > MAX_BUNDLES:
                    raise ValueError(f"{len(bundles)} bundles")
                LAST_ERRORS[:] = errors
                return asm
            except LoopPressure as e:      # fewer vectors per iteration in that loop only, then retry
                c = c.copy()
                c.ucap[e.loop_id] = e.u // 2
                errors.append(str(e))
                continue
            except Exception as e:  # noqa: BLE001
                errors.append(f"{type(e).__name__}: {e}")
                if verbose:
                    import traceback
                    traceback.print_exc()
                break
    LAST_ERRORS[:] = errors
    from cc.codegen import generate   # the starter compiler, as a last resort
    if verbose:
        print("FALLBACK to naive:", errors)
    return generate(prog)
