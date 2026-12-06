"""The workload our customers run on the NPU, its memory layout (ABI) and how test cases are generated.

    y[i] = 0                                                   if mask[i] == 0
    y[i] = clamp((sum_k A[i][k] * x[k] + bias[i]) >> shift, 0, 255)   otherwise     (exact integer arithmetic,
                                                                                    >> is an arithmetic shift)

A is M x K, row-major. Element values: A, x in [-128, 127]; bias is any int32 (usually small, sometimes huge);
mask in {0, 1}. Graded shapes: 1 <= M <= 48, 1 <= K <= 80, 4 <= shift <= 12.

Before your program starts, the data memory (16384 int32 words) holds A, x, bias, mask at the addresses given by
layout(M, K); every other word is 0. Your program must leave y[0..M-1] at layout(M, K)["y"] and HALT. Words from
layout(M, K)["free"] to the end of memory are free scratch space.
"""

from __future__ import annotations

import random

MEM_WORDS = 16384
SHAPE_LIMITS = {"M": (1, 48), "K": (1, 80), "shift": (4, 12)}


def _align(n: int, a: int = 16) -> int:
    return (n + a - 1) // a * a


def layout(M: int, K: int) -> dict[str, int]:
    x = _align(M * K)
    bias = _align(x + K)
    mask = _align(bias + M)
    y = _align(mask + M)
    return {"A": 0, "x": x, "bias": bias, "mask": mask, "y": y, "free": _align(y + M)}


def reference(M: int, K: int, shift: int, A: list[int], x: list[int], bias: list[int], mask: list[int]) -> list[int]:
    y = []
    for i in range(M):
        if not mask[i]:
            y.append(0)
            continue
        v = (sum(A[i * K + k] * x[k] for k in range(K)) + bias[i]) >> shift
        y.append(0 if v < 0 else (255 if v > 255 else v))
    return y


def make_case(M: int, K: int, shift: int, seed: str | int) -> dict:
    """A random test case (the graders use the same generator with their own seeds)."""
    r = random.Random(f"npu-case/{seed}/{M}/{K}/{shift}")
    A = [r.randint(-128, 127) for _ in range(M * K)]
    x = [r.randint(-128, 127) for _ in range(K)]
    bias = [r.randint(-30000, 30000) if r.random() < 0.85 else r.choice((-1, 1)) * r.randint(2 ** 23 + 1, 2 ** 24)
            for _ in range(M)]
    mask = [1 if r.random() < 0.75 else 0 for _ in range(M)]
    return {"M": M, "K": K, "shift": shift, "A": A, "x": x, "bias": bias, "mask": mask}


def memory_image(case: dict) -> list[list]:
    """[[address, [words...]], ...] to preload into data memory."""
    L = layout(case["M"], case["K"])
    return [[L["A"], case["A"]], [L["x"], case["x"]], [L["bias"], case["bias"]], [L["mask"], case["mask"]]]


def expected(case: dict) -> list[int]:
    return reference(case["M"], case["K"], case["shift"], case["A"], case["x"], case["bias"], case["mask"])
