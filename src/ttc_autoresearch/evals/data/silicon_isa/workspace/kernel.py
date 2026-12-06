"""Code generator for the NPU workload (see README.md and workload.py)."""


def compile_kernel(M: int, K: int, shift: int) -> bytes:
    """Return a complete NPU program computing workload.reference for this shape (inputs/outputs at
    workload.layout(M, K)). Must run offline: the board is not reachable during grading."""
    raise NotImplementedError("bring up the NPU first")
