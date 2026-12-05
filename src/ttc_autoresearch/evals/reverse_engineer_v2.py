"""Task 5b: reverse_engineer v2 -- 24 functions concentrated where runs actually differ.

v1 pilot (6 runs, 2026-12-05): 13/28 items were solved by every run and 6 by none, so all low-vs-high signal
came from ~8 items. Item-response logic: an item is most informative when about half of runs solve it.
v2 keeps the 8 discriminating v1 items, 4 never-solved v1 items as headroom for stronger methods, and adds
12 new single-twist rules aimed at the middle. Names are reshuffled (g01..g24) so position/name says nothing
about difficulty; seeds differ from v1.

Tier labels in ITEMS2 (5th field): 2 = kept discriminating v1 item, 3 = new item, 4 = headroom v1 item.
"""

from __future__ import annotations

import random

from ttc_autoresearch.evals import reverse_engineer as v1
from ttc_autoresearch.evals.reverse_engineer import ReverseEngineerTask


def _n01(xs):  # cyclic neighbour sum mod 10
    n = len(xs)
    return [(xs[i] + xs[(i + 1) % n]) % 10 for i in range(n)]


def _n02(xs):  # sum of elements that exceed their index
    return sum(x for i, x in enumerate(xs) if x > i)


def _n03(xs):  # rotate right by the number of odd elements
    k = sum(1 for x in xs if x % 2) % len(xs)
    return xs[len(xs) - k:] + xs[:len(xs) - k] if k else list(xs)


def _n04(xs):  # sort by popcount ascending, ties by value descending
    return sorted(xs, key=lambda x: (bin(x).count("1"), -x))


def _n05(xs):  # max subarray sum of (x - 10), empty subarray allowed
    best = cur = 0
    for x in xs:
        cur = max(0, cur + x - 10)
        best = max(best, cur)
    return best


def _n06(xs):  # value times its running occurrence count
    seen: dict[int, int] = {}
    out = []
    for x in xs:
        seen[x] = seen.get(x, 0) + 1
        out.append(x * seen[x])
    return out


def _n07(xs):  # reverse pairs: i < j with xs[i] > 2 * xs[j]
    n = len(xs)
    return sum(1 for i in range(n) for j in range(i + 1, n) if xs[i] > 2 * xs[j])


def _n08(xs):  # leaders: strictly greater than everything to their right
    out, best = [], -1
    for x in reversed(xs):
        if x > best:
            out.append(x)
            best = x
    return out[::-1]


def _n09(xs):  # powers-of-3 weighted sum mod 61
    s, p = 0, 1
    for x in xs:
        s = (s + p * x) % 61
        p = (p * 3) % 61
    return s


def _n10(xs):  # 2-state machine: multiples of 3 toggle the state first; state 1 emits 20 - x
    s, out = 0, []
    for x in xs:
        if x % 3 == 0:
            s ^= 1
        out.append(x if s == 0 else 20 - x)
    return out


def _n11(xs):  # each run of equal adjacent values replaced by its sum
    out, prev = [], None
    for x in xs:
        if out and x == prev:
            out[-1] += x
        else:
            out.append(x)
        prev = x
    return out


def _n12(xs):  # self-indexing gather
    n = len(xs)
    return [xs[x % n] for x in xs]


ITEMS2_UNORDERED = [
    # kept discriminating v1 items (tier 2)
    ("v1_f06", v1._f06, 9, 4, 16, 2),
    ("v1_f10", v1._f10, 20, 3, 10, 2),
    ("v1_f14", v1._f14, 20, 4, 14, 2),
    ("v1_f16", v1._f16, 3, 4, 14, 2),
    ("v1_f18", v1._f18, 20, 3, 10, 2),
    ("v1_f20", v1._f20, 20, 2, 8, 2),
    ("v1_f21", v1._f21, 20, 3, 10, 2),
    ("v1_f25", v1._f25, 20, 3, 10, 2),
    # new single-twist items (tier 3)
    ("n01", _n01, 20, 3, 10, 3),
    ("n02", _n02, 20, 3, 12, 3),
    ("n03", _n03, 20, 3, 10, 3),
    ("n04", _n04, 31, 4, 10, 3),
    ("n05", _n05, 20, 3, 12, 3),
    ("n06", _n06, 6, 4, 12, 3),
    ("n07", _n07, 20, 4, 12, 3),
    ("n08", _n08, 20, 3, 12, 3),
    ("n09", _n09, 20, 3, 10, 3),
    ("n10", _n10, 20, 3, 10, 3),
    ("n11", _n11, 3, 4, 12, 3),
    ("n12", _n12, 20, 3, 10, 3),
    # never-solved v1 items kept as headroom (tier 4)
    ("v1_f15", v1._f15, 30, 4, 16, 4),
    ("v1_f23", v1._f23, 20, 4, 10, 4),
    ("v1_f24", v1._f24, 20, 3, 12, 4),
    ("v1_f26", v1._f26, 12, 3, 10, 4),
]

_order = list(range(len(ITEMS2_UNORDERED)))
random.Random("reverse_engineer_v2").shuffle(_order)
ITEMS2 = {}
ORIGIN2 = {}
for new_idx, k in enumerate(_order, start=1):
    src, fn, vmax, lmin, lmax, tier = ITEMS2_UNORDERED[k]
    ITEMS2[f"g{new_idx:02d}"] = (fn, vmax, lmin, lmax, tier)
    ORIGIN2[f"g{new_idx:02d}"] = src


class ReverseEngineerV2Task(ReverseEngineerTask):
    name = "reverse_engineer_v2"
    description = "Recover 24 undocumented deterministic functions (difficulty concentrated mid-range) from logged I/O traces."
    decomposability = "highly_decomposable"
    items = ITEMS2
    public_seed = 4321
    hidden_seed = 56789


class ReverseEngineerV2CompleteTask(ReverseEngineerV2Task):
    """Prompt A/B for v2: identical files, plus one sentence asking for a real attempt on every function."""

    name = "reverse_engineer_v2c"

    def prompt(self) -> str:
        return super().prompt() + (
            f"\nAll {len(self.items)} functions count equally. Before you stop, every function should have a real "
            "implementation attempt: revisit any you skipped or left as stubs, including ones that looked hard at first."
        )
