"""Lightweight per-process counters and gauges (exported through ``Node.stats()``)."""

from __future__ import annotations


class Metrics:
    __slots__ = ("counters", "gauges")

    def __init__(self) -> None:
        self.counters: dict[str, int] = {}
        self.gauges: dict[str, float] = {}

    def incr(self, name: str, n: int = 1) -> None:
        self.counters[name] = self.counters.get(name, 0) + n

    def gauge(self, name: str, value: float) -> None:
        self.gauges[name] = value

    def snapshot(self) -> dict:
        out: dict = dict(self.counters)
        out.update(self.gauges)
        return out
