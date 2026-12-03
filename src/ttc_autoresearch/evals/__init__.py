"""Base interfaces for open-ended research evaluation tasks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ttc_autoresearch.jail import GitJail


@dataclass
class EvalResult:
    task_name: str
    public_score: float
    hidden_score: float
    valid: bool
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "public_score": round(self.public_score, 4),
            "hidden_score": round(self.hidden_score, 4),
            "valid": self.valid,
            "summary": self.summary,
            "details": self.details,
            "duration_s": round(self.duration_s, 3),
        }


class ResearchTask(ABC):
    name: str
    description: str
    decomposability: str  # "tightly_coupled" | "semi_decomposable" | "highly_decomposable"

    @abstractmethod
    def starter_files(self) -> dict[str, str | bytes]:
        """Return starter workspace files (public only; never hidden tests!)."""

    @abstractmethod
    def prompt(self) -> str:
        """Return the task prompt given to the research agent."""

    @abstractmethod
    def grade(self, jail: GitJail, include_hidden: bool = True) -> EvalResult:
        """Grade the current workspace inside an offline bwrap jail (never trusting agent-edited grader files)."""
