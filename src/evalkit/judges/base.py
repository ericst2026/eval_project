"""Base interface for judges (an R8 extension point).

A judge grades model outputs that have no single correct string, e.g. chat
answers. Every judgment returns the raw judge output and the exact prompt
name so results stay auditable. How to add one:
doc/development/extending/custom-evaluations.html#judges.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Judgment:
    """One judge decision."""

    prompt_name: str
    raw_output: str
    score: float | None = None  # single grading (1-10); None = could not be parsed
    winner: str | None = None  # pairwise: "A", "B", "tie" or None = could not be parsed
    details: dict[str, Any] = field(default_factory=dict)


class Judge(ABC):
    """Grades answers."""

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Judge model, prompt set version and settings (stored with every result)."""

    @abstractmethod
    def grade_single(self, questions: list[str], answers: list[str], turn: int,
                     references: list[str] | None) -> Judgment:
        """Score the answer of ``turn`` (1 or 2) of one conversation from 1 to 10."""

    @abstractmethod
    def compare_pair(self, questions: list[str], answers_a: list[str], answers_b: list[str], turn: int,
                     references: list[str] | None) -> Judgment:
        """Decide which of two conversations answers ``turn`` better (A, B or tie)."""
