"""Base interface for custom evaluations (an R8 extension point).

A custom evaluation is a benchmark that does not fit lm-eval's task format,
e.g. multi-turn chat graded by a judge (MT-Bench). It produces the SAME
outputs as lm-eval tasks (per-sample records + metric rows), so storage,
statistics and every report work unchanged.

How to add one: doc/development/extending/custom-evaluations.html.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evalkit.config import ModelProfile


@dataclass
class EvaluationContext:
    """Everything an evaluation needs for one run."""

    model: ModelProfile
    judge_profile: ModelProfile | None
    indices: list[int] | None  # subset of items (None = all)
    cache_file: Path  # answers/judgments already produced (resume)


@dataclass
class EvaluationOutput:
    """What an evaluation returns: records and per-document metric values."""

    records: list[dict[str, Any]]
    # {(metric, filter): {doc_id: value}}; evalkit turns these into metric rows
    values: dict[tuple[str, str], dict[int, float]]
    higher_is_better: dict[str, bool]
    context: dict[str, Any] = field(default_factory=dict)  # e.g. judge model and prompts
    # Items in the FULL benchmark per filter when it differs from n_items()
    # (e.g. 10 questions per MT-Bench category), so n_evaluated / n_total is right.
    n_totals: dict[str, int] = field(default_factory=dict)
    # Metrics that are NOT means of per-document values (e.g. ratios like SimpleQA's
    # F-score), each {"metric", "value", "stderr", "n_evaluated"[, "filter"]};
    # the evaluation computes their stderr itself (e.g. by bootstrap).
    derived: list[dict[str, Any]] = field(default_factory=list)


class CustomEvaluation(ABC):
    """A benchmark implemented by evalkit itself."""

    #: Name used in suites (must not clash with lm-eval task names).
    name: str = ""
    #: Request type for the capability check (chat evaluations generate text).
    request_type: str = "GEN"
    #: True if a judge model profile is required (``run --judge <profile>``).
    needs_judge: bool = False

    @abstractmethod
    def n_items(self) -> int:
        """Number of items (documents); subsets choose among these."""

    @abstractmethod
    def dataset(self) -> str:
        """Dataset name as in configs/datasets.yaml (for revision and license)."""

    @abstractmethod
    def run(self, context: EvaluationContext) -> EvaluationOutput:
        """Generate answers, grade them and return records and values."""
