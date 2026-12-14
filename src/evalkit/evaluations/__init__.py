"""Custom evaluations: benchmarks implemented by evalkit (not lm-eval tasks).

Registry: ``EVALUATIONS``. Suites list them by name next to lm-eval tasks.
Reference implementation: ``mt_bench.MTBench``.
Guide: doc/development/extending/custom-evaluations.html.
"""

from __future__ import annotations

from evalkit.evaluations.base import CustomEvaluation, EvaluationContext, EvaluationOutput
from evalkit.evaluations.mt_bench import MTBench
from evalkit.evaluations.simpleqa import SimpleQA

EVALUATIONS: dict[str, CustomEvaluation] = {e.name: e for e in (MTBench(), SimpleQA())}


def get_evaluation(name: str) -> CustomEvaluation | None:
    """The custom evaluation called ``name``, or None for lm-eval tasks."""
    return EVALUATIONS.get(name)


__all__ = ["EVALUATIONS", "CustomEvaluation", "EvaluationContext", "EvaluationOutput", "get_evaluation"]
