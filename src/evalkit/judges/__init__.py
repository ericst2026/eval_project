"""Judges: models that grade other models' answers (MT-Bench, later Arena-Hard, SimpleQA).

* base:       ``Judge`` interface and ``Judgment``
* llm_judge:  reference implementation, a local LLM with FastChat's prompts
* prompts:    the pinned judge prompt set
* validation: agreement of a judge with human labels

Registry: ``JUDGE_TYPES``. Guide: doc/development/extending/custom-evaluations.html#judges.
"""

from __future__ import annotations

from collections.abc import Callable

from evalkit.config import ModelProfile, load_model_profile
from evalkit.judges.base import Judge, Judgment
from evalkit.judges.llm_judge import LLMJudge

JUDGE_TYPES: dict[str, Callable[[ModelProfile], Judge]] = {"llm": LLMJudge}


def make_judge(profile_name: str, judge_type: str = "llm") -> Judge:
    """Create a judge from a model profile name."""
    return JUDGE_TYPES[judge_type](load_model_profile(profile_name))


__all__ = ["JUDGE_TYPES", "Judge", "Judgment", "LLMJudge", "make_judge"]
