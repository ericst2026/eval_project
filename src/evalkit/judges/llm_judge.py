"""Reference judge: a local LLM (served by vLLM) with FastChat's MT-Bench prompts.

Protocol (FastChat ``llm_judge``):

* single grading: the judge writes an explanation and ``[[rating]]`` (1-10);
  questions with a reference answer (math, reasoning, coding) use the
  ``*-math-*`` prompts that show the reference;
* turn 2 is judged with the whole conversation (``*-multi-turn`` prompts);
* pairwise: the judge answers ``[[A]]``, ``[[B]]`` or ``[[C]]`` (tie). To cancel
  position bias every pair is judged TWICE with the answers swapped; if the
  two verdicts disagree the result is a tie (FastChat's rule).

Judge settings: temperature 0, up to 2048 tokens (FastChat's values).
"""

from __future__ import annotations

import re
from typing import Any

from evalkit.chat_client import ChatClient
from evalkit.config import ModelProfile
from evalkit.judges.base import Judge, Judgment
from evalkit.judges.prompts import JudgePrompt, load_prompts, prompt_version

JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 2048
# FastChat: one_score_pattern / one_score_pattern_backup
SCORE_RE = re.compile(r"\[\[(\d+\.?\d*)\]\]")
SCORE_BACKUP_RE = re.compile(r"\[(\d+\.?\d*)\]")
VERDICTS = {"[[A]]": "A", "[[B]]": "B", "[[C]]": "tie"}


class LLMJudge(Judge):
    """An LLM judge reached through a model profile."""

    def __init__(self, profile: ModelProfile) -> None:
        """Args:
            profile: The judge model's profile (a vllm profile).
        """
        self.profile = profile
        self.client = ChatClient(profile)
        self.prompts = load_prompts()

    def describe(self) -> dict[str, Any]:
        return {"type": "llm", "judge_model": self.profile.name, "served_model_name": self.profile.served_model_name,
                "prompt_version": prompt_version(), "temperature": JUDGE_TEMPERATURE, "max_tokens": JUDGE_MAX_TOKENS}

    def grade_single(self, questions, answers, turn, references) -> Judgment:
        prompt = self._prompt("single", turn, references)
        values = _values(prompt, questions, {"": answers}, turn, references)
        raw = self._ask(prompt, values)
        return Judgment(prompt.name, raw, score=parse_score(raw))

    def compare_pair(self, questions, answers_a, answers_b, turn, references) -> Judgment:
        prompt = self._prompt("pairwise", turn, references)
        first = self._ask(prompt, _values(prompt, questions, {"_a": answers_a, "_b": answers_b}, turn, references))
        swapped = self._ask(prompt, _values(prompt, questions, {"_a": answers_b, "_b": answers_a}, turn, references))
        verdict_1, verdict_2 = parse_verdict(first), _unswap(parse_verdict(swapped))
        if verdict_1 is None or verdict_2 is None:
            winner = None
        else:
            winner = verdict_1 if verdict_1 == verdict_2 else "tie"  # inconsistent -> tie
        return Judgment(prompt.name, first, winner=winner,
                        details={"raw_swapped": swapped, "verdict_original": verdict_1,
                                 "verdict_swapped": verdict_2, "consistent": verdict_1 == verdict_2})

    def _prompt(self, kind: str, turn: int, references: list[str] | None) -> JudgePrompt:
        base = "single" if kind == "single" else "pair"
        version = "math-v1" if references else ("v1" if kind == "single" else "v2")
        name = f"{base}-{version}" + ("-multi-turn" if turn == 2 else "")
        return self.prompts[name]

    def _ask(self, prompt: JudgePrompt, values: dict[str, str]) -> str:
        return self.client.chat(prompt.render(**values), JUDGE_TEMPERATURE, JUDGE_MAX_TOKENS).text


def _values(prompt: JudgePrompt, questions: list[str], answers: dict[str, list[str]], turn: int,
            references: list[str] | None) -> dict[str, str]:
    """Placeholder values for FastChat's templates (single: suffix "", pairwise: "_a"/"_b")."""
    values: dict[str, str] = {}
    if turn == 1:
        values["question"] = questions[0]
        for suffix, answer in answers.items():
            values[f"answer{suffix}"] = answer[0]
        if references:
            values["ref_answer_1"] = references[0]
    else:
        values.update(question_1=questions[0], question_2=questions[1])
        for suffix, answer in answers.items():
            values[f"answer{suffix}_1"], values[f"answer{suffix}_2"] = answer[0], answer[1]
        if references:
            values.update(ref_answer_1=references[0], ref_answer_2=references[1])
    return values


def parse_score(raw: str) -> float | None:
    """The ``[[rating]]`` of a single-grading answer (FastChat rules), or None."""
    match = SCORE_RE.search(raw) or SCORE_BACKUP_RE.search(raw)
    return float(match.group(1)) if match else None


def parse_verdict(raw: str) -> str | None:
    """'A', 'B' or 'tie' from a pairwise answer, or None if no clear verdict."""
    found = [v for marker, v in VERDICTS.items() if marker in raw]
    return found[0] if len(found) == 1 else None


def _unswap(verdict: str | None) -> str | None:
    return {"A": "B", "B": "A"}.get(verdict, verdict)
