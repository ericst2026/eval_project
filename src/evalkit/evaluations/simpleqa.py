"""SimpleQA (OpenAI): 4,326 short fact questions graded by a judge.

Protocol (openai/simple-evals ``simpleqa_eval.py``, pinned in data/raw/simpleqa/):

1. The model gets the question as one user message (temperature 0.5, up to
   1024 tokens: the reference sampler's defaults).
2. The judge gets the reference GRADER_TEMPLATE (verbatim, extracted from the
   pinned source into grader_template.txt) with question, gold target and the
   model's answer, and answers A (CORRECT), B (INCORRECT) or C (NOT_ATTEMPTED).
   As in the reference, the FIRST A/B/C letter in the reply counts and a reply
   without one counts as NOT_ATTEMPTED. Replies that are not a single bare
   letter are counted (``grader_replies_not_single_letter``), because a chatty
   judge makes this rule unreliable.
3. Metrics (reference definitions): correct, incorrect and not_attempted rates;
   accuracy given attempted = correct / (correct + incorrect); F-score = harmonic
   mean of correct and accuracy given attempted.

Deviation from the reference: the judge runs at temperature 0 (the reference
grader samples at 0.5), so the same answer always gets the same grade.
User guide: doc/user-guide/simpleqa.html.
"""

from __future__ import annotations

import ast
import csv
import random
import re
from typing import Any

from evalkit import paths
from evalkit.chat_client import ChatClient
from evalkit.errors import ConfigError
from evalkit.evaluations.base import CustomEvaluation, EvaluationContext, EvaluationOutput
from evalkit.evaluations.cache import JsonlCache
from evalkit.judges.llm_judge import LLMJudge

SIMPLEQA_DIR = paths.RAW_DATA_DIR / "simpleqa"
ANSWER_TEMPERATURE = 0.5  # simple-evals ChatCompletionSampler default
ANSWER_MAX_TOKENS = 1024
JUDGE_TEMPERATURE = 0.0  # deviation: reference grader samples at 0.5
JUDGE_MAX_TOKENS = 1024
GRADES = {"A": "CORRECT", "B": "INCORRECT", "C": "NOT_ATTEMPTED"}
METRICS = {"A": "simpleqa_correct", "B": "simpleqa_incorrect", "C": "simpleqa_not_attempted"}
BOOTSTRAP_ITERS = 1000


class SimpleQA(CustomEvaluation):
    """SimpleQA with a local judge."""

    name = "simpleqa"
    needs_judge = True

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] | None = None

    def rows(self) -> list[dict[str, Any]]:
        """All questions: problem, answer, topic, answer_type."""
        if self._rows is None:
            path = SIMPLEQA_DIR / "simple_qa_test_set.csv"
            if not path.is_file():
                raise ConfigError(f"{path} is missing; SimpleQA data belongs in data/raw/simpleqa/")
            with open(path, encoding="utf-8", newline="") as f:
                raw = list(csv.DictReader(f))
            self._rows = [{"problem": r["problem"], "answer": r["answer"], **_meta(r["metadata"])} for r in raw]
        return self._rows

    def n_items(self) -> int:
        return len(self.rows())

    def dataset(self) -> str:
        return "openai/simpleqa"

    def run(self, context: EvaluationContext) -> EvaluationOutput:
        if context.judge_profile is None:
            raise ConfigError("simpleqa needs a judge model: add --judge <profile> to the run command")
        cache = JsonlCache(context.cache_file)
        client, judge = ChatClient(context.model), LLMJudge(context.judge_profile)
        template = grader_template()
        indices = context.indices if context.indices is not None else list(range(self.n_items()))
        items = [(i, self.rows()[i]) for i in indices]
        answers = client.map(lambda item: _answer(client, cache, *item), items)
        grades = judge.client.map(lambda pair: _grade(judge, cache, template, *pair),
                                  [(i, row, a) for (i, row), a in zip(items, answers, strict=True)])
        return _output(items, answers, grades, judge)


def grader_template() -> str:
    """The reference GRADER_TEMPLATE (verbatim)."""
    return (SIMPLEQA_DIR / "grader_template.txt").read_text(encoding="utf-8")


def grade_letter(reply: str) -> str:
    """Reference rule: the first A/B/C in the reply; none -> C (NOT_ATTEMPTED)."""
    match = re.search(r"(A|B|C)", reply)
    return match.group(0) if match else "C"


def prompt_version() -> str:
    """Identifier of the grader template, stored with every result."""
    commit = (SIMPLEQA_DIR / "SIMPLE_EVALS_COMMIT.txt").read_text(encoding="utf-8").strip()
    return f"simple-evals simpleqa GRADER_TEMPLATE@{commit[:12]}"


def _meta(raw: str) -> dict[str, Any]:
    meta = ast.literal_eval(raw)  # the CSV stores a Python dict literal
    return {"topic": meta.get("topic"), "answer_type": meta.get("answer_type")}


def _answer(client: ChatClient, cache: JsonlCache, index: int, row: dict) -> dict[str, Any]:
    key = f"answer:{index}"
    if (cached := cache.get(key)) is not None:
        return cached
    result = client.chat([{"role": "user", "content": row["problem"]}], ANSWER_TEMPERATURE, ANSWER_MAX_TOKENS)
    return cache.put(key, {"text": result.text, "finish_reason": result.finish_reason,
                           "latency_s": round(result.latency_s, 3)})


def _grade(judge: LLMJudge, cache: JsonlCache, template: str, index: int, row: dict, answer: dict) -> dict:
    key = f"grade:{judge.profile.name}:{index}"
    if (cached := cache.get(key)) is not None:
        return cached
    prompt = template.format(question=row["problem"], target=row["answer"], predicted_answer=answer["text"])
    reply = judge.client.chat([{"role": "user", "content": prompt}], JUDGE_TEMPERATURE, JUDGE_MAX_TOKENS).text
    letter = grade_letter(reply)
    return cache.put(key, {"letter": letter, "grade": GRADES[letter], "raw": reply,
                           "single_letter": reply.strip() in GRADES})


def _output(items: list, answers: list, grades: list, judge: LLMJudge) -> EvaluationOutput:
    values: dict[tuple[str, str], dict[int, float]] = {(m, "none"): {} for m in METRICS.values()}
    records = []
    for (i, row), answer, grade in zip(items, answers, grades, strict=True):
        per_doc = {metric: float(grade["letter"] == letter) for letter, metric in METRICS.items()}
        for metric, value in per_doc.items():
            values[(metric, "none")][i] = value
        records.append({
            "task": "simpleqa", "doc_id": i, "request_type": "GEN", "prompt": row["problem"], "gold": row["answer"],
            "options": None, "outputs": [answer["text"]],
            "filters": {"none": {"extracted": grade["grade"], "metrics": per_doc, "judge": grade}},
            "prompt_tokens": None, "output_tokens": None, "latency_s": answer["latency_s"], "request_errors": [],
            "doc_meta": {"topic": row["topic"], "answer_type": row["answer_type"],
                         "truncated": answer["finish_reason"] == "length"},
        })
    judge_info = judge.describe() | {"prompt_version": prompt_version(), "temperature": JUDGE_TEMPERATURE,
                                     "max_tokens": JUDGE_MAX_TOKENS}
    context = {"judge": judge_info, "answer_temperature": ANSWER_TEMPERATURE, "answer_max_tokens": ANSWER_MAX_TOKENS,
               "grader_replies_not_single_letter": sum(not g["single_letter"] for g in grades)}
    return EvaluationOutput(records, values,
                            {"simpleqa_correct": True, "simpleqa_incorrect": False, "simpleqa_not_attempted": None},
                            context=context, derived=derived_metrics(grades))


def derived_metrics(grades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Accuracy given attempted and F-score, with bootstrap standard errors.

    These are ratios of per-document rates, not means of per-document values,
    so their standard error comes from resampling documents (1000 times, seed 0).
    """
    letters = [g["letter"] for g in grades]
    given, f_score = _ratios(letters)
    rng = random.Random(0)
    samples = [_ratios([rng.choice(letters) for _ in letters]) for _ in range(BOOTSTRAP_ITERS)] if letters else []
    attempted = sum(letter != "C" for letter in letters)
    return [
        {"metric": "simpleqa_accuracy_given_attempted", "value": given, "n_evaluated": attempted,
         "stderr": _sd([s[0] for s in samples if s[0] is not None])},
        {"metric": "simpleqa_f_score", "value": f_score, "n_evaluated": len(letters),
         "stderr": _sd([s[1] for s in samples if s[1] is not None])},
    ]


def _ratios(letters: list[str]) -> tuple[float | None, float | None]:
    """(accuracy given attempted, F-score), exactly as simple-evals defines them
    (both are 0 when nothing was attempted / when the denominator is 0)."""
    n = len(letters)
    if not n:
        return None, None
    correct = letters.count("A") / n
    attempted = (letters.count("A") + letters.count("B")) / n
    given = correct / attempted if attempted > 0 else 0.0
    f_score = 2 * given * correct / (given + correct) if (given + correct) > 0 else 0.0
    return given, f_score


def _sd(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
