"""MT-Bench (reference custom evaluation): 80 two-turn questions graded by a judge.

Protocol (FastChat ``llm_judge``, pinned in data/raw/mt_bench/):

1. The model answers turn 1, then turn 2 with turn 1 in context, through the
   chat endpoint. Temperature per category (FastChat ``temperature_config``),
   up to 1024 new tokens.
2. A judge grades each turn 1-10 (single-answer grading); math, reasoning and
   coding are graded against GPT-4 reference answers.
3. Scores: per question = mean of its graded turns; overall = mean over
   questions; also per turn and per category.

The standard error is computed over QUESTIONS (not turns), because the two
turns of a question are not independent. Unparsable judge outputs are
counted and excluded, as in FastChat. User guide: doc/user-guide/mt-bench.html.
"""

from __future__ import annotations

import json
from typing import Any

from evalkit.chat_client import ChatClient
from evalkit.errors import ConfigError
from evalkit.evaluations.base import CustomEvaluation, EvaluationContext, EvaluationOutput
from evalkit.evaluations.cache import JsonlCache
from evalkit.judges.llm_judge import LLMJudge
from evalkit.judges.prompts import MT_BENCH_DIR

TEMPERATURE = {"writing": 0.7, "roleplay": 0.7, "extraction": 0.0, "math": 0.0, "coding": 0.0,
               "reasoning": 0.0, "stem": 0.1, "humanities": 0.1}
NEED_REFERENCE = {"math", "reasoning", "coding"}
MAX_NEW_TOKENS = 1024
METRIC = "mt_bench_score"


class MTBench(CustomEvaluation):
    """MT-Bench with a local judge."""

    name = "mt_bench"
    needs_judge = True

    def __init__(self) -> None:
        self._questions: list[dict[str, Any]] | None = None

    def questions(self) -> list[dict[str, Any]]:
        """The 80 questions, each with its reference answers (or None)."""
        if self._questions is None:
            questions = _read_jsonl(MT_BENCH_DIR / "question.jsonl")
            references = {r["question_id"]: r["choices"][0]["turns"]
                          for r in _read_jsonl(MT_BENCH_DIR / "reference_answer_gpt-4.jsonl")}
            for q in questions:
                q["references"] = references.get(q["question_id"]) if q["category"] in NEED_REFERENCE else None
            self._questions = questions
        return self._questions

    def n_items(self) -> int:
        return len(self.questions())

    def dataset(self) -> str:
        return "lm-sys/mt_bench"

    def run(self, context: EvaluationContext) -> EvaluationOutput:
        if context.judge_profile is None:
            raise ConfigError("mt_bench needs a judge model: add --judge <profile> to the run command")
        cache = JsonlCache(context.cache_file)
        client, judge = ChatClient(context.model), LLMJudge(context.judge_profile)
        indices = context.indices if context.indices is not None else list(range(self.n_items()))
        items = [(i, self.questions()[i]) for i in indices]
        answers = dict(zip(indices, client.map(lambda item: _answer(client, cache, *item), items), strict=True))
        jobs = [(i, q, turn) for i, q in items for turn in (1, 2)]
        # Grading runs at the JUDGE server's concurrency, not the evaluated model's.
        grades = judge.client.map(lambda job: _grade(judge, cache, answers[job[0]], *job[1:]), jobs)
        scores: dict[int, dict[int, Any]] = {}
        for (i, _, turn), grade in zip(jobs, grades, strict=True):
            scores.setdefault(i, {})[turn] = grade
        output = _output(items, answers, scores, judge.describe())
        for question in self.questions():  # full-benchmark size of each category
            key = f"category:{question['category']}"
            output.n_totals[key] = output.n_totals.get(key, 0) + 1
        return output


def _answer(client: ChatClient, cache: JsonlCache, index: int, question: dict) -> dict[str, Any]:
    """Two-turn conversation for one question (cached per question)."""
    key = f"answer:{question['question_id']}"
    if (cached := cache.get(key)) is not None:
        return cached
    temperature = TEMPERATURE.get(question["category"], 0.7)
    messages, turns, latency = [], [], 0.0
    for text in question["turns"]:
        messages.append({"role": "user", "content": text})
        result = client.chat(messages, temperature, MAX_NEW_TOKENS)
        messages.append({"role": "assistant", "content": result.text})
        turns.append({"text": result.text, "finish_reason": result.finish_reason})
        latency += result.latency_s
    return cache.put(key, {"turns": turns, "temperature": temperature, "latency_s": round(latency, 3)})


def _grade(judge: LLMJudge, cache: JsonlCache, answer: dict, question: dict, turn: int) -> dict[str, Any]:
    key = f"judge:{judge.profile.name}:{question['question_id']}:{turn}"
    if (cached := cache.get(key)) is not None:
        return cached
    judgment = judge.grade_single(question["turns"], [t["text"] for t in answer["turns"]], turn,
                                  question["references"])
    return cache.put(key, {"score": judgment.score, "prompt": judgment.prompt_name, "raw": judgment.raw_output})


def _output(items: list, answers: dict, scores: dict, judge_info: dict) -> EvaluationOutput:
    values: dict[tuple[str, str], dict[int, float]] = {}
    records, failures = [], 0
    for i, question in items:
        turn_scores = {t: scores[i][t]["score"] for t in (1, 2)}
        failures += sum(s is None for s in turn_scores.values())
        graded = [s for s in turn_scores.values() if s is not None]
        filters: dict[str, Any] = {}
        if graded:
            question_score = sum(graded) / len(graded)
            for name in ("all", f"category:{question['category']}"):
                values.setdefault((METRIC, name), {})[i] = question_score
                filters[name] = {"extracted": None, "metrics": {METRIC: question_score}}
        for turn, score in turn_scores.items():
            if score is not None:
                values.setdefault((METRIC, f"turn{turn}"), {})[i] = score
            filters[f"turn{turn}"] = {"extracted": answers[i]["turns"][turn - 1]["text"],
                                      "metrics": {METRIC: score}, "judge": scores[i][turn]}
        records.append(_record(i, question, answers[i], filters))
    return EvaluationOutput(records, values, {METRIC: True},
                            context={"judge": judge_info, "judge_parse_failures": failures,
                                     "max_new_tokens": MAX_NEW_TOKENS, "temperature_by_category": TEMPERATURE})


def _record(index: int, question: dict, answer: dict, filters: dict) -> dict[str, Any]:
    return {
        "task": "mt_bench", "doc_id": index, "request_type": "GEN",
        "prompt": "\n\n".join(question["turns"]), "gold": question["references"],
        "options": None, "outputs": [t["text"] for t in answer["turns"]], "filters": filters,
        "prompt_tokens": None, "output_tokens": None, "latency_s": answer["latency_s"], "request_errors": [],
        "doc_meta": {"category": question["category"], "question_id": question["question_id"],
                     "temperature": answer["temperature"],
                     "truncated_turns": sum(t["finish_reason"] == "length" for t in answer["turns"])},
    }


def _read_jsonl(path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ConfigError(f"{path} is missing; MT-Bench data belongs in data/raw/mt_bench/")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
