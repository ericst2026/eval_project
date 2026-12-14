"""Python helpers of the example tasks in this folder (one file for all of them).

Guide: doc/development/guide/benchmark-types.html. A YAML file refers to a function here
as ``!function utils.<name>``; lm-eval finds this file because it sits next to the YAML.

lm-eval executes this file as a fresh module every time a task is built, so keep it free of
side effects at import time (no downloads, no heavy imports at the top).

The functions are grouped by benchmark type:

* short-answer QA ........ qa_process_results
* math (base model) ...... math_process_results, extract_final_number
* math (chat model) ...... math_chat_process_results, last_boxed
* code ................... build_completion_programs, build_chat_programs, extract_code, pass_at_1
* instruction following .. ifeval_process_results, agg_inst_level_acc, CHECKS
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter

# Metric NAME only: evalkit never calls it. A metric whose name contains "pass" makes the
# task an EXEC task; evalkit then generates the code and runs it in its own sandbox
# (src/evalkit/sandbox/scoring.py), never through lm-eval's code_eval on the host.
from lm_eval.tasks.mbpp.utils import pass_at_1  # noqa: F401 - used by the YAML files

# --------------------------------------------------------------------------- #
# Short-answer QA (evalkit_example_qa)
# --------------------------------------------------------------------------- #


def normalize_answer(text: str) -> str:
    """Lower case, no punctuation, no articles, single spaces (SQuAD / TriviaQA style)."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def qa_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    """Score one answer against every accepted alias.

    Args:
        doc: One row of the dataset, with ``answers`` (list of accepted answers).
        results: The model's answers after the filters; one answer here (no repeats).

    Returns:
        ``exact_match``: the first line of the answer equals an alias (normalised);
        ``contains``: an alias appears anywhere in the answer (more lenient).
    """
    answer = (results[0] or "").strip().split("\n")[0]
    predicted = normalize_answer(answer)
    aliases = [normalize_answer(a) for a in doc["answers"]]
    return {
        "exact_match": int(predicted in aliases),
        "contains": int(any(re.search(rf"\b{re.escape(a)}\b", normalize_answer(results[0] or "")) for a in aliases)),
    }


# --------------------------------------------------------------------------- #
# Math (evalkit_example_math: base model, few-shot chain of thought)
# --------------------------------------------------------------------------- #
NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


def extract_final_number(text: str) -> str | None:
    """The answer after ``####`` (the few-shot format); otherwise the last number in the text."""
    marked = re.findall(r"####\s*(" + NUMBER + ")", text or "")
    found = marked or re.findall(NUMBER, text or "")
    return found[-1].replace(",", "") if found else None


def numbers_equal(predicted: str | None, gold: str) -> bool:
    """Compare as numbers, so "16.00" equals "16" (string comparison would fail)."""
    if predicted is None:
        return False
    try:
        return abs(float(predicted) - float(gold)) < 1e-6
    except ValueError:
        return predicted.strip() == gold.strip()


def math_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    predicted = extract_final_number(results[0])
    return {"exact_match": int(numbers_equal(predicted, doc["answer"])),
            "answer_found": int(predicted is not None)}


# --------------------------------------------------------------------------- #
# Math (evalkit_example_math_chat: chat/thinking model, \boxed{}, several samples)
# --------------------------------------------------------------------------- #


def last_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` (braces balanced), or None."""
    start = (text or "").rfind("\\boxed{")
    if start < 0:
        return None
    depth, i = 0, start + len("\\boxed{") - 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j].strip()
    return None


def math_chat_process_results(doc: dict, results: list) -> dict[str, float]:
    """avg@n (mean correctness of the n samples) and maj@n (majority vote) of one problem.

    With ``repeats: n`` and the ``take_first_k`` filter, lm-eval passes the n answers of
    the problem as ONE list: ``results == [[answer_1, ..., answer_n]]``.
    """
    answers = results[0] if results and isinstance(results[0], list) else results
    extracted = [last_boxed(a or "") for a in answers]
    correct = [numbers_equal(x, doc["answer"]) for x in extracted]
    votes = Counter(x for x in extracted if x is not None)
    majority = votes.most_common(1)[0][0] if votes else None
    return {"avg_at_n": sum(correct) / len(correct),
            "maj_at_n": int(numbers_equal(majority, doc["answer"])),
            "boxed_found": sum(x is not None for x in extracted) / len(extracted)}


# --------------------------------------------------------------------------- #
# Code (evalkit_example_code, evalkit_example_code_chat)
# --------------------------------------------------------------------------- #
# evalkit builds each program as  <filtered answer> + "\n" + <doc_to_target>  and runs it in
# the sandbox (src/evalkit/sandbox/scoring.py, build_programs). So the filter must return
# runnable code, and doc_to_target holds the tests.


def build_completion_programs(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    """lm-eval ``custom`` filter for completion-style code: the model continued the prompt
    (function signature + docstring), so the code is prompt + answer (as HumanEval)."""
    return [[doc["prompt"] + r for r in rs] for rs, doc in zip(resps, docs, strict=False)]


def extract_code(answer: str) -> str:
    """The last fenced code block of a chat answer (```python ... ```), else the whole answer."""
    blocks = re.findall(r"```[ \t]*[\w+-]*[ \t]*\n(.*?)```", answer or "", flags=re.S)
    return blocks[-1] if blocks else (answer or "")


def build_chat_programs(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    """lm-eval ``custom`` filter for chat-style code: keep only the code block."""
    return [[extract_code(r) for r in rs] for rs in resps]


# --------------------------------------------------------------------------- #
# Instruction following (evalkit_example_ifeval)
# --------------------------------------------------------------------------- #


def _words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text)


def _bullets(text: str) -> list[str]:
    return [line for line in text.splitlines() if re.match(r"^\s*[-*]\s+\S", line)]


def _is_json(text: str) -> bool:
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        json.loads(body)
        return True
    except ValueError:
        return False


# instruction id -> check(response, **kwargs) -> bool. Add new instruction types here.
CHECKS = {
    "length:max_words": lambda r, n: len(_words(r)) <= n,
    "length:min_words": lambda r, n: len(_words(r)) >= n,
    "case:lowercase": lambda r: r == r.lower(),
    "keywords:include": lambda r, words: all(re.search(rf"\b{re.escape(w)}\b", r, re.I) for w in words),
    "keywords:exclude": lambda r, words: not any(re.search(rf"\b{re.escape(w)}\b", r, re.I) for w in words),
    "format:bullets": lambda r, n: len(_bullets(r)) == n,
    "format:json": _is_json,
    "ending:phrase": lambda r, phrase: r.strip().endswith(phrase),
}


def ifeval_process_results(doc: dict, results: list[str]) -> dict:
    """Run every instruction's check on the answer.

    Returns:
        ``prompt_level_acc``: 1 if ALL instructions of the prompt are followed;
        ``inst_level_acc``: a LIST with one 0/1 per instruction (aggregated by
        ``agg_inst_level_acc`` over all instructions of all prompts).
    """
    response = results[0] or ""
    followed = []
    for instruction, kwargs in zip(doc["instruction_id_list"], doc["kwargs"], strict=True):
        if instruction not in CHECKS:
            raise ValueError(f"unknown instruction {instruction!r}: add a check to CHECKS in tasks/examples/utils.py")
        followed.append(bool(response.strip()) and CHECKS[instruction](response, **(kwargs or {})))
    return {"prompt_level_acc": int(all(followed)), "inst_level_acc": [int(f) for f in followed]}


def agg_inst_level_acc(items: list[list[int]]) -> float:
    """Aggregation over documents: the fraction of ALL instructions followed."""
    flat = [x for sub in items for x in sub]
    return sum(flat) / len(flat) if flat else 0.0
