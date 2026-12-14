"""SuperGPQA helpers: the official 5-shot chain-of-thought prompt and answer extraction.

From github.com/SuperGPQA/SuperGPQA (copied 2026-11-26):
* five_shot_prompt.yaml = config/prompt/five-shot.yaml (one template, ``{}`` = question + options);
* question + options as infer/data_loader.py builds them: question, then ``A) ...`` lines;
* answer_patterns.json = the regexes of eval/eval.py; five-shot extraction as calculate_accuracy:
  label in the response up to the next "Question:", else by option text, else in the whole response.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
LETTERS = "ABCDEFGHIJ"
SLOT = "<<SLOT>>"


@lru_cache(maxsize=1)
def _template() -> str:
    return yaml.safe_load((HERE / "five_shot_prompt.yaml").read_text(encoding="utf-8"))["prompt_format"][0]


@lru_cache(maxsize=1)
def _patterns() -> dict:
    return json.loads((HERE / "answer_patterns.json").read_text(encoding="utf-8"))


def doc_to_text(doc: dict) -> str:
    question = doc["question"] + "\n" + "\n".join(f"{chr(65 + i)}) {o}" for i, o in enumerate(doc["options"]))
    return _template().format(question)


def _search(pattern: str, text: str, flags: int = 0):
    try:
        return re.search(pattern, text, flags)
    except re.error:
        return None


def extract_option_labels(text: str, options: str = LETTERS) -> str | None:
    text = text.rstrip()
    last_line = text.split("\n")[-1]
    option_str = "".join(chr(65 + i) for i in range(len(options)))
    patterns = [p.replace(SLOT, option_str) for p in _patterns()["label_patterns"]]
    for source in (last_line, text):
        for pattern in patterns:
            match = _search(pattern, source, re.IGNORECASE)
            if match:
                return match.group(1)
    return None


def extract_option_content(text: str, options_content: list[str]) -> str | None:
    escaped = [re.escape(o) for o in options_content]
    text = text.rstrip()
    last_line = text.split("\n")[-1]
    patterns = [p.replace(SLOT, "|".join(escaped)) for p in _patterns()["content_patterns"]]
    for source in (last_line, text):
        for pattern in patterns:
            match = _search(pattern, source)
            if match:
                return options_content[escaped.index(match.group(1))] if match.group(1) in escaped else match.group(1)
    return None


def _by_content(text: str, options: list[str]) -> str | None:
    content = extract_option_content(text, options)
    return chr(options.index(content) + 65) if content in options else None


def extract_answer(response: str, options: list[str]) -> str | None:
    """Official five-shot extraction (calculate_accuracy, mode 'five-shot')."""
    first = response.split("Question:")[0]
    return (extract_option_labels(first) or _by_content(first, options)
            or extract_option_labels(response) or _by_content(response, options))


def process_results(doc: dict, results: list[str]) -> dict[str, int]:
    predicted = extract_answer(results[0], doc["options"])
    return {"exact_match": int(predicted is not None and predicted.upper() == doc["answer_letter"])}
