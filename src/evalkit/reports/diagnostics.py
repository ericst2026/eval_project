"""Per-task diagnostics computed from per-sample records.

These turn a score into an explanation: is it better than guessing? Did the
model fail to follow the answer format, run out of tokens, or hit errors?
User guide: doc/user-guide/reports.html#diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Answers lm-eval's filters produce when no answer could be extracted.
INVALID_EXTRACTIONS = {"[invalid]", "", "None"}
TRUNCATION_RATIO = 0.98  # output used >= 98% of max_gen_toks -> probably cut off


@dataclass
class TaskDiagnostics:
    """Quick facts about one task's samples."""

    n_records: int
    chance_level: float | None  # expected score of random guessing (LL tasks)
    extraction_failures: dict[str, int]  # per filter
    truncated: int
    request_errors: int
    empty_outputs: int
    mean_prompt_tokens: float | None
    mean_output_tokens: float | None
    mean_latency_s: float | None


def diagnose(records: list[dict[str, Any]], max_gen_toks: int | None) -> TaskDiagnostics:
    """Compute :class:`TaskDiagnostics` for one task.

    Args:
        records: Per-sample records of the task.
        max_gen_toks: The profile's generation limit (for truncation checks).
    """
    return TaskDiagnostics(
        n_records=len(records),
        chance_level=chance_level(records),
        extraction_failures=_extraction_failures(records),
        truncated=_count_truncated(records, max_gen_toks),
        request_errors=sum(1 for r in records if r.get("request_errors")),
        empty_outputs=sum(1 for r in records if r.get("outputs") is not None
                          and all(not str(o).strip() for o in r["outputs"])),
        mean_prompt_tokens=_mean(r.get("prompt_tokens") for r in records),
        mean_output_tokens=_mean(r.get("output_tokens") for r in records),
        mean_latency_s=_mean(r.get("latency_s") for r in records),
    )


def chance_level(records: list[dict[str, Any]]) -> float | None:
    """Accuracy a uniform random guesser would get: mean of 1 / number of options.

    Only defined for multiple-choice (LL) tasks. Why it matters: 30% on a
    4-option task is barely above the 25% a coin would get.
    """
    counts = [len(r["options"]) for r in records if r.get("options")]
    if not counts:
        return None
    return sum(1 / k for k in counts) / len(counts)


def predicted_option(record: dict[str, Any], normalized: bool = False) -> int | None:
    """Index of the option the model scored highest.

    With ``normalized`` the log-likelihood is divided by the option's length
    in characters, the same idea as lm-eval's ``acc_norm`` (which removes the
    bias against long answers). See doc/user-guide/concepts.html#acc-vs-acc_norm.
    """
    options = record.get("options") or []
    if not options or any(o["loglikelihood"] is None for o in options):
        return None

    def score(option: dict[str, Any]) -> float:
        if not normalized:
            return option["loglikelihood"]
        return option["loglikelihood"] / max(1, len(option["text"] or ""))

    return max(range(len(options)), key=lambda i: score(options[i]))


def _extraction_failures(records: list[dict[str, Any]]) -> dict[str, int]:
    failures: dict[str, int] = {}
    for record in records:
        if record.get("request_type") not in ("GEN", "EXEC"):
            continue
        for name, entry in record["filters"].items():
            extracted = entry.get("extracted")
            if extracted is None:
                continue  # this filter does not extract an answer (e.g. MT-Bench "all"/"category:*")
            values = extracted if isinstance(extracted, list) else [extracted]
            if all(str(v).strip() in INVALID_EXTRACTIONS for v in values):
                failures[name] = failures.get(name, 0) + 1
    return failures


def _count_truncated(records: list[dict[str, Any]], max_gen_toks: int | None) -> int:
    if not max_gen_toks:
        return 0
    limit = TRUNCATION_RATIO * max_gen_toks
    return sum(1 for r in records if (r.get("output_tokens") or 0) >= limit)


def _mean(values: Any) -> float | None:
    numbers = [v for v in values if isinstance(v, (int, float))]
    return sum(numbers) / len(numbers) if numbers else None
