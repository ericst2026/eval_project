"""Computations behind the error-analysis report (one task of one job).

Each function answers one "why does the model fail?" question from the
stored per-sample records. User guide: doc/user-guide/reports.html#error-analysis.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from evalkit.reports.diagnostics import predicted_option
from evalkit.stats import Z_95, wilson_interval

MIN_GROUP = 5  # smallest category size worth reporting
MAX_CATEGORIES = 30
# Document fields that hold the answer itself, not a category of question.
LABEL_FIELDS = {"answer", "answerkey", "answer_key", "label", "labels", "gold", "target", "correct_answer"}


def correctness(records: list[dict[str, Any]], metric: str, filter_name: str) -> dict[int, float]:
    """``{doc_id: value}`` of the headline metric (1/0 for right/wrong metrics)."""
    out = {}
    for r in records:
        value = r["filters"].get(filter_name, {}).get("metrics", {}).get(metric)
        if isinstance(value, (int, float)):
            out[r["doc_id"]] = float(value)
    return out


def is_binary(values: dict[int, float]) -> bool:
    """True if every value is 0 or 1 (a right/wrong metric)."""
    return bool(values) and all(v in (0.0, 1.0) for v in values.values())


def accuracy_with_interval(values: list[float]) -> dict[str, Any]:
    """Mean and 95% Wilson interval of right/wrong values."""
    n, right = len(values), int(sum(values))
    low, high = wilson_interval(right, n)
    return {"n": n, "right": right, "mean": right / n if n else None, "low": low, "high": high}


def mean_with_interval(values: list[float]) -> dict[str, Any]:
    """Mean with a 95% interval: Wilson for right/wrong values, normal otherwise (e.g. 1-10 scores)."""
    if all(v in (0.0, 1.0) for v in values):
        return accuracy_with_interval(values)
    n = len(values)
    mean = sum(values) / n if n else None
    if n < 2:
        return {"n": n, "mean": mean, "low": None, "high": None}
    se = (sum((v - mean) ** 2 for v in values) / (n - 1) / n) ** 0.5
    return {"n": n, "mean": mean, "low": mean - Z_95 * se, "high": mean + Z_95 * se}


def by_category(records: list[dict[str, Any]], values: dict[int, float]) -> dict[str, list[dict[str, Any]]]:
    """Mean score per value of each categorical document field (e.g. BBQ ``category``,
    MT-Bench ``category``).

    A field counts as categorical if it has 2..30 distinct values; groups
    smaller than MIN_GROUP are skipped (their accuracy would be noise).
    """
    fields: dict[str, dict[Any, list[float]]] = {}
    for r in records:
        if r["doc_id"] not in values:
            continue
        for key, value in (r.get("doc_meta") or {}).items():
            if key.lower() not in LABEL_FIELDS:
                fields.setdefault(key, {}).setdefault(value, []).append(values[r["doc_id"]])
    out = {}
    for key, groups in fields.items():
        if not 2 <= len(groups) <= MAX_CATEGORIES:
            continue
        rows = [{"value": v, **mean_with_interval(vals)} for v, vals in groups.items() if len(vals) >= MIN_GROUP]
        if len(rows) >= 2:
            out[key] = sorted(rows, key=lambda row: row["mean"])
    return out


def by_length(records: list[dict[str, Any]], values: dict[int, float], field: str) -> list[dict[str, Any]]:
    """Accuracy per quartile of ``prompt_tokens`` or ``output_tokens``."""
    pairs = sorted((r[field], values[r["doc_id"]]) for r in records
                   if r.get(field) is not None and r["doc_id"] in values)
    if len(pairs) < 4 * MIN_GROUP:
        return []
    size = len(pairs) // 4
    out = []
    for q in range(4):
        chunk = pairs[q * size:(q + 1) * size] if q < 3 else pairs[3 * size:]
        out.append({"range": f"{chunk[0][0]}-{chunk[-1][0]}", **accuracy_with_interval([v for _, v in chunk])})
    return out


def position_bias(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """How often each option position is predicted vs how often it is correct.

    A model that picks 'A' far more often than 'A' is right has a position
    bias, a common cause of errors that has nothing to do with knowledge.
    """
    predicted, gold, n = Counter(), Counter(), 0
    for r in records:
        choice = predicted_option(r)
        gold_index = r.get("gold")
        if isinstance(gold_index, str) and gold_index.isdigit():
            gold_index = int(gold_index)  # some tasks store the gold index as text
        if choice is None or not isinstance(gold_index, int):
            continue
        predicted[choice] += 1
        gold[gold_index] += 1
        n += 1
    return [{"position": i, "predicted": predicted[i] / n, "gold": gold[i] / n}
            for i in sorted(set(predicted) | set(gold))] if n else []


def acc_vs_acc_norm(records: list[dict[str, Any]]) -> dict[str, int] | None:
    """Where raw (acc) and length-normalized (acc_norm) choices disagree, who is right?"""
    counts = Counter()
    for r in records:
        metrics = r["filters"].get("none", {}).get("metrics", {})
        if "acc" in metrics and "acc_norm" in metrics and metrics["acc"] != metrics["acc_norm"]:
            counts["only_acc_norm_right" if metrics["acc_norm"] == 1 else "only_acc_right"] += 1
    return dict(counts) if counts else None


def confidence(records: list[dict[str, Any]], values: dict[int, float]) -> list[dict[str, Any]]:
    """Accuracy by confidence quartile (log-likelihood margin of the top option).

    Healthy models are more accurate when more confident; "confidently wrong"
    answers in the top quartile point at knowledge errors or label problems.
    """
    margins = []
    for r in records:
        options = [o["loglikelihood"] for o in r.get("options") or [] if o["loglikelihood"] is not None]
        if len(options) >= 2 and r["doc_id"] in values:
            top, second = sorted(options, reverse=True)[:2]
            margins.append((top - second, values[r["doc_id"]]))
    if len(margins) < 4 * MIN_GROUP:
        return []
    margins.sort()
    size = len(margins) // 4
    out = []
    for q in range(4):
        chunk = margins[q * size:(q + 1) * size] if q < 3 else margins[3 * size:]
        out.append({"quartile": q + 1, "margin": f"{chunk[0][0]:.2f}-{chunk[-1][0]:.2f}",
                    **accuracy_with_interval([v for _, v in chunk])})
    return out


def filter_agreement(records: list[dict[str, Any]], metric: str) -> dict[str, int] | None:
    """For tasks with strict and flexible answer extraction (e.g. GSM8K).

    * right only with flexible extraction -> the reasoning was fine but the
      answer FORMAT was wrong
    * wrong with both -> a real reasoning / knowledge error
    """
    counts = Counter()
    for r in records:
        strict = r["filters"].get("strict-match", {}).get("metrics", {}).get(metric)
        flexible = r["filters"].get("flexible-extract", {}).get("metrics", {}).get(metric)
        if strict is None or flexible is None:
            return None
        key = {(1, 1): "both_right", (0, 1): "format_error", (1, 0): "strict_only", (0, 0): "both_wrong"}
        counts[key[(int(strict), int(flexible))]] += 1
    return dict(counts) or None
