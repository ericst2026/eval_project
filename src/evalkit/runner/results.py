"""Turn lm-eval's result dict for one task into evalkit metric rows.

One row per (metric, filter), e.g. GSM8K gives ``exact_match/strict-match``
AND ``exact_match/flexible-extract``; LL tasks give ``acc`` AND ``acc_norm``.
Every row carries what is needed to interpret it on its own: value,
stderr, 95% CI, how many documents it is based on, the subset, the settings
and the versions (spec section 4). User guide: doc/user-guide/results.html.
"""

from __future__ import annotations

import math
from typing import Any

from evalkit.stats import ci95, to_float


def derived_metric_row(task: str, item: dict[str, Any], higher_is_better: bool | None, n_total: int,
                       context: dict[str, Any]) -> dict[str, Any]:
    """A metric row whose value and stderr were computed by an evaluation itself
    (e.g. a ratio with a bootstrap stderr), see ``EvaluationOutput.derived``."""
    low, high = ci95(item["value"], item.get("stderr"))
    return {"task": task, "metric": item["metric"], "filter": item.get("filter", "none"), "value": item["value"],
            "stderr": item.get("stderr"), "ci95_low": low, "ci95_high": high, "higher_is_better": higher_is_better,
            "n_evaluated": item["n_evaluated"], "n_total": n_total, "num_fewshot": None, **context}


def scalar_metric_row(task: str, metric: str, filter_name: str, values: list[float], higher_is_better: bool,
                      n_total: int, num_fewshot: int | None, context: dict[str, Any]) -> dict[str, Any]:
    """A metric row computed by evalkit itself from per-document values.

    Used where scoring happens outside lm-eval (sandbox). The standard error
    is lm-eval's ``mean_stderr``: sample standard deviation / sqrt(n).
    """
    n = len(values)
    mean = sum(values) / n if n else None
    stderr = (math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n) if n > 1 else None)
    low, high = ci95(mean, stderr)
    return {"task": task, "metric": metric, "filter": filter_name, "value": mean, "stderr": stderr,
            "ci95_low": low, "ci95_high": high, "higher_is_better": higher_is_better, "n_evaluated": n,
            "n_total": n_total, "num_fewshot": num_fewshot, **context}


def metric_rows(task: str, lm_results: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the metric rows of ``task``.

    Args:
        task: Leaf task name.
        lm_results: The dict returned by ``lm_eval.simple_evaluate``.
        context: Job-level fields copied into every row (model, subset,
            settings, versions, timestamps).

    Returns:
        A list of rows (plain dicts).
    """
    values = lm_results["results"].get(task, {})
    counts = lm_results.get("n-samples", {}).get(task, {})
    higher = lm_results.get("higher_is_better", {}).get(task, {})
    rows = []
    for key, raw in values.items():
        if "," not in key or "_stderr," in key:
            continue
        metric, filter_name = key.split(",", 1)
        if metric == "bypass":
            continue  # placeholder lm-eval uses in predict_only mode, not a score
        value = to_float(raw)
        stderr = to_float(values.get(f"{metric}_stderr,{filter_name}"))
        low, high = ci95(value, stderr)
        rows.append({
            "task": task,
            "metric": metric,
            "filter": filter_name,
            "value": value,
            "stderr": stderr,
            "ci95_low": low,
            "ci95_high": high,
            "higher_is_better": higher.get(metric),
            "n_evaluated": counts.get("effective"),
            "n_total": counts.get("original"),
            "num_fewshot": lm_results.get("n-shot", {}).get(task),
            **context,
        })
    return rows
