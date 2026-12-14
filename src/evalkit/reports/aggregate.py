"""Combine leaf-task scores into suite-entry scores (e.g. 57 MMLU subjects -> mmlu).

We use the same rule as lm-eval's group aggregation (``weight_by_size``):
a mean of the leaf scores weighted by the number of evaluated documents.
Because the leaves are disjoint document sets, the standard error combines
as ``sqrt(sum(w_i² × SE_i²))`` with weights ``w_i = n_i / N``.
User guide: doc/user-guide/statistics.html#group-scores.
"""

from __future__ import annotations

import math
from typing import Any

from evalkit.reports.job_data import JobData
from evalkit.stats import ci95


def entry_scores(job: JobData) -> list[dict[str, Any]]:
    """One row per suite entry: weighted headline score over its leaf tasks.

    Leaf tasks whose headline metric differs from the entry's majority
    metric are left out (and counted), so we never average apples and pears.
    """
    by_entry: dict[str, list[dict[str, Any]]] = {}
    for task in job.tasks:
        row = job.primary_row(task)
        if row is not None and row["value"] is not None:
            entry = job.manifest["tasks"][task]["suite_entry"]
            by_entry.setdefault(entry, []).append(row)
    return [_combine(entry, rows) for entry, rows in by_entry.items()]


def _combine(entry: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [(r["metric"], r["filter"]) for r in rows]
    metric, filter_name = max(set(keys), key=keys.count)
    used = [r for r in rows if (r["metric"], r["filter"]) == (metric, filter_name)]
    total = sum(r["n_evaluated"] or 0 for r in used)
    value = sum(r["value"] * (r["n_evaluated"] or 0) for r in used) / total if total else None
    if total and all(r["stderr"] is not None for r in used):
        stderr = math.sqrt(sum(((r["n_evaluated"] or 0) / total) ** 2 * r["stderr"] ** 2 for r in used))
    else:
        stderr = None
    low, high = ci95(value, stderr)
    return {
        "entry": entry, "metric": metric, "filter": filter_name, "value": value, "stderr": stderr,
        "ci95_low": low, "ci95_high": high, "n_evaluated": total,
        "n_total": sum(r["n_total"] or 0 for r in used), "n_tasks": len(used),
        "n_tasks_skipped": len(rows) - len(used),
    }
