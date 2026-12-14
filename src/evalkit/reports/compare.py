"""Statistics for comparing jobs: per-metric differences, paired when possible.

Paired test conditions (both must hold, otherwise the unpaired formula is used):

1. Both jobs scored exactly the same documents (same doc ids).
2. The metric is a mean of per-document values (the stored aggregate equals
   the mean of the per-sample values), e.g. accuracy, exact match, F1.
   Corpus-level metrics such as BLEU are not.

User guide: doc/user-guide/statistics.html#comparing-jobs.
"""

from __future__ import annotations

from typing import Any

from evalkit.reports.job_data import JobData
from evalkit.stats import paired_difference, unpaired_difference

MEAN_TOLERANCE = 1e-6


def compare_metric(base: JobData, other: JobData, task: str, base_row: dict, other_row: dict) -> dict[str, Any]:
    """Difference ``other - base`` for one task/metric/filter, with test details."""
    metric, filter_name = base_row["metric"], base_row["filter"]
    base_values = base.sample_values(task, metric, filter_name)
    other_values = other.sample_values(task, metric, filter_name)
    pairable = (
        base_values and set(base_values) == set(other_values)
        and _is_mean_of(base_values, base_row["value"]) and _is_mean_of(other_values, other_row["value"])
    )
    if pairable:
        ids = sorted(base_values)
        result = paired_difference([base_values[i] for i in ids], [other_values[i] for i in ids])
    else:
        result = unpaired_difference(base_row["value"], base_row["stderr"], other_row["value"], other_row["stderr"])
        result["why_unpaired"] = _why_unpaired(base_values, other_values, base_row, other_row)
    return {"task": task, "metric": metric, "filter": filter_name, "base": base_row["value"],
            "other": other_row["value"], "higher_is_better": base_row.get("higher_is_better"), **result}


def holm_adjust(results: list[dict[str, Any]], alpha: float = 0.05) -> None:
    """Add ``significant_holm`` to each result (Holm-Bonferroni step-down).

    Why: with many tasks some differences look significant by luck alone
    (about 5% of tests at alpha=0.05). Holm keeps the chance of ANY false
    "significant" across the whole comparison below alpha.
    """
    tested = sorted((r for r in results if r.get("p_value") is not None), key=lambda r: r["p_value"])
    still_rejecting = True
    for rank, result in enumerate(tested):
        threshold = alpha / (len(tested) - rank)
        still_rejecting = still_rejecting and result["p_value"] <= threshold
        result["significant_holm"] = still_rejecting
    for result in results:
        result.setdefault("significant_holm", None)


def direction(result: dict[str, Any]) -> str:
    """'better', 'worse', 'no clear difference' or 'not testable' for ``other`` vs ``base``."""
    if result.get("significant") is None:
        return "not testable"
    if not result["significant"]:
        return "no clear difference"
    if result.get("higher_is_better") is None:
        return "changed"  # no direction is better (e.g. SimpleQA not_attempted rate)
    up = result["diff"] > 0
    better = up if result.get("higher_is_better") is not False else not up
    return "better" if better else "worse"


def setting_differences(jobs: list[JobData]) -> list[str]:
    """Differences in settings (other than the model itself) that affect comparability."""
    warnings = []
    checks = {
        "chat template": lambda j: j.manifest["model"].get("apply_chat_template"),
        "generation settings": lambda j: j.manifest["model"].get("gen_kwargs"),
        "max_gen_toks": lambda j: j.manifest["model"].get("max_gen_toks"),
        "system instruction": lambda j: j.manifest["model"].get("system_instruction"),
        "subset": lambda j: j.manifest["subset"],
        # judged scores (MT-Bench) are only comparable with the same judge
        "judge model": lambda j: j.manifest["settings"].get("judge"),
        "lm-eval version": lambda j: (j.manifest["versions"]["lm_eval"], j.manifest["versions"]["lm_eval_commit"]),
        "lm-eval local changes": lambda j: j.manifest["versions"].get("lm_eval_local_changes"),
    }
    for label, get in checks.items():
        values = [get(j) for j in jobs]
        if any(v != values[0] for v in values[1:]):
            warnings.append(f"Different {label}: " + "; ".join(f"`{j.job_id}`: {v}" for j, v in zip(jobs, values,
                                                                                                    strict=True)))
    warnings += _per_task_differences(jobs)
    return warnings


def _per_task_differences(jobs: list[JobData]) -> list[str]:
    warnings = []
    common = set(jobs[0].tasks).intersection(*(j.tasks for j in jobs[1:]))
    for task in sorted(common):
        shots = {j.job_id: j.results[task]["rows"][0]["num_fewshot"] for j in jobs if j.rows(task)}
        if len(set(shots.values())) > 1:
            warnings.append(f"`{task}`: different few-shot counts {shots}")
        revisions = {j.job_id: j.results[task]["context"].get("dataset_revision") for j in jobs}
        if len(set(revisions.values())) > 1:
            warnings.append(f"`{task}`: different dataset revisions {revisions}")
    return warnings


def _is_mean_of(values: dict[int, float], aggregate: float | None) -> bool:
    if aggregate is None or not values:
        return False
    return abs(sum(values.values()) / len(values) - aggregate) <= MEAN_TOLERANCE


def _why_unpaired(base_values: dict, other_values: dict, base_row: dict, other_row: dict) -> str:
    if not base_values or not other_values:
        return "corpus-level metric (no per-document scores, e.g. F1, BLEU, perplexity)"
    if set(base_values) != set(other_values):
        overlap = len(set(base_values) & set(other_values))
        return f"different documents ({overlap} shared of {len(base_values)} / {len(other_values)})"
    return "metric is not a mean of per-document values"
