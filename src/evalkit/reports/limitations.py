"""Collect every limitation of a job so reports can state them plainly (R10)."""

from __future__ import annotations

from typing import Any

from evalkit.reports.job_data import JobData, describe_subset

SMALL_SAMPLE = 100  # below this many documents, intervals are wide
MOCK_MODELS = {"mock-model"}


def job_limitations(job: JobData) -> list[str]:
    """Plain-language list of everything that limits how far results can be trusted."""
    notes: list[str] = []
    manifest = job.manifest
    if manifest["model"].get("served_model_name") in MOCK_MODELS:
        notes.append("The model is the evalkit MOCK server: scores are meaningless and only test the pipeline.")
    if manifest["status"] != "finished":
        notes.append(f"The job status is '{manifest['status']}': results may be incomplete.")
    notes += _task_status_notes(manifest)
    notes += _subset_notes(job)
    capped = {t: c for t in job.tasks if (c := job.results[t]["context"].get("answer_budget_capped"))}
    if capped:
        listing = "; ".join(f"`{t}` {c['task_limit']:,} -> {c['used']:,}" for t, c in capped.items())
        notes.append(f"Answer budget shortened to fit max_length ({listing} new tokens): the task asks for more "
                     "than the context window leaves next to its prompts. Long answers may be cut off, so "
                     "scores can be lower than with the full budget.")
    small = [t for t in job.tasks if (job.primary_row(t) or {}).get("n_evaluated", 0) < SMALL_SAMPLE]
    if small:
        notes.append(f"{len(small)} task(s) have fewer than {SMALL_SAMPLE} evaluated documents, so their "
                     f"intervals are wide: {_names(small)}.")
    no_se = [t for t in job.tasks if any(r["stderr"] is None for r in job.rows(t))]
    if no_se:
        notes.append(f"Some metrics have no standard error (too few documents, or bootstrap disabled): "
                     f"{_names(no_se)}. Their uncertainty is unknown, not zero.")
    changes = manifest["versions"].get("lm_eval_local_changes") or []
    if changes:
        notes.append(f"lm-eval {manifest['versions']['lm_eval']} was run with {len(changes)} local change(s): "
                     f"{'; '.join(changes)} (details: doc/development/LM_EVAL_CHANGES.html).")
    return notes


def _task_status_notes(manifest: dict[str, Any]) -> list[str]:
    notes = []
    by_status: dict[str, list[str]] = {}
    for name, task in manifest["tasks"].items():
        by_status.setdefault(task["status"], []).append(name)
    if by_status.get("awaiting_sandbox"):
        notes.append(f"Code-execution tasks were generated but NOT scored yet (they need the sandbox): "
                     f"{_names(by_status['awaiting_sandbox'])}.")
    for status in ("failed", "pending", "running"):
        if by_status.get(status):
            notes.append(f"{len(by_status[status])} task(s) are '{status}' and have no results: "
                         f"{_names(by_status[status])}.")
    return notes


def _subset_notes(job: JobData) -> list[str]:
    partial = [t for t in job.tasks if not job.results[t]["context"]["subset"]["is_full"]]
    if not partial:
        return []
    subset = job.manifest["subset"]
    extra = (" The first documents of a dataset are often not representative (datasets can be sorted by "
             "topic or difficulty)." if subset["mode"] == "first" else "")
    return [f"PARTIAL RESULTS: {len(partial)} task(s) were evaluated on a subset ({describe_subset(subset)}) "
            "of their documents, not the full benchmark. Do not compare these numbers with published "
            f"full-benchmark scores.{extra}"]


def _names(tasks: list[str], limit: int = 8) -> str:
    shown = ", ".join(f"`{t}`" for t in tasks[:limit])
    return shown + (f" and {len(tasks) - limit} more" if len(tasks) > limit else "")
