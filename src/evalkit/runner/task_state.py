"""Shared per-task bookkeeping for the executor and custom evaluations:
subset selection/reuse, task status, and the context stored with every metric row."""

from __future__ import annotations

from typing import Any

from evalkit.config import ModelProfile
from evalkit.runner import progress
from evalkit.runner.job import now_iso
from evalkit.runner.subset import SubsetSpec, choose_indices, subset_record
from evalkit.storage import StorageBackend


def ensure_subset(storage: StorageBackend, job_id: str, task: str, spec: SubsetSpec, n_total: int) -> dict[str, Any]:
    """The task's stored subset, choosing and saving it on the first attempt.

    On resume the stored indices are reused, so the same documents are evaluated.
    """
    subset = storage.load_subset(job_id, task)
    if subset is None:
        subset = subset_record(spec, n_total, choose_indices(spec, n_total, task))
        storage.save_subset(job_id, task, subset)
    return subset


def set_task_status(storage: StorageBackend, job: dict, task: str, status: str, error: str | None = None,
                    n_docs: int | None = None) -> None:
    """Update one task's status in the job manifest, save it and log the progress event.

    ``n_docs`` (documents being evaluated) is only reported when the task starts.
    """
    job["tasks"][task]["status"] = status
    job["tasks"][task]["error"] = error
    storage.save_job(job)
    report_status(job, task, status, error, n_docs)


def report_status(job: dict, task: str, status: str, error: str | None = None, n_docs: int | None = None) -> None:
    """Send the progress event for a task's new status (doc/user-guide/running.html#progress-events)."""
    fields = progress.task_fields(job, task)
    if status == "running":
        progress.emit("task_start", job, **fields, n_docs=n_docs)
    elif status == "failed":
        progress.emit("task_failed", job, **fields, error=error)
    else:
        progress.emit("task_done", job, **fields, status=status)


def row_context(job: dict, task: Any, profile: ModelProfile, subset: dict, started: str, scoring: str,
                revisions: dict) -> dict[str, Any]:
    """Fields copied into every metric row of a task (what, how, which versions)."""
    repo = task.dataset.split(" / ")[0]
    return {
        "job_id": job["job_id"],
        "model": profile.name,
        "served_model_name": profile.served_model_name,
        "request_type": task.request_type,
        "apply_chat_template": profile.apply_chat_template,
        "chat_template_args": profile.chat_template_args,
        "gen_kwargs": profile.gen_kwargs,
        "subset": {k: v for k, v in subset.items() if k != "indices"}
                  | {"indices_file": f"tasks/{task.name}/subset.json"},
        "dataset": task.dataset,
        "dataset_revision": revisions.get(repo),
        "lm_eval_version": job["versions"]["lm_eval"],
        "lm_eval_commit": job["versions"]["lm_eval_commit"],
        "scoring": scoring,
        "started_at": started,
        "finished_at": now_iso(),
    }
