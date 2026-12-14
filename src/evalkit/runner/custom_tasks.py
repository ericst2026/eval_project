"""Run one custom evaluation (e.g. MT-Bench) as a task of a job.

Produces the same stored outputs as lm-eval tasks (subset, records, metric
rows), so resume, statistics and every report work unchanged.
"""

from __future__ import annotations

import logging
from typing import Any

from evalkit.config import ModelProfile, load_model_profile
from evalkit.errors import EvalkitError, RunError
from evalkit.evaluations import EvaluationContext, get_evaluation
from evalkit.runner.job import RunRequest, now_iso
from evalkit.runner.results import derived_metric_row, scalar_metric_row
from evalkit.runner.task_state import ensure_subset, row_context, set_task_status
from evalkit.storage import StorageBackend

log = logging.getLogger(__name__)


def run_custom_task(task: Any, job: dict, request: RunRequest, profile: ModelProfile, storage: StorageBackend,
                    revisions: dict) -> None:
    """Run ``task`` (a planned custom evaluation) and store its results."""
    evaluation = get_evaluation(task.name)
    job_id = job["job_id"]
    subset = ensure_subset(storage, job_id, task.name, request.subset, task.n_total)
    started = now_iso()
    set_task_status(storage, job, task.name, "running", n_docs=subset["n_selected"])
    log.info("running %s (%d of %d items)", task.name, subset["n_selected"], task.n_total)
    context = EvaluationContext(
        model=profile,
        judge_profile=load_model_profile(request.judge) if request.judge else None,
        indices=subset["indices"],
        cache_file=storage.work_dir(job_id) / f"{task.name}_cache.jsonl",  # answers + judgments (resume)
    )
    try:
        output = evaluation.run(context)
    except EvalkitError:
        set_task_status(storage, job, task.name, "failed", error="see the error message")
        raise
    except Exception as exc:
        set_task_status(storage, job, task.name, "failed", error=f"{type(exc).__name__}: {exc}"[:500])
        raise RunError(f"task {task.name} failed: {exc}. Continue with `python main.py run --resume {job_id} ...`") \
            from exc

    storage.save_samples(job_id, task.name, output.records)
    row_ctx = row_context(job, task, profile, subset, started, "done (judge)" if evaluation.needs_judge else "done",
                          revisions) | output.context
    rows = [scalar_metric_row(task.name, metric, filter_name, list(values.values()),
                              output.higher_is_better.get(metric, True),
                              output.n_totals.get(filter_name, task.n_total), None, row_ctx)
            for (metric, filter_name), values in sorted(output.values.items(), key=_row_order)]
    rows += [derived_metric_row(task.name, item, output.higher_is_better.get(item["metric"], True), task.n_total,
                                row_ctx) for item in output.derived]
    storage.save_task_result(job_id, task.name, {"task": task.name, "rows": rows, "context": row_ctx})
    set_task_status(storage, job, task.name, "done")


def _row_order(item: tuple) -> tuple:
    # "all" first (the headline), then turns, then categories
    filter_name = item[0][1]
    return (0 if filter_name == "all" else 1 if filter_name.startswith("turn") else 2, filter_name)
