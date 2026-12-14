"""Machine-readable progress events of a running job, one log line each.

Every event is ONE line on the ``evalkit.progress`` logger::

    INFO evalkit.progress: EVALKIT_PROGRESS {"event": "task_done", "job_id": ..., ...}

so a program that starts ``python main.py run`` (e.g. the eval_dashboard web
service) can follow the job by reading the process output: which task runs now,
how many of how many are finished, and which ones are still to come. The JSON
after the ``EVALKIT_PROGRESS`` marker is stable; humans read the normal log lines.

Events (fields beyond ``event``, ``job_id``, ``time``):

* ``plan``         ``model``, ``suite``, ``resumed``, ``tasks``: every leaf task in run order with
                   ``name``, ``entry`` (suite entry), ``request_type``, ``n_docs`` (documents to
                   evaluate), ``status`` (``pending`` or ``done`` when resumed); plus the counters below.
* ``task_start``   ``task``, ``entry``, ``index`` (1-based position in the plan), ``n_docs``
* ``task_done``    ``task``, ``entry``, ``status`` (``done`` / ``awaiting_sandbox``)
* ``task_failed``  ``task``, ``entry``, ``error``
* ``task_skip``    ``task``, ``entry``, ``status`` (already finished in an earlier attempt)
* ``job_done``     ``status`` (``finished`` / ``failed``)

Every event also carries the counters ``n_tasks``, ``n_done``, ``n_failed`` and
``remaining`` (names of the tasks not finished yet, in run order).
User guide: doc/user-guide/running.html#progress-events.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from evalkit.runner.job import now_iso

MARKER = "EVALKIT_PROGRESS"
FINISHED = ("done", "awaiting_sandbox")

log = logging.getLogger("evalkit.progress")


def emit(event: str, job: dict[str, Any], **fields: Any) -> None:
    """Log one progress event of ``job`` (its manifest) with the current counters."""
    tasks = job.get("tasks", {})
    statuses = {name: info.get("status") for name, info in tasks.items()}
    record = {
        "event": event,
        "job_id": job.get("job_id"),
        "time": now_iso(),
        **fields,
        "n_tasks": len(statuses),
        "n_done": sum(s in FINISHED for s in statuses.values()),
        "n_failed": sum(s == "failed" for s in statuses.values()),
        "remaining": [name for name, s in statuses.items() if s not in FINISHED],
    }
    log.info("%s %s", MARKER, json.dumps(record, ensure_ascii=False, default=str))


def emit_plan(job: dict[str, Any], resumed: bool, n_docs: dict[str, int]) -> None:
    """The full task list of a job, sent once when the job starts or resumes.

    Args:
        job: The job manifest.
        resumed: True when an interrupted job continues (``--resume``).
        n_docs: Documents each task will evaluate (after ``--limit`` and suite limits).
    """
    tasks = [{"name": name, "entry": info.get("suite_entry"), "request_type": info.get("request_type"),
              "n_docs": n_docs.get(name, info.get("n_total")), "status": info.get("status") or "pending"}
             for name, info in job.get("tasks", {}).items()]
    emit("plan", job, model=job.get("model", {}).get("name"), suite=job.get("suite", {}).get("name"),
         resumed=resumed, tasks=tasks)


def task_fields(job: dict[str, Any], task: str) -> dict[str, Any]:
    """``task``, ``entry`` and 1-based ``index`` of a task in the job's plan."""
    names = list(job.get("tasks", {}))
    info = job["tasks"].get(task, {})
    return {"task": task, "entry": info.get("suite_entry"), "index": names.index(task) + 1 if task in names else None}

