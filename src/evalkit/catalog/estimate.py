"""Rough runtime estimates for the catalog.

These are planning numbers, not measurements. They assume ONE vLLM replica
serving a 7-8B model on one modern GPU with ~8 concurrent requests:

* LL  (one scoring request per answer option): ~20 requests/second
* PPL (rolling windows over a whole document):  ~5 documents/second
* GEN (up to a few hundred new tokens):         ~2 requests/second
* EXEC = GEN plus ~0.5 s sandbox execution per sample

Real speed depends on model size, prompt length, GPU and concurrency;
re-measure with a small partial run (``--limit 0.05``) before planning.
"""

from __future__ import annotations

from evalkit.catalog.inspect_task import TaskInfo

REQUESTS_PER_SECOND = {"LL": 20.0, "PPL": 5.0, "GEN": 2.0, "EXEC": 2.0}
EXEC_SECONDS_PER_SAMPLE = 0.5


def count_requests(info: TaskInfo) -> int:
    """Number of model requests a full run of the task sends.

    Args:
        info: Task description from ``inspect_task``.

    Returns:
        Requests (LL tasks send one per answer option).
    """
    if info.request_type == "LL":
        return round(info.n_docs * info.avg_choices)
    return info.n_docs


def estimate_seconds(info: TaskInfo) -> float:
    """Estimated wall-clock seconds for a full run of the task.

    Args:
        info: Task description from ``inspect_task``.

    Returns:
        Seconds, using the planning rates in this module's docstring.
    """
    rate = REQUESTS_PER_SECOND.get(info.request_type, 2.0)
    seconds = count_requests(info) / rate
    if info.request_type == "EXEC":
        seconds += info.n_docs * EXEC_SECONDS_PER_SAMPLE
    return seconds


def format_duration(seconds: float) -> str:
    """Human-friendly duration such as '45 s', '12 min' or '3.4 h'."""
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"
