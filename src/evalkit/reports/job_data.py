"""Read one stored job in the shape reports need.

Every number in a report comes from here, i.e. from stored data; reports
never re-run a model (requirement R10).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from evalkit.storage import StorageBackend

# Headline metric per task, in order of preference. The report always shows
# ALL metrics; this only picks the one used in summaries and comparisons.
# acc_norm first because lm-eval / leaderboards quote it for ARC, HellaSwag,
# etc.; tasks without it fall through to acc, exact_match, ...
PRIMARY_METRICS = (
    "mt_bench_score", "simpleqa_correct",
    "acc_norm", "acc", "exact_match", "prompt_level_strict_acc", "pass@1", "pass_at_1",
    "f1", "em", "mc2", "score", "word_perplexity",
)
# For tasks with several answer-extraction filters, the stricter one is the
# headline (it is what the task's authors define as correct).
PRIMARY_FILTERS = ("strict-match", "none", "all", "get-answer", "flexible-extract")
NOT_PROPORTIONS = ("perplexity", "bits_per_byte", "bleu", "rouge", "ter", "chrf", "mt_bench")


@dataclass
class JobData:
    """A stored job: manifest, metric rows per task, and lazy sample access."""

    storage: StorageBackend
    job_id: str
    manifest: dict[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        self.manifest = self.storage.load_job(self.job_id)

    @cached_property
    def results(self) -> dict[str, dict[str, Any]]:
        """``{task: {"rows": [...], "context": {...}}}`` for finished tasks."""
        return self.storage.load_task_results(self.job_id)

    @property
    def tasks(self) -> list[str]:
        """Finished leaf tasks in manifest order."""
        return [t for t in self.manifest["tasks"] if t in self.results]

    def rows(self, task: str) -> list[dict[str, Any]]:
        """All metric rows of a task."""
        return self.results.get(task, {}).get("rows", [])

    def primary_row(self, task: str) -> dict[str, Any] | None:
        """The headline metric row of a task (see PRIMARY_METRICS)."""
        return choose_primary(self.rows(task))

    def samples(self, task: str) -> list[dict[str, Any]]:
        """Per-sample records of a task (read from storage each call)."""
        return list(self.storage.iter_samples(self.job_id, task))

    def sample_values(self, task: str, metric: str, filter_name: str) -> dict[int, float]:
        """``{doc_id: per-document metric value}`` for scalar metrics."""
        values = {}
        for record in self.storage.iter_samples(self.job_id, task):
            value = record["filters"].get(filter_name, {}).get("metrics", {}).get(metric)
            if isinstance(value, (int, float)):
                values[record["doc_id"]] = float(value)
        return values

    @property
    def is_partial(self) -> bool:
        """True if any task was evaluated on a subset."""
        return any(not r["context"]["subset"]["is_full"] for r in self.results.values())


def choose_primary(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the headline row by metric, then filter preference."""
    if not rows:
        return None

    def rank(row: dict[str, Any]) -> tuple[int, int]:
        metric_rank = PRIMARY_METRICS.index(row["metric"]) if row["metric"] in PRIMARY_METRICS else 99
        filter_rank = PRIMARY_FILTERS.index(row["filter"]) if row["filter"] in PRIMARY_FILTERS else 99
        return metric_rank, filter_rank

    return min(rows, key=rank)


def describe_subset(subset: dict[str, Any]) -> str:
    """Human-readable subset definition, e.g. 'random 60 (seed 1)' or 'full'."""
    limits = subset.get("entry_limits")
    per_entry = ("; suite limits per task: " + ", ".join(f"{k} {_size(v)}" for k, v in limits.items())
                 if limits else "")
    if subset["mode"] == "full":
        return ("full" if not limits else f"full except suite limits (random, seed {subset['seed']})") + per_entry
    seed = f" (seed {subset['seed']})" if subset["mode"] == "random" else ""
    return f"{subset['mode']} {_size(subset['size'])}{seed}{per_entry}"


def _size(size: float) -> str:
    return f"{size:.0%}" if size < 1 else f"{int(size)}"


# Bounded scales that are not proportions (intervals are clipped to them in reports).
METRIC_RANGES = {"mt_bench_score": (1.0, 10.0)}


def metric_range(metric: str) -> tuple[float, float] | None:
    """The possible range of a metric's values, if bounded (proportions: 0-1)."""
    if metric in METRIC_RANGES:
        return METRIC_RANGES[metric]
    return (0.0, 1.0) if is_proportion(metric) else None


def is_proportion(metric: str) -> bool:
    """True for metrics that are fractions in [0, 1] (shown as percentages)."""
    return not any(word in metric for word in NOT_PROPORTIONS)
