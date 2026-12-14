"""Base interface for storage backends (an R8 extension point).

A storage backend keeps everything a job produces:

* the job manifest (what was run, how, with which versions, status)
* per task: the subset definition, the metric rows and the per-sample records

Reports only read through this interface, so they work with any backend.
How to add one: doc/development/extending/storage.html.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class StorageBackend(ABC):
    """Where jobs and their results are stored."""

    #: Name used in configuration (e.g. ``files``, ``mongo``).
    name: str = ""

    # --- jobs ---------------------------------------------------------------
    @abstractmethod
    def save_job(self, job: dict[str, Any]) -> None:
        """Create or overwrite the manifest of ``job["job_id"]``."""

    @abstractmethod
    def load_job(self, job_id: str) -> dict[str, Any]:
        """Return a job manifest. Raises StorageError if it does not exist."""

    @abstractmethod
    def list_jobs(self) -> list[dict[str, Any]]:
        """All job manifests, newest first."""

    # --- per task -----------------------------------------------------------
    @abstractmethod
    def save_subset(self, job_id: str, task: str, subset: dict[str, Any]) -> None:
        """Store which documents of ``task`` this job evaluates."""

    @abstractmethod
    def load_subset(self, job_id: str, task: str) -> dict[str, Any] | None:
        """The stored subset, or None if not chosen yet."""

    @abstractmethod
    def save_task_result(self, job_id: str, task: str, result: dict[str, Any]) -> None:
        """Store the metric rows of a finished task (marks the task done)."""

    @abstractmethod
    def load_task_results(self, job_id: str) -> dict[str, dict[str, Any]]:
        """``{task: result}`` for every finished task of the job."""

    @abstractmethod
    def save_samples(self, job_id: str, task: str, records: list[dict[str, Any]]) -> None:
        """Store the per-sample records of a task (replaces earlier ones)."""

    @abstractmethod
    def iter_samples(self, job_id: str, task: str) -> Iterator[dict[str, Any]]:
        """Yield the per-sample records of a task."""

    # --- local scratch space --------------------------------------------------
    @abstractmethod
    def work_dir(self, job_id: str) -> Path:
        """A local folder for caches and logs of a running job (always on disk,
        whatever the backend, because lm-eval's request cache is a file)."""
