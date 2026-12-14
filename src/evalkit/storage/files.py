"""Reference storage backend: plain JSON / JSONL files under ``outputs/jobs/``.

Layout of one job::

    outputs/jobs/<job_id>/
        job.json                                manifest (settings, versions, status)
        tasks/<task>/subset.json                a benchmark without subtasks (e.g. gsm8k):
        tasks/<task>/result.json                  metric rows (written last = task done)
        tasks/<task>/samples.jsonl                one record per evaluated document
        tasks/<benchmark>/summary.json          a benchmark with subtasks (e.g. mmlu): its overall
        tasks/<benchmark>/summary.md              result over the finished subtasks
        tasks/<benchmark>/<subtask>/...         each subtask: subset.json, result.json, samples.jsonl
        work/request_cache_rank0.db             lm-eval request cache (enables resume)
        work/requests.jsonl                     per-request latency log

``<benchmark>`` is the suite entry the subtask came from. Jobs written before
this layout (2026-11-24) keep every subtask directly under ``tasks/``; they are
read as they are, and ``python main.py jobs --regroup JOB`` moves them.

Files are human-readable on purpose: you can open any of them in an editor.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from evalkit import paths
from evalkit.errors import StorageError
from evalkit.storage.base import StorageBackend


def _json_default(obj: Any) -> Any:
    # numpy scalars and other odd values from lm-eval
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def _write_json(path: Path, data: Any) -> None:
    """Write atomically (temp file + rename) so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


class FileStorage(StorageBackend):
    """Stores each job in its own folder of JSON files."""

    name = "files"

    def __init__(self, root: Path | None = None) -> None:
        """Args:
            root: Folder that holds one sub-folder per job (default outputs/jobs).
        """
        self.root = root or paths.OUTPUT_DIR / "jobs"
        self._entry_cache: dict[str, dict[str, str]] = {}

    def _job_dir(self, job_id: str) -> Path:
        return self.root / job_id

    def _entries(self, job_id: str) -> dict[str, str]:
        """``{task: suite entry}`` of a job (cached; refreshed by save_job)."""
        if job_id not in self._entry_cache:
            path = self._job_dir(job_id) / "job.json"
            manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"tasks": {}}
            self._remember(manifest, job_id)
        return self._entry_cache[job_id]

    def _remember(self, manifest: dict[str, Any], job_id: str | None = None) -> None:
        self._entry_cache[job_id or manifest["job_id"]] = {
            task: info.get("suite_entry") or task for task, info in manifest.get("tasks", {}).items()}

    def entry_dir(self, job_id: str, entry: str) -> Path:
        """Folder of one benchmark (suite entry)."""
        return self._job_dir(job_id) / "tasks" / entry

    def _task_dir(self, job_id: str, task: str) -> Path:
        flat = self._job_dir(job_id) / "tasks" / task
        entry = self._entries(job_id).get(task, task)
        if entry == task or (flat / "subset.json").is_file() or (flat / "result.json").is_file():
            return flat  # a benchmark without subtasks, or a job stored in the old flat layout
        return self.entry_dir(job_id, entry) / task

    # --- jobs ---------------------------------------------------------------
    def save_job(self, job: dict[str, Any]) -> None:
        _write_json(self._job_dir(job["job_id"]) / "job.json", job)
        self._remember(job)

    def load_job(self, job_id: str) -> dict[str, Any]:
        path = self._job_dir(job_id) / "job.json"
        if not path.is_file():
            raise StorageError(f"job '{job_id}' not found in {self.root}. List jobs with `python main.py jobs`.")
        return json.loads(path.read_text(encoding="utf-8"))

    def list_jobs(self) -> list[dict[str, Any]]:
        if not self.root.is_dir():
            return []
        jobs = [json.loads(p.read_text(encoding="utf-8")) for p in self.root.glob("*/job.json")]
        return sorted(jobs, key=lambda j: j.get("created_at", ""), reverse=True)

    # --- per task -----------------------------------------------------------
    def save_subset(self, job_id: str, task: str, subset: dict[str, Any]) -> None:
        _write_json(self._task_dir(job_id, task) / "subset.json", subset)

    def load_subset(self, job_id: str, task: str) -> dict[str, Any] | None:
        path = self._task_dir(job_id, task) / "subset.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def save_task_result(self, job_id: str, task: str, result: dict[str, Any]) -> None:
        _write_json(self._task_dir(job_id, task) / "result.json", result)
        entry = self._entries(job_id).get(task, task)
        if entry != task:
            self.write_entry_summary(job_id, entry)

    def write_entry_summary(self, job_id: str, entry: str) -> None:
        """Overall result of a benchmark with subtasks, in its folder (summary.json + summary.md)."""
        from evalkit.reports.entry_summary import build_entry_summary, summary_markdown
        from evalkit.reports.job_data import JobData

        summary = build_entry_summary(JobData(self, job_id), entry)
        folder = self.entry_dir(job_id, entry)
        _write_json(folder / "summary.json", summary)
        (folder / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")

    def load_task_results(self, job_id: str) -> dict[str, dict[str, Any]]:
        tasks_dir = self._job_dir(job_id) / "tasks"
        if not tasks_dir.is_dir():
            return {}
        found = sorted([*tasks_dir.glob("*/result.json"), *tasks_dir.glob("*/*/result.json")])
        return {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in found}

    def save_samples(self, job_id: str, task: str, records: list[dict[str, Any]]) -> None:
        path = self._task_dir(job_id, task) / "samples.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
        os.replace(tmp, path)

    def iter_samples(self, job_id: str, task: str) -> Iterator[dict[str, Any]]:
        path = self._task_dir(job_id, task) / "samples.jsonl"
        if not path.is_file():
            return
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def work_dir(self, job_id: str) -> Path:
        folder = self._job_dir(job_id) / "work"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def regroup(self, job_id: str) -> int:
        """Move the subtasks of an old flat job into their benchmark folders; write the summaries.

        Returns the number of moved subtask folders. Safe to run twice.
        """
        manifest = self.load_job(job_id)
        if manifest["status"] == "running":
            raise StorageError(f"job {job_id} is running; regroup it after it has finished or failed")
        moved = 0
        entries = set()
        for task, info in manifest["tasks"].items():
            entry = info.get("suite_entry") or task
            if entry == task:
                continue
            entries.add(entry)
            flat, grouped = self._job_dir(job_id) / "tasks" / task, self.entry_dir(job_id, entry) / task
            if flat.is_dir() and not grouped.exists():
                grouped.parent.mkdir(parents=True, exist_ok=True)
                os.replace(flat, grouped)
                moved += 1
        results = self.load_task_results(job_id)
        for entry in sorted(entries):
            if any(t in results for t, i in manifest["tasks"].items() if i.get("suite_entry") == entry):
                self.write_entry_summary(job_id, entry)
        return moved
