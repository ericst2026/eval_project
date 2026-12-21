"""Rename jobs from the old ``<time>_<model>_<suite>`` ids to ``<model>_<suite>_<time>``.

Since 2026-12-21 new jobs are named model first (see ``evalkit.runner.job.new_job_id``).
This renames older jobs the same way, offline, for copies of ``outputs/`` on any machine:
``python main.py jobs --rename`` (dry run) and ``--rename --apply``.

For every job to rename:

1. each occurrence of the old id in every text file of the job (``job.json``, results,
   summaries, samples, request log) and of ``outputs/reports/`` is replaced by the new id;
2. report files whose names contain the old id are renamed;
3. the job folder is renamed last, so an interrupted run can simply be repeated (it finds
   the same jobs again; texts already changed contain no old id any more).

The old -> new list is merged into ``outputs/jobs_renamed_<date>.json``. Binary files
(the request cache ``.db``, images) are not touched: they do not contain job ids.
User guide: doc/user-guide/results.html#renaming-old-jobs.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

OLD_ID = re.compile(r"(\d{8}-\d{6})_(.+)")
TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".html", ".txt", ".csv", ".yaml", ".yml", ".log"}


def new_id_for(old_id: str) -> str | None:
    """``20261123-180739_qwen3.5-4b_core`` -> ``qwen3.5-4b_core_20261123-180739``; None if not an old id."""
    match = OLD_ID.fullmatch(old_id)
    return f"{match.group(2)}_{match.group(1)}" if match else None


@dataclass
class RenamePlan:
    """What a rename would do (nothing is changed while planning)."""

    mapping: dict[str, str] = field(default_factory=dict)  # old id -> new id
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (job id, reason)
    files: dict[Path, int] = field(default_factory=dict)  # text file -> occurrences of old ids
    report_renames: list[tuple[Path, Path]] = field(default_factory=list)

    @property
    def occurrences(self) -> int:
        return sum(self.files.values())


def plan_rename(jobs_root: Path, reports_dir: Path, only: list[str] | None = None,
                include_running: bool = False) -> RenamePlan:
    """Find the old-format jobs (all, or those in ``only``) and every reference to them."""
    plan = RenamePlan()
    folders = sorted(p for p in jobs_root.iterdir() if p.is_dir()) if jobs_root.is_dir() else []
    wanted = set(only or [])
    for folder in folders:
        new = new_id_for(folder.name)
        if new is None or (wanted and folder.name not in wanted):
            continue
        reason = _skip_reason(folder, jobs_root / new, include_running)
        if reason:
            plan.skipped.append((folder.name, reason))
        else:
            plan.mapping[folder.name] = new
    for name in wanted - {f.name for f in folders}:
        plan.skipped.append((name, "no such job folder"))
    for name in wanted & {f.name for f in folders}:
        if new_id_for(name) is None:
            plan.skipped.append((name, "already in the new form"))
    if not plan.mapping:
        return plan
    pattern = _pattern(plan.mapping)
    roots = [jobs_root / old for old in plan.mapping] + ([reports_dir] if reports_dir.is_dir() else [])
    for root in roots:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
                count = _count(path, pattern)
                if count:
                    plan.files[path] = count
    if reports_dir.is_dir():
        for path in sorted(reports_dir.rglob("*")):
            if pattern.search(path.name):
                plan.report_renames.append((path, path.with_name(_replace(pattern, plan.mapping, path.name))))
    return plan


def apply_rename(plan: RenamePlan, jobs_root: Path, mapping_file: Path) -> tuple[int, list[str]]:
    """Carry out ``plan``. Returns (jobs renamed, problems: folders or files that could not be renamed)."""
    if not plan.mapping:
        return 0, []
    _merge_mapping(mapping_file, plan.mapping)  # first: the record exists even if a step fails
    pattern = _pattern(plan.mapping)
    problems = []
    renamed = 0
    for path in plan.files:
        # bytes in, bytes out: line endings (CRLF on Windows) and everything else stay as they are
        text = path.read_bytes().decode("utf-8")
        _write_atomic(path, _replace(pattern, plan.mapping, text).encode("utf-8"))
    for source, target in plan.report_renames:
        try:
            source.rename(target)
        except OSError as exc:
            problems.append(f"{source.name}: {exc}")
    for old, new in plan.mapping.items():
        try:
            (jobs_root / old).rename(jobs_root / new)
            renamed += 1
        except OSError as exc:  # e.g. a file of the job is open in another program (Windows)
            problems.append(f"{old}: {exc} (close programs using it and run the command again)")
    return renamed, problems


def mapping_path(output_dir: Path) -> Path:
    return output_dir / f"jobs_renamed_{date.today().isoformat()}.json"


def _skip_reason(folder: Path, target: Path, include_running: bool) -> str | None:
    manifest = folder / "job.json"
    if not manifest.is_file():
        return "no job.json"
    try:
        job = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"job.json unreadable ({exc})"
    if job.get("job_id") != folder.name:
        return f"job.json says job_id {job.get('job_id')!r}, not the folder name"
    if job.get("status") == "running" and not include_running:
        return "status 'running' (may still be in use; finish or stop it, or pass --include-running)"
    if target.exists():
        return f"{target.name} already exists"
    return None


def _pattern(mapping: dict[str, str]) -> re.Pattern[str]:
    return re.compile("|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)))


def _replace(pattern: re.Pattern[str], mapping: dict[str, str], text: str) -> str:
    return pattern.sub(lambda m: mapping[m.group(0)], text)


def _count(path: Path, pattern: re.Pattern[str]) -> int:
    try:
        return len(pattern.findall(path.read_bytes().decode("utf-8")))
    except (OSError, UnicodeDecodeError):
        return 0


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".renaming")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _merge_mapping(mapping_file: Path, mapping: dict[str, str]) -> None:
    existing = {}
    if mapping_file.is_file():
        try:
            existing = json.loads(mapping_file.read_text(encoding="utf-8"))
        except ValueError:
            existing = {}
    mapping_file.parent.mkdir(parents=True, exist_ok=True)
    mapping_file.write_text(json.dumps({**existing, **mapping}, indent=2) + "\n", encoding="utf-8")
