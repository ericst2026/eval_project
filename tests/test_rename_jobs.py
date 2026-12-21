"""`jobs --rename`: old <time>_<model>_<suite> job ids -> <model>_<suite>_<time> (evalkit.storage.rename)."""

from __future__ import annotations

import json
from pathlib import Path

from evalkit.storage import rename

OLD = "20261123-180739_qwen3.5-4b_core"
NEW = "qwen3.5-4b_core_20261123-180739"


def _job(root: Path, job_id: str, status: str = "finished") -> Path:
    folder = root / "jobs" / job_id
    (folder / "tasks" / "arc_easy").mkdir(parents=True)
    (folder / "work").mkdir()
    (folder / "job.json").write_bytes(json.dumps({"job_id": job_id, "status": status}).encode() + b"\r\n")
    (folder / "tasks" / "arc_easy" / "result.json").write_bytes(
        f'{{"rows": [{{"job_id": "{job_id}"}}]}}\r\n'.encode())
    (folder / "tasks" / "arc_easy" / "samples.jsonl").write_bytes(
        f'{{"stderr": "outputs\\\\jobs\\\\{job_id}\\\\work\\\\sandbox"}}\r\n{{"x": 1}}\r\n'.encode())
    (folder / "work" / "request_cache_rank0.db").write_bytes(b"\x00binary\x00")
    return folder


def test_plan_and_apply(tmp_path: Path):
    _job(tmp_path, OLD)
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / f"run_{OLD}.md").write_text(f"# Run `{OLD}`\n", encoding="utf-8")
    (reports / "other.md").write_text("about 20261124-152259_deleted_job\n", encoding="utf-8")

    plan = rename.plan_rename(tmp_path / "jobs", reports)
    assert plan.mapping == {OLD: NEW}
    assert plan.occurrences == 4 and len(plan.files) == 4  # job.json, result, samples, report
    assert not (tmp_path / "jobs" / NEW).exists()  # planning changes nothing

    renamed, problems = rename.apply_rename(plan, tmp_path / "jobs", tmp_path / "renamed.json")
    assert (renamed, problems) == (1, [])
    folder = tmp_path / "jobs" / NEW
    assert json.loads((folder / "job.json").read_text(encoding="utf-8"))["job_id"] == NEW
    samples = (folder / "tasks" / "arc_easy" / "samples.jsonl").read_bytes()
    assert NEW.encode() in samples and OLD.encode() not in samples
    assert samples.count(b"\r\n") == 2  # line endings kept
    assert (folder / "work" / "request_cache_rank0.db").read_bytes() == b"\x00binary\x00"
    assert (reports / f"run_{NEW}.md").read_text(encoding="utf-8") == f"# Run `{NEW}`\n"
    assert (reports / "other.md").read_text(encoding="utf-8") == "about 20261124-152259_deleted_job\n"
    assert json.loads((tmp_path / "renamed.json").read_text(encoding="utf-8")) == {OLD: NEW}

    assert rename.plan_rename(tmp_path / "jobs", reports).mapping == {}  # nothing left: repeatable


def test_running_jobs_conflicts_and_new_names_are_skipped(tmp_path: Path):
    _job(tmp_path, OLD, status="running")
    _job(tmp_path, "20261124-203451_m_s")
    _job(tmp_path, "m_s_20261124-203451")  # the target already exists
    _job(tmp_path, "already_new_20261201-000000")
    plan = rename.plan_rename(tmp_path / "jobs", tmp_path / "reports")
    assert plan.mapping == {}
    reasons = dict(plan.skipped)
    assert "running" in reasons[OLD] and "already exists" in reasons["20261124-203451_m_s"]
    assert rename.plan_rename(tmp_path / "jobs", tmp_path / "reports", include_running=True).mapping == {OLD: NEW}


def test_only_selected_jobs(tmp_path: Path):
    _job(tmp_path, OLD)
    _job(tmp_path, "20261124-203451_m_s")
    plan = rename.plan_rename(tmp_path / "jobs", tmp_path / "reports", only=[OLD, "no_such_job"])
    assert plan.mapping == {OLD: NEW}
    assert dict(plan.skipped)["no_such_job"] == "no such job folder"


def test_new_id_for():
    assert rename.new_id_for(OLD) == NEW
    assert rename.new_id_for(NEW) is None
