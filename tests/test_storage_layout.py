"""Benchmarks with subtasks are stored in one folder with an overall summary; old flat jobs still work."""

import json

import pytest

from evalkit.errors import StorageError
from evalkit.storage.files import FileStorage


def _manifest(status="finished"):
    tasks = {"mmlu_a": "mmlu", "mmlu_b": "mmlu", "gsm8k": "gsm8k"}
    return {"job_id": "j1", "status": status, "model": {"name": "m"}, "suite": {"name": "s"},
            "subset": {"mode": "full", "size": None, "seed": 1},
            "tasks": {t: {"name": t, "suite_entry": e, "num_fewshot": 5, "n_total": 100, "status": "pending"}
                      for t, e in tasks.items()}}


def _result(task, value, n):
    row = {"metric": "acc", "filter": "none", "value": value, "stderr": 0.05, "n_evaluated": n, "n_total": 100}
    return {"task": task, "rows": [row], "context": {"subset": {"is_full": False}}}


def test_grouped_layout_and_summary(tmp_path):
    storage = FileStorage(tmp_path)
    storage.save_job(_manifest("running"))
    storage.save_subset("j1", "mmlu_a", {"indices": [1]})
    storage.save_task_result("j1", "mmlu_a", _result("mmlu_a", 0.5, 10))
    storage.save_task_result("j1", "mmlu_b", _result("mmlu_b", 0.8, 30))
    storage.save_task_result("j1", "gsm8k", _result("gsm8k", 0.4, 50))
    tasks = tmp_path / "j1" / "tasks"
    assert (tasks / "mmlu" / "mmlu_a" / "subset.json").is_file()
    assert (tasks / "mmlu" / "mmlu_b" / "result.json").is_file()
    assert (tasks / "gsm8k" / "result.json").is_file() and not (tasks / "gsm8k" / "summary.json").exists()
    summary = json.loads((tasks / "mmlu" / "summary.json").read_text(encoding="utf-8"))
    assert summary["complete"] and summary["n_done"] == 2
    assert summary["headline"]["value"] == pytest.approx((0.5 * 10 + 0.8 * 30) / 40)   # weighted by documents
    assert summary["headline"]["n_evaluated"] == 40
    assert "mmlu_a" in (tasks / "mmlu" / "summary.md").read_text(encoding="utf-8")
    assert set(FileStorage(tmp_path).load_task_results("j1")) == {"mmlu_a", "mmlu_b", "gsm8k"}
    assert FileStorage(tmp_path).load_subset("j1", "mmlu_a") == {"indices": [1]}


def test_regroup_old_flat_job(tmp_path):
    job = tmp_path / "j1"
    job.mkdir()
    (job / "job.json").write_text(json.dumps(_manifest()), encoding="utf-8")
    for task, value in (("mmlu_a", 0.5), ("mmlu_b", 0.7), ("gsm8k", 0.4)):
        (job / "tasks" / task).mkdir(parents=True)
        (job / "tasks" / task / "result.json").write_text(json.dumps(_result(task, value, 20)), encoding="utf-8")
        (job / "tasks" / task / "samples.jsonl").write_text('{"doc_id": 0}\n', encoding="utf-8")
    storage = FileStorage(tmp_path)
    before = storage.load_task_results("j1")
    assert list(storage.iter_samples("j1", "mmlu_a")) == [{"doc_id": 0}]       # old layout is read as it is
    assert storage.regroup("j1") == 2
    assert FileStorage(tmp_path).regroup("j1") == 0                             # safe to run twice
    assert (job / "tasks" / "mmlu" / "mmlu_b" / "result.json").is_file()
    assert (job / "tasks" / "mmlu" / "summary.json").is_file()
    after = FileStorage(tmp_path)
    assert after.load_task_results("j1") == before
    assert list(after.iter_samples("j1", "mmlu_a")) == [{"doc_id": 0}]


def test_regroup_refuses_running_job(tmp_path):
    storage = FileStorage(tmp_path)
    storage.save_job(_manifest("running"))
    with pytest.raises(StorageError, match="running"):
        storage.regroup("j1")


def test_job_id_starts_with_model_and_suite():
    import re

    from evalkit.runner.job import job_time_label, new_job_id

    job_id = new_job_id("qwen3.5-4b", "qwen3 base/report")
    assert re.fullmatch(r"qwen3\.5-4b_qwen3-base-report_\d{8}-\d{6}", job_id)
    assert job_time_label(job_id) == job_id[-15:]
    assert job_time_label("20261123-180739_qwen3.5-4b_core") == "20261123-180739"  # old ids
