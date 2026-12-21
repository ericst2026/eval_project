"""End-to-end: run a partial job against the mock vLLM server, then resume.

Uses a temporary storage folder, so it never touches outputs/.
"""

import socket

import pytest

from evalkit import paths
from evalkit.mock_server import MockServer
from evalkit.runner import RunRequest, SubsetSpec, run_job
from evalkit.storage import STORAGE_BACKENDS, FileStorage

pytestmark = pytest.mark.skipif(not paths.HF_DATA_DIR.is_dir(), reason="data/hf not present")


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


@pytest.fixture()
def tmp_storage(tmp_path, monkeypatch):
    monkeypatch.setitem(STORAGE_BACKENDS, "tmp", lambda: FileStorage(tmp_path / "jobs"))
    return FileStorage(tmp_path / "jobs")


@pytest.mark.skipif(not _port_free(8765), reason="port 8765 busy")
def test_partial_job_stores_everything_and_resumes(tmp_storage):
    server = MockServer(port=8765).start()
    try:
        request = RunRequest(model="mock", suite="smoke", tasks=["arc_easy", "gsm8k"],
                             subset=SubsetSpec("random", 3, seed=1), bootstrap_iters=0, storage="tmp")
        job_id = run_job(request)
        job = tmp_storage.load_job(job_id)
        assert job["status"] == "finished"

        results = tmp_storage.load_task_results(job_id)
        gsm_filters = {r["filter"] for r in results["gsm8k"]["rows"]}
        assert gsm_filters == {"strict-match", "flexible-extract"}
        arc_metrics = {r["metric"] for r in results["arc_easy"]["rows"]}
        assert arc_metrics == {"acc", "acc_norm"}
        row = results["arc_easy"]["rows"][0]
        assert row["n_evaluated"] == 3 and row["n_total"] == 2376
        assert row["subset"]["is_full"] is False

        records = list(tmp_storage.iter_samples(job_id, "arc_easy"))
        assert len(records) == 3 and all(r["options"] for r in records)

        # Resume a finished job: nothing is re-run, status stays finished.
        request.resume = job_id
        assert run_job(request) == job_id
        assert tmp_storage.load_job(job_id)["status"] == "finished"

        # Every report type builds from the stored data.
        from evalkit import reports

        out = tmp_storage.root.parent / "reports"
        job = reports.JobData(tmp_storage, job_id)
        assert reports.build_run_report(job, out).is_file()
        assert reports.build_compare_report([job, reports.JobData(tmp_storage, job_id)], out).is_file()
        assert reports.build_history_report(tmp_storage, "mock", "smoke", out).is_file()
        for task in ("arc_easy", "gsm8k"):
            assert reports.build_error_report(job, task, out).is_file()
    finally:
        server.stop()


@pytest.mark.skipif(not _port_free(8765), reason="port 8765 busy")
def test_answer_budget_larger_than_the_window_is_shortened_and_recorded(tmp_storage):
    """aime24 asks for 32,768 new tokens; the mock profile's max_length is 4,096."""
    server = MockServer(port=8765).start()
    try:
        request = RunRequest(model="mock", suite="math", tasks=["aime24"], subset=SubsetSpec("first", 2),
                             bootstrap_iters=0, storage="tmp")
        job_id = run_job(request)
        assert tmp_storage.load_job(job_id)["status"] == "finished"
        context = tmp_storage.load_task_results(job_id)["aime24"]["context"]
        capped = context["answer_budget_capped"]
        assert capped["task_limit"] == 32768 and 0 < capped["used"] < 4096
        assert context["generation"]["max_tokens"] == capped["used"]
        # resume: the same budget is found again, nothing is re-run
        request.resume = job_id
        assert run_job(request) == job_id
    finally:
        server.stop()
