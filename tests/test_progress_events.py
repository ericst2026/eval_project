"""Progress events (evalkit.runner.progress): one parseable log line per job/task change.

Runs a tiny job against the mock server with a temporary storage folder.
"""

import json
import logging
import socket

import pytest

from evalkit import paths
from evalkit.mock_server import MockServer
from evalkit.runner import RunRequest, SubsetSpec, run_job
from evalkit.runner.progress import MARKER
from evalkit.storage import STORAGE_BACKENDS, FileStorage

pytestmark = pytest.mark.skipif(not paths.HF_DATA_DIR.is_dir(), reason="data/hf not present")
PORT = 8765  # the mock profile (configs/models/mock.yaml) talks to this port


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def _events(caplog) -> list[dict]:
    return [json.loads(r.getMessage().split(MARKER, 1)[1]) for r in caplog.records
            if r.name == "evalkit.progress" and MARKER in r.getMessage()]


@pytest.mark.skipif(not _port_free(PORT), reason=f"port {PORT} busy")
def test_job_logs_plan_task_and_job_events(tmp_path, monkeypatch, caplog):
    monkeypatch.setitem(STORAGE_BACKENDS, "tmp", lambda: FileStorage(tmp_path / "jobs"))
    server = MockServer(port=PORT).start()
    caplog.set_level(logging.INFO, logger="evalkit.progress")
    try:
        request = RunRequest(model="mock", suite="smoke", tasks=["arc_easy", "gsm8k"],
                             subset=SubsetSpec("first", 2), bootstrap_iters=0, storage="tmp")
        job_id = run_job(request)
        events = _events(caplog)
        kinds = [e["event"] for e in events]
        assert kinds == ["plan", "task_start", "task_done", "task_start", "task_done", "job_done"]
        plan = events[0]
        assert plan["job_id"] == job_id and plan["n_tasks"] == 2 and plan["n_done"] == 0
        assert [t["name"] for t in plan["tasks"]] == ["arc_easy", "gsm8k"]
        assert all(t["n_docs"] == 2 for t in plan["tasks"])
        assert events[1]["task"] == "arc_easy" and events[1]["index"] == 1 and events[1]["n_docs"] == 2
        assert events[2]["n_done"] == 1 and events[2]["remaining"] == ["gsm8k"]
        assert events[-1]["status"] == "finished" and events[-1]["remaining"] == []

        caplog.clear()
        request.resume = job_id
        run_job(request)
        kinds = [e["event"] for e in _events(caplog)]
        assert kinds == ["plan", "task_skip", "task_skip", "job_done"]
    finally:
        server.stop()
