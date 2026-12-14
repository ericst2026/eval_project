"""Repeated sampled runs: different sampling seeds give different samples; same seeds are refused."""

import socket

import pytest

from evalkit.errors import ReportError


@pytest.mark.skipif(socket.socket().connect_ex(("127.0.0.1", 8765)) == 0, reason="port 8765 busy")
def test_repeated_sampled_runs(tmp_path, monkeypatch):
    from evalkit.mock_server import MockServer
    from evalkit.reports import JobData
    from evalkit.reports.runs_report import build_runs_report
    from evalkit.runner import RunRequest, SubsetSpec, run_job
    from evalkit.storage import STORAGE_BACKENDS, FileStorage

    storage = FileStorage(tmp_path / "jobs")
    monkeypatch.setitem(STORAGE_BACKENDS, "tmp", lambda: storage)
    profile = tmp_path / "sampled.yaml"
    profile.write_text("name: sampled\nbackend: vllm\nserved_model_name: mock-model\n"
                       "base_urls: [http://127.0.0.1:8765/v1]\n"
                       "tokenizer: ${DATA_DIR}/tokenizers/qwen2.5-0.5b-instruct\n"
                       "max_length: 4096\nmax_gen_toks: 32\ngen_kwargs: {temperature: 0.7, top_p: 0.8}\n",
                       encoding="utf-8")
    server = MockServer(port=8765).start()
    try:
        jobs = [run_job(RunRequest(model=str(profile), suite="smoke", tasks=["gsm8k"], subset=SubsetSpec("first", 6),
                                   storage="tmp", sampling_seed=seed)) for seed in (1, 2, 2)]
    finally:
        server.stop()
    outputs = [[r["outputs"][0] for r in storage.iter_samples(j, "gsm8k")] for j in jobs]
    assert outputs[0] != outputs[1]          # different sampling seeds -> different samples
    assert outputs[1] == outputs[2]          # same seed -> the same samples (why repeats need new seeds)
    report = build_runs_report([JobData(storage, j) for j in jobs[:2]], tmp_path / "out")
    assert "sampling seeds [1, 2]" in report.read_text(encoding="utf-8")
    with pytest.raises(ReportError, match="share sampling seeds"):
        build_runs_report([JobData(storage, j) for j in jobs[1:]], tmp_path / "out")
