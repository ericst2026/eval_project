"""Code execution for EXEC tasks: local executor (default) and the optional Docker backend.

The local tests run only trusted code: our self-test programs, the datasets'
REFERENCE solutions, and deliberate "attack" programs that must be stopped.
"""

from pathlib import Path

import pandas as pd
import pytest

from evalkit import paths
from evalkit.errors import RunError
from evalkit.runner.results import scalar_metric_row
from evalkit.sandbox import docker_sandbox, scoring
from evalkit.sandbox.local_executor import run_programs
from evalkit.sandbox.settings import DockerSettings, SandboxSettings, load_sandbox_settings

HAS_DATA = paths.HF_DATA_DIR.is_dir()


def test_shipped_config_uses_local_backend():
    settings = load_sandbox_settings()
    assert settings.backend == "local" and settings.timeout_s > 0


def test_scoring_refuses_when_disabled():
    with pytest.raises(RunError, match="disabled"):
        scoring.require_enabled(SandboxSettings(enabled=False))


def test_programs_are_code_plus_tests():
    extracted = [["def f():\n    return 1"]]
    records = [{"doc_id": 3, "gold": "assert f() == 1", "filters": {"none": {"extracted": extracted}}}]
    programs = scoring.build_programs("t", records)
    assert programs == [{"id": "t:3:none:0", "program": "def f():\n    return 1\nassert f() == 1\n"}]


def test_pass_at_1_row():
    row = scalar_metric_row("t", "pass@1", "none", [1.0, 0.0, 1.0, 1.0], True, 164, 0, {"model": "m"})
    assert row["value"] == 0.75 and row["n_evaluated"] == 4 and row["n_total"] == 164
    assert row["stderr"] == pytest.approx(0.25)  # sd 0.5 / sqrt(4)


def test_local_self_test_passes(tmp_path: Path):
    scoring.run_self_test(SandboxSettings(enabled=True, timeout_s=3), tmp_path)


def test_local_executor_stops_attacks(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("EVALKIT_TEST_SECRET", "do-not-leak")
    attacks = {
        "delete": "import shutil\nshutil.rmtree('..')\n",
        # passes only if the secret is NOT visible inside the sandbox
        "env-leak": "import os\nassert 'EVALKIT_TEST_SECRET' not in os.environ\n",
        "memory": "x = bytearray(2 * 1024**3)\n",
        "stderr-flood": "import sys\nwhile True:\n    sys.stderr.write('x' * 10000)\n",
    }
    results = run_programs([{"id": k, "program": p} for k, p in attacks.items()],
                           SandboxSettings(timeout_s=3), tmp_path)
    assert {k: r["status"] for k, r in results.items()} == {
        "delete": "failed", "env-leak": "passed", "memory": "failed", "stderr-flood": "timeout"}
    assert len(results["stderr-flood"]["stderr_tail"]) <= 1000


@pytest.mark.skipif(not HAS_DATA, reason="data/hf not present")
def test_reference_solutions_pass_locally(tmp_path: Path):
    parquet = next((paths.HF_DATA_DIR / "openai/openai_humaneval").rglob("test-*.parquet"))
    docs = pd.read_parquet(parquet)
    programs = [{"id": str(i), "program": f"{d.prompt}{d.canonical_solution}\n{d.test}\ncheck({d.entry_point})\n"}
                for i, d in docs.iterrows()]
    results = run_programs(programs, SandboxSettings(workers=8), tmp_path)
    failed = {k: r["stderr_tail"][-200:] for k, r in results.items() if r["status"] != "passed"}
    assert not failed, failed


def test_docker_command_has_every_isolation_flag(tmp_path: Path):
    cmd = " ".join(docker_sandbox.docker_run_command(SandboxSettings(), tmp_path, tmp_path, "x"))
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "no-new-privileges", "--user 65534:65534",
                 "--memory 2048m", "--memory-swap 2048m", "--pids-limit 128", ":/work:ro"):
        assert flag in cmd


@pytest.mark.docker
def test_docker_backend_self_test(tmp_path: Path):
    # Checked inside the test (not at import) so a hung Docker never slows other tests.
    if not (docker_sandbox.docker_available() and docker_sandbox.image_exists(DockerSettings().image)):
        pytest.skip("optional docker backend: Docker not responding or image not built")
    scoring.run_self_test(SandboxSettings(backend="docker"), tmp_path)


def test_unbiased_pass_at_k_matches_the_codex_estimator():
    from math import comb

    assert scoring.pass_at_k(1, 1, 1) == 1.0 and scoring.pass_at_k(1, 0, 1) == 0.0  # greedy pass@1
    assert scoring.pass_at_k(64, 16, 1) == pytest.approx(16 / 64)                  # pass@1 = c / n
    assert scoring.pass_at_k(64, 16, 8) == pytest.approx(1 - comb(48, 8) / comb(64, 8))
    assert scoring.pass_at_k(10, 9, 2) == 1.0                                        # n - c < k


def test_every_sampled_answer_becomes_a_program():
    extracted = [["def f(): return 1", "def f(): return 2", "def f(): return 1"]]  # n = 3 samples
    records = [{"doc_id": 0, "gold": "assert f() == 1", "filters": {"create_test": {"extracted": extracted}}}]
    ids = [p["id"] for p in scoring.build_programs("t", records)]
    assert ids == ["t:0:create_test:0", "t:0:create_test:1", "t:0:create_test:2"]
