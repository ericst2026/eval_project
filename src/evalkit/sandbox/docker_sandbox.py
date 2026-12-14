"""Run programs in the Docker sandbox and collect pass/fail results.

Isolation (doc/user-guide/code-execution.html):

* ``--network none``                  no network at all
* ``--read-only`` + small ``--tmpfs``  only /tmp is writable, size-limited
* ``--cap-drop ALL``, ``no-new-privileges``, user 65534 (nobody)
* ``--memory`` = ``--memory-swap``     hard RAM limit, no swap
* ``--cpus``, ``--pids-limit``          CPU share, no fork bombs
* inputs mounted read-only; only the results folder is writable
* per program (inside, runner.py): timeout + rlimits on memory, CPU, files, processes
* the host kills the container after ``container_timeout_s``
"""

from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import Any

from evalkit.errors import RunError
from evalkit.sandbox.settings import SandboxSettings

CONTAINER_DIR = Path(__file__).parent / "container"
DOCKER_CHECK_TIMEOUT_S = 30


def docker_available() -> bool:
    """True if the Docker engine answers within 30 s."""
    try:
        result = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True,
                                timeout=DOCKER_CHECK_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def image_exists(image: str) -> bool:
    """True if the sandbox image is present locally."""
    result = subprocess.run(["docker", "image", "inspect", image], capture_output=True,
                            timeout=DOCKER_CHECK_TIMEOUT_S)
    return result.returncode == 0


def build_image(image: str) -> None:
    """Build the sandbox image from src/evalkit/sandbox/container, offline.

    Needs the base image python:3.12-slim locally. numpy (which the HumanEval+ / MBPP+ test code
    imports) is installed from the bundle's Linux wheel, at the version requirements/base.txt pins.
    """
    from evalkit import paths

    wheels = paths.PROJECT_ROOT / "wheels" / "manylinux_x86_64"
    command = ["docker", "build", "-t", image, "--build-context", f"wheels={wheels}",
               "--build-arg", f"NUMPY_VERSION={_pinned('numpy')}", str(CONTAINER_DIR)]
    result = subprocess.run(command)
    if result.returncode != 0:
        raise RunError(f"building the sandbox image {image} failed (see the docker output above)")


def _pinned(package: str) -> str:
    """Version of ``package`` pinned in requirements/base.txt."""
    from evalkit import paths

    for line in (paths.PROJECT_ROOT / "requirements" / "base.txt").read_text(encoding="utf-8").splitlines():
        name, sep, version = line.partition("==")
        if sep and name.strip().lower() == package:
            return version.split(";")[0].split("#")[0].strip()
    raise RunError(f"{package} is not pinned in requirements/base.txt")


def docker_run_command(settings: SandboxSettings, work_dir: Path, out_dir: Path, name: str) -> list[str]:
    """The exact ``docker run`` command (kept in one place so it can be reviewed)."""
    return [
        "docker", "run", "--rm", "--name", name,
        "--network", "none",
        "--read-only", "--tmpfs", f"/tmp:rw,nosuid,nodev,size={settings.docker.tmpfs_mb}m",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
        "--memory", f"{settings.docker.container_memory_mb}m",
        "--memory-swap", f"{settings.docker.container_memory_mb}m",
        "--cpus", str(settings.docker.cpus), "--pids-limit", str(settings.docker.pids_limit),
        "-v", f"{work_dir.resolve()}:/work:ro",
        "-v", f"{out_dir.resolve()}:/out:rw",
        "-e", f"SANDBOX_TIMEOUT_S={settings.timeout_s}",
        "-e", f"SANDBOX_PROGRAM_MEMORY_MB={settings.program_memory_mb}",
        "-e", f"SANDBOX_WORKERS={settings.workers}",
        settings.docker.image,
    ]


def run_programs(programs: list[dict[str, str]], settings: SandboxSettings, scratch: Path) -> dict[str, dict[str, Any]]:
    """Execute ``programs`` (``{"id", "program"}``) in one container run.

    Args:
        programs: Programs to execute.
        settings: Sandbox limits.
        scratch: A host folder for the input/output files of this run.

    Returns:
        ``{program id: result}`` with status passed / failed / timeout.

    Raises:
        RunError: If Docker or the image is unavailable, or the container fails.
    """
    if not docker_available():
        raise RunError("Docker is not responding. Start (or restart) Docker Desktop and try again "
                       "(Linux: `sudo systemctl start docker`; your user must be in the `docker` group).")
    if not image_exists(settings.docker.image):
        raise RunError(f"sandbox image {settings.docker.image} not found. Build it with `python main.py sandbox build` "
                       "(online) or load it from the offline bundle with `docker load -i <file>`.")
    run_id = uuid.uuid4().hex[:8]
    work_dir, out_dir = scratch / f"in_{run_id}", scratch / f"out_{run_id}"
    work_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    out_dir.chmod(0o777)  # the container user (nobody) must be able to write results
    with open(work_dir / "programs.jsonl", "w", encoding="utf-8") as f:
        for program in programs:
            f.write(json.dumps(program) + "\n")
    name = f"evalkit-sandbox-{run_id}"
    command = docker_run_command(settings, work_dir, out_dir, name)
    try:
        result = subprocess.run(command, capture_output=True, timeout=settings.docker.container_timeout_s)
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "kill", name], capture_output=True)
        raise RunError(f"sandbox run exceeded container_timeout_s={settings.docker.container_timeout_s}s and was "
                       "killed; raise it in configs/sandbox.yaml if the task is large") from exc
    if result.returncode != 0:
        raise RunError(f"sandbox container failed (exit {result.returncode}): "
                       f"{result.stderr.decode('utf-8', 'replace')[-500:]}")
    lines = (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return {r["id"]: r for r in map(json.loads, lines)}
