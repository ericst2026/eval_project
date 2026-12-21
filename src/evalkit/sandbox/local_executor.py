"""Local executor: run each program in its own guarded Python process (no Docker).

Per program:

1. A fresh, empty working folder under the job's scratch folder.
2. ``python -I child_harness.py program.py`` with a minimal environment
   (``-I`` = isolated mode: ignores PYTHON* variables and the user site folder).
3. OS limits: Windows Job Object (memory, CPU time, no child processes,
   kill-on-close) or POSIX rlimits + own process group (Linux: set from the
   parent with prlimit, and the child dies with its parent). POSIX has no
   OS-level block on child processes or network: for that isolation on Linux
   use the Docker executor (configs/sandbox.yaml, backend: docker).
4. Wall-clock timeout: the whole process (tree) is killed.
5. stdout is discarded and only the tail of stderr is kept, in memory, so a
   program printing endlessly cannot fill the disk or RAM.
6. The working folder is deleted afterwards.

Result per program: ``{"id", "status": passed|failed|timeout, "exit_code",
"stderr_tail", "seconds"}``. User guide: doc/user-guide/code-execution.html.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from evalkit.sandbox.settings import SandboxSettings

log = logging.getLogger(__name__)
CHILD_HARNESS = Path(__file__).with_name("child_harness.py")
IS_WINDOWS = os.name == "nt"
# Windows: the BASE interpreter, not the venv one: the venv python.exe is a launcher
# that starts a second process, which the Job Object (1 process) blocks.
# POSIX: the running interpreter. A venv's python is a symlink there (no launcher), and
# the base interpreter of a venv (e.g. /usr/bin/python3.12 on Ubuntu) lacks the venv's
# packages, so test code that imports numpy (HumanEval+/MBPP+) would fail.
PYTHON = (getattr(sys, "_base_executable", None) or sys.executable) if IS_WINDOWS else sys.executable
STDERR_TAIL = 1000
# Windows retries for deleting a program's folder: right after a program ends, antivirus
# scanners (Microsoft Defender) often still hold the new program.py open ("WinError 32").
DELETE_RETRIES = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)


def venv_site_dirs() -> list[str]:
    """The running venv's site-packages folders when the program runs on the BASE interpreter.

    Windows starts programs with the base interpreter (see PYTHON). Without these folders
    it sees the base installation's packages instead of the venv's: test code importing
    numpy (HumanEval+ / MBPP+) fails when only the venv has numpy, or runs another version.
    """
    import site

    if PYTHON == sys.executable or sys.prefix == sys.base_prefix:
        return []
    dirs = [p for p in site.getsitepackages([sys.prefix]) if Path(p).name.lower() == "site-packages"]
    cfg = Path(sys.prefix) / "pyvenv.cfg"
    text = cfg.read_text(encoding="utf-8", errors="replace").lower() if cfg.is_file() else ""
    if "include-system-site-packages = true" in text:  # venv --system-site-packages: base packages after
        dirs += [p for p in site.getsitepackages([sys.base_prefix]) if Path(p).name.lower() == "site-packages"]
    return [p for p in dirs if Path(p).is_dir()]


def remove_tree(path: Path) -> bool:
    """Delete a folder, retrying briefly while Windows still reports it in use. True if gone."""
    for pause in (*DELETE_RETRIES, None):
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return True
        if pause is None:
            return False
        time.sleep(pause)
    return False
if not IS_WINDOWS:
    import resource  # imported here, never in a forked child (see _execute)
    import signal


def run_programs(programs: list[dict[str, str]], settings: SandboxSettings, scratch: Path) -> dict[str, dict[str, Any]]:
    """Execute ``programs`` (``{"id", "program"}``) in parallel; return ``{id: result}``."""
    scratch.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=settings.workers) as pool:
        results = list(pool.map(lambda p: _run_one(p, settings, scratch), programs))
    return {r["id"]: r for r in results}


def _run_one(item: dict[str, str], settings: SandboxSettings, scratch: Path) -> dict[str, Any]:
    workdir = scratch / f"prog_{uuid.uuid4().hex[:12]}"
    workdir.mkdir()
    program = workdir / "program.py"
    program.write_text(item["program"], encoding="utf-8")
    started = time.monotonic()
    try:
        status, code, stderr = _execute(program, workdir, settings)
    finally:
        if not remove_tree(workdir):
            log.warning("could not delete %s yet (still in use, e.g. by a virus scanner); retried when "
                        "scoring ends", workdir)
    return {"id": item["id"], "status": status, "exit_code": code, "stderr_tail": stderr[-STDERR_TAIL:],
            "seconds": round(time.monotonic() - started, 3)}


def _execute(program: Path, workdir: Path, settings: SandboxSettings) -> tuple[str, int | None, str]:
    memory = settings.program_memory_mb * 1024 * 1024
    command = [PYTHON, "-I", "-X", "utf8", str(CHILD_HARNESS), str(program), *venv_site_dirs()]
    env = _minimal_env()
    if IS_WINDOWS:
        from evalkit.sandbox.win_job import JobObject

        job = JobObject(memory, cpu_seconds=settings.timeout_s)
        proc = subprocess.Popen(command, cwd=workdir, env=env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
        job.assign(int(proc._handle))  # noqa: SLF001 - Popen exposes no public process handle
        kill = job.terminate
    else:
        job = None
        limits = _posix_limits(memory, settings.timeout_s)
        # Linux: set the limits from the parent (prlimit) while the child waits for the go
        # byte. preexec_fn runs Python in the forked child, which can deadlock when several
        # threads start programs at once (run_programs uses a thread pool). Other POSIX
        # systems have no prlimit and fall back to preexec_fn.
        use_prlimit = hasattr(resource, "prlimit")
        proc = subprocess.Popen(command, cwd=workdir, env=env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, start_new_session=True,
                                preexec_fn=None if use_prlimit else lambda: _apply_limits(limits))
        if use_prlimit:
            try:
                for which, value in limits:
                    resource.prlimit(proc.pid, which, (value, value))
            except OSError:
                _kill_group(proc.pid)  # never run model code without its limits
                raise

        def kill() -> None:
            _kill_group(proc.pid)

    # The child waits for this "go" byte before running the program, so the OS
    # limits above are guaranteed to be in place before any model code runs.
    _send_go(proc)
    stderr = _TailReader(proc.stderr)
    try:
        proc.wait(timeout=settings.timeout_s)
        status = "passed" if proc.returncode == 0 else "failed"
        code = proc.returncode
    except subprocess.TimeoutExpired:
        kill()
        proc.wait()
        status, code = "timeout", None
    finally:
        if job is not None:
            job.close()
        else:
            _kill_group(proc.pid)  # processes the program left behind (Windows: job.close() kills them)
    return status, code, stderr.text()


def _send_go(proc: subprocess.Popen) -> None:
    try:
        proc.stdin.write(b"G")
        proc.stdin.close()
    except OSError:
        pass  # the child already exited (e.g. could not start); its exit code tells why


def _posix_limits(memory_bytes: int, timeout_s: float) -> list[tuple[int, int]]:
    """(resource, limit) pairs: address space, CPU seconds, file size, no core dumps."""
    return [(resource.RLIMIT_AS, memory_bytes), (resource.RLIMIT_CPU, int(timeout_s) + 1),
            (resource.RLIMIT_FSIZE, 10 * 1024 * 1024), (resource.RLIMIT_CORE, 0)]


def _apply_limits(limits: list[tuple[int, int]]) -> None:
    for which, value in limits:
        resource.setrlimit(which, (value, value))


def _kill_group(pid: int) -> None:
    """Kill the program's process group (its own session, see start_new_session)."""
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass  # already gone


def _minimal_env() -> dict[str, str]:
    """Only what Python needs to start: no tokens, keys or proxy settings leak in."""
    keep = ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "LANG", "LC_ALL")
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    # One thread for numeric libraries: on Linux the memory limit counts address space,
    # and each BLAS/OpenMP thread reserves stack and arena space.
    env.update({"PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    return env


class _TailReader:
    """Drains a pipe in a thread, keeping only the last few KB."""

    def __init__(self, pipe: Any, keep: int = 4 * STDERR_TAIL) -> None:
        self._pipe, self._keep, self._data = pipe, keep, b""
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        for chunk in iter(lambda: self._pipe.read(4096), b""):
            self._data = (self._data + chunk)[-self._keep:]

    def text(self) -> str:
        self._thread.join(timeout=5)
        return self._data.decode("utf-8", "replace")
