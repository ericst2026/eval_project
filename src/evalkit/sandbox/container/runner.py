"""Runs INSIDE the sandbox container: execute untrusted programs, report pass/fail.

Input  /work/programs.jsonl  {"id": str, "program": str}
Output /out/results.jsonl    {"id": str, "status": "passed"|"failed"|"timeout", "exit_code": int|None,
                              "stderr_tail": str, "seconds": float}

A program passes when it exits with code 0 (all its asserts held). Each
program runs in its own subprocess with OS resource limits, inside a
container that has no network, a read-only filesystem and an unprivileged user.

Standard library only: the image needs nothing but Python.
"""

import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

TIMEOUT_S = float(os.environ.get("SANDBOX_TIMEOUT_S", "10"))
MEMORY_BYTES = int(os.environ.get("SANDBOX_PROGRAM_MEMORY_MB", "512")) * 1024 * 1024
WORKERS = int(os.environ.get("SANDBOX_WORKERS", "2"))
STDERR_TAIL = 500


def _limit_resources() -> None:
    """Applied in the child process before the program starts."""
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    cpu = int(TIMEOUT_S) + 1
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    os.setsid()  # own process group, so a timeout can kill all its children


# Runs the program the way the local executor's child_harness.py does: a program PASSES only when
# it runs to its end without any exception. Calling exit()/sys.exit() (SystemExit) or os._exit()
# before a failing assert must not count as a pass.
WRAPPER = (
    "import os, runpy, sys, traceback\n"
    "_real_exit = os._exit\n"
    "def _no_exit(*args, **kwargs):\n"
    "    raise SystemExit('os._exit is disabled in the evalkit code sandbox')\n"
    "os._exit = _no_exit\n"
    "path = sys.argv[1]\n"
    "sys.argv = [path]\n"
    "try:\n"
    "    runpy.run_path(path, run_name='__main__')\n"
    "except BaseException:\n"
    "    traceback.print_exc()\n"
    "    sys.stderr.flush()\n"
    "    _real_exit(1)\n"
    "sys.stdout.flush()\n"
    "sys.stderr.flush()\n"
    "_real_exit(0)\n"
)
# One thread for numeric libraries: RLIMIT_AS counts address space, and each BLAS/OpenMP thread
# reserves stack and arena space (numpy otherwise fails with "OpenBLAS error: Memory allocation").
PROGRAM_ENV = {"PATH": "/usr/local/bin:/usr/bin", "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def run_one(item: dict) -> dict:
    """Execute one program in a fresh temporary directory."""
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir="/tmp") as workdir:
        path = os.path.join(workdir, "program.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(item["program"])
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", WRAPPER, path], cwd=workdir, capture_output=True, timeout=TIMEOUT_S,
                env=PROGRAM_ENV, preexec_fn=_limit_resources,
                stdin=subprocess.DEVNULL,
            )
            status = "passed" if proc.returncode == 0 else "failed"
            code, stderr = proc.returncode, proc.stderr.decode("utf-8", "replace")
        except subprocess.TimeoutExpired as exc:
            status, code = "timeout", None
            stderr = (exc.stderr or b"").decode("utf-8", "replace")
    return {"id": item["id"], "status": status, "exit_code": code,
            "stderr_tail": stderr[-STDERR_TAIL:], "seconds": round(time.monotonic() - started, 3)}


def main() -> None:
    with open("/work/programs.jsonl", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(run_one, items))
    with open("/out/results.jsonl", "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")
    print(f"executed {len(results)} programs", file=sys.stderr)


if __name__ == "__main__":
    main()
