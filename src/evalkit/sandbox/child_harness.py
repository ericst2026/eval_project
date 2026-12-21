"""Runs ONE untrusted program inside its own Python process (local executor).

Started as ``python -I child_harness.py program.py [site_dir...]`` in a fresh, empty working
folder. Standard library only (evalkit is not importable here on purpose).

Before the program runs, it installs a guard modelled on the
``reliability_guard`` of OpenAI's human-eval (the reference HumanEval code):
networking, starting processes, deleting/renaming files, writing outside the
working folder, ctypes and similar are disabled.

IMPORTANT: this guard works at the Python level. It reliably stops ACCIDENTAL
damage by buggy model code, but it is NOT a security boundary against code
written to escape it. The OS-level limits (Windows Job Object / POSIX
rlimits, set by the parent) are the hard limits. See
doc/user-guide/code-execution.html.

Exit code 0 means "the program finished without any exception" = tests passed.
"""

import builtins
import faulthandler
import io
import os
import runpy
import shutil
import socket
import subprocess
import sys
import traceback

_real_exit = os._exit  # kept for the harness; the program cannot use it
_os_module = sys.modules[os.name]  # `posix` or `nt`: the C module behind `os`
ROOT = os.path.realpath(os.getcwd())
STDERR_LIMIT = 20_000


class _CappedStream(io.TextIOBase):
    """Keeps at most STDERR_LIMIT characters so huge outputs cannot pile up."""

    def __init__(self, target, limit):
        self._target, self._left = target, limit

    def write(self, text):
        if self._left > 0:
            chunk = text[: self._left]
            self._left -= len(chunk)
            self._target.write(chunk)
        return len(text)

    def flush(self):
        self._target.flush()


def _blocked(name):
    def refuse(*args, **kwargs):
        raise PermissionError(f"{name} is disabled in the evalkit code sandbox")
    return refuse


def _inside_root(path):
    resolved = os.path.realpath(os.fsdecode(path))
    return resolved == ROOT or resolved.startswith(ROOT + os.sep)


def _install_guard():
    faulthandler.disable()
    os.environ["OMP_NUM_THREADS"] = "1"

    # Writing is only allowed inside the program's own working folder.
    real_open = builtins.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, bytes, os.PathLike)) and any(c in mode for c in "wax+") \
                and not _inside_root(file):
            raise PermissionError(f"writing outside the sandbox folder is disabled: {file}")
        return real_open(file, mode, *args, **kwargs)

    builtins.open = io.open = guarded_open
    real_os_open = os.open
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

    def guarded_os_open(path, flags, *args, **kwargs):
        if flags & write_flags and not _inside_root(path):
            raise PermissionError(f"writing outside the sandbox folder is disabled: {path}")
        return real_os_open(path, flags, *args, **kwargs)

    os.open = guarded_os_open

    # Destructive / process / privilege functions (human-eval's list, plus Windows ones).
    for name in ("kill", "killpg", "system", "popen", "putenv", "remove", "removedirs", "rmdir", "unlink",
                 "rename", "renames", "replace", "truncate", "chdir", "fchdir", "chmod", "fchmod", "chown",
                 "fchown", "lchown", "chroot", "setuid", "fork", "forkpty", "startfile", "_exit",
                 "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
                 "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
                 "posix_spawn", "posix_spawnp"):
        if hasattr(os, name):
            setattr(os, name, _blocked(f"os.{name}"))
        # `os` re-exports these from the C module `posix` (Windows: `nt`); block them there
        # too, or `import posix; posix.system(...)` would get around the guard.
        if hasattr(_os_module, name):
            setattr(_os_module, name, _blocked(f"{os.name}.{name}"))
    for name in ("rmtree", "move", "chown", "copytree"):
        setattr(shutil, name, _blocked(f"shutil.{name}"))
    for name in ("Popen", "run", "call", "check_call", "check_output", "getoutput", "getstatusoutput"):
        setattr(subprocess, name, _blocked(f"subprocess.{name}"))
    # subprocess keeps its low-level process starters as module attributes
    for name in ("_posixsubprocess", "_winapi", "_fork_exec"):
        if hasattr(subprocess, name):
            setattr(subprocess, name, None)

    # No network.
    socket.socket = _blocked("socket.socket")
    for name in ("create_connection", "create_server", "getaddrinfo", "socketpair", "fromfd"):
        setattr(socket, name, _blocked(f"socket.{name}"))

    # Modules that would allow bypassing the guard or starting processes.
    for module in ("ctypes", "_ctypes", "multiprocessing", "_posixsubprocess", "_winapi", "psutil", "resource",
                   "tkinter", "ipdb", "joblib", "pty"):
        sys.modules[module] = None  # makes `import <module>` fail

    builtins.help = _blocked("help")


def _preload_trusted_libraries(program):
    """Import numpy BEFORE the guard when the program uses it.

    The HumanEval+ / MBPP+ test code compares floats with numpy. Importing numpy
    on Windows calls os.putenv (and may use ctypes), which the guard blocks, so
    every such program failed before its tests ran. numpy is a trusted library,
    not model code: importing it first keeps every guard in place for the
    program itself (the later `import numpy` only reuses the loaded module).
    """
    try:
        with open(program, encoding="utf-8", errors="replace") as f:
            source = f.read()
    except OSError:
        return
    if "numpy" in source:
        try:
            import numpy  # noqa: F401
        except ImportError:
            pass  # the program's own import then fails with a clear error


def _use_site_dirs(site_dirs):
    """Venv on Windows: see the venv's packages, not the base installation's.

    The parent starts this harness with the BASE interpreter (a venv's python.exe is a
    launcher that would start a second process) and passes the venv's site-packages
    folders. They replace the base site-packages, as in the venv itself. Trusted paths
    from evalkit, applied before the guard.
    """
    if not site_dirs:
        return
    import site

    base = {os.path.normcase(os.path.realpath(p)) for p in site.getsitepackages()
            if os.path.basename(p).lower() == "site-packages"}
    sys.path[:] = [p for p in sys.path if os.path.normcase(os.path.realpath(p or ".")) not in base]
    for path in site_dirs:
        site.addsitedir(path)  # also reads the venv's .pth files


def _die_with_parent():
    """Linux: get SIGKILL when the parent (evalkit) dies, so no program outlives a killed
    or interrupted evaluation (Windows: the Job Object's kill-on-close does this).
    Runs before the guard, which blocks ctypes for the program."""
    if not sys.platform.startswith("linux"):
        return
    parent = os.getppid()
    try:
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(1, 9)  # PR_SET_PDEATHSIG = 1, SIGKILL = 9
    except (OSError, AttributeError):
        return
    if os.getppid() != parent:  # the parent died before prctl took effect
        _real_exit(2)


def main():
    _die_with_parent()
    # Wait for the parent's "go" byte: it is sent only after the OS limits
    # (Windows Job Object; Linux prlimit) are applied to this process.
    if sys.stdin.buffer.read(1) != b"G":
        _real_exit(2)
    sys.stdin = io.StringIO("")  # the program gets an empty stdin
    program = os.path.realpath(sys.argv[1])
    site_dirs = sys.argv[2:]  # the venv's site-packages (see _use_site_dirs)
    sys.stderr = _CappedStream(sys.stderr, STDERR_LIMIT)
    sys.argv = [program]
    _use_site_dirs(site_dirs)
    _preload_trusted_libraries(program)
    _install_guard()
    try:
        runpy.run_path(program, run_name="__main__")
    except BaseException:  # includes SystemExit: calling exit() never counts as a pass
        traceback.print_exc()
        sys.stderr.flush()
        _real_exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    _real_exit(0)


if __name__ == "__main__":
    main()
