"""Platform fixes for third-party scoring code (installed by evalkit.offline.install).

math_verify on Windows
----------------------
lm-eval's ``minerva_math`` and ``leaderboard_math_hard`` score answers with
``math_verify.parse`` / ``verify``. Their default timeout (5 s) uses
``signal.alarm`` on Linux, but on Windows it starts a NEW PROCESS for every call.
That is very slow, and where the child process cannot start (seen on this
project's Windows machine: "WinError 6 / 5" in DuplicateHandle) ``parse`` silently
returns ``[]`` and ``verify`` ``False``: every answer scored WRONG, no error.

On Windows evalkit therefore calls them with math_verify's own timeout off and
enforces the same limit with a thread instead. A call that does not finish in
time returns what math_verify returns on a timeout (``[]`` / ``False``); the
stuck computation keeps running in a background thread (CPU only, no blocking).
Results then match Linux. On Linux nothing is changed.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Callable

log = logging.getLogger(__name__)
_installed = False


def run_with_timeout(func: Callable[..., Any], args: tuple, kwargs: dict, seconds: float | None, default: Any) -> Any:
    """``func(*args, **kwargs)``, or ``default`` if it does not finish within ``seconds``."""
    if seconds is None:
        return func(*args, **kwargs)
    result: list[Any] = []
    error: list[BaseException] = []

    def target() -> None:
        try:
            result.append(func(*args, **kwargs))
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
            error.append(exc)

    worker = threading.Thread(target=target, daemon=True, name="math_verify")
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        log.debug("math_verify call exceeded %ss; scored as a timeout", seconds)
        return default
    if error:
        raise error[0]
    return result[0]


def install_math_verify_fix() -> None:
    """Replace math_verify.parse/verify with thread-timeout versions on Windows (idempotent)."""
    global _installed
    if _installed or os.name == "posix":
        return
    try:
        import math_verify
    except ImportError:
        return
    original_parse, original_verify = math_verify.parse, math_verify.verify

    def parse(pred: str, *args: Any, parsing_timeout: int | None = 5, **kwargs: Any) -> Any:
        return run_with_timeout(original_parse, (pred, *args), {**kwargs, "parsing_timeout": None},
                                parsing_timeout, default=[])

    def verify(gold: Any, target: Any, *args: Any, timeout_seconds: int | None = 5, **kwargs: Any) -> bool:
        return run_with_timeout(original_verify, (gold, target, *args), {**kwargs, "timeout_seconds": None},
                                timeout_seconds, default=False)

    parse.__doc__, verify.__doc__ = original_parse.__doc__, original_verify.__doc__
    math_verify.parse, math_verify.verify = parse, verify
    # math_verify warns on every call that its own timeout is off; evalkit enforces it (above)
    for name in ("math_verify", "math_verify.parser", "math_verify.grader", "math_verify.utils"):
        logging.getLogger(name).setLevel(logging.ERROR)
    _installed = True
