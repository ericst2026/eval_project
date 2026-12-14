"""In-memory reuse of slow ``process_docs`` results within one evalkit process.

evalkit builds each lm-eval task more than once per job (planning counts its documents, then
``simple_evaluate`` builds it again to run it), and lm-eval re-executes a task's ``utils.py``
as a fresh module on every build (``lm_eval.utils.import_function``), so a cache kept inside
the task file is lost each time. For cheap tasks this does not matter; for LongBench v2,
whose prompts need tokenising multi-megabyte contexts, each build costs ~3.5 minutes.

A task's ``process_docs`` can wrap its work in :func:`memoized`: the result is kept here, in
this process's memory only (nothing on disk; it is gone when the process ends), keyed by the
input dataset's fingerprint plus a caller-supplied version key. The newest few results are kept.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Any

MAX_ENTRIES = 4  # a LongBench v2 result is ~250 MB of prompt text; keep the newest few only

_RESULTS: OrderedDict[tuple, Any] = OrderedDict()


def memoized(dataset: Any, version: tuple, build: Callable[[Any], Any]) -> Any:
    """``build(dataset)``, reused when the same dataset (by fingerprint) and version come again.

    ``version`` must contain everything else the result depends on (e.g. a truncation length
    and a hash of the prompt template). Datasets without a fingerprint are always rebuilt.
    """
    fingerprint = getattr(dataset, "_fingerprint", None)
    if not fingerprint:
        return build(dataset)
    key = (fingerprint, len(dataset), version)
    if key in _RESULTS:
        _RESULTS.move_to_end(key)
        return _RESULTS[key]
    result = build(dataset)
    _RESULTS[key] = result
    while len(_RESULTS) > MAX_ENTRIES:
        _RESULTS.popitem(last=False)
    return result


def clear() -> None:
    _RESULTS.clear()
