"""The single place where evalkit creates lm-eval objects.

Keeping this in one module means every command (catalog, runner, checks) sees
exactly the same tasks: the vendored built-in tasks plus our own ``tasks/``
folder, always with the offline loader installed first.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from evalkit import offline, paths
from evalkit.long_context import is_ruler_task

if TYPE_CHECKING:
    from lm_eval.tasks import TaskManager


def make_task_manager(metadata: dict[str, Any] | None = None) -> TaskManager:
    """Create an lm-eval TaskManager that only reads local data.

    Args:
        metadata: Extra values passed to every task of this manager (e.g.
            RULER's ``max_seq_lengths`` and ``tokenizer``).

    Returns:
        A TaskManager that knows the built-in tasks and our ``tasks/`` folder.
    """
    offline.install()  # must run before lm-eval touches `datasets`
    from lm_eval.tasks import TaskManager

    include = [str(paths.CUSTOM_TASKS_DIR)] if paths.CUSTOM_TASKS_DIR.is_dir() else None
    return TaskManager(include_path=include, metadata=metadata)


class TaskManagers:
    """The default TaskManager plus, when needed, one for RULER tasks.

    RULER needs its own because its metadata (tokenizer, context lengths) would
    break other tasks that read the same keys (see ``evalkit.long_context``).
    """

    def __init__(self, ruler_metadata: Callable[[], dict[str, Any]] | None = None) -> None:
        """Args:
            ruler_metadata: Function returning the metadata for RULER tasks. It is
                only called when a RULER task is actually used, so suites
                without RULER never need a tokenizer or context lengths.
        """
        self.default = make_task_manager()
        self._ruler_metadata = ruler_metadata
        self._ruler: TaskManager | None = None

    def for_task(self, name: str) -> TaskManager:
        """The TaskManager to build/run leaf task ``name`` with."""
        if not is_ruler_task(name):
            return self.default
        if self._ruler is None:
            if self._ruler_metadata is None:
                from evalkit.errors import ConfigError

                raise ConfigError(f"task {name} is a RULER task but no RULER settings were given")
            self._ruler = make_task_manager(metadata=self._ruler_metadata())
        return self._ruler


def use_pinned_git_hash() -> None:
    """Make lm-eval record the pinned lm-eval commit instead of running ``git describe``.

    lm-eval stores a "git_hash" with every result by calling ``git describe`` in
    the current folder. This project is not a git repository, so git printed
    "fatal: not a git repository" on every task. The commit of the vendored
    lm-eval (src/lm_eval_pin.json) is the meaningful value anyway.
    """
    import json

    import lm_eval.evaluator

    from evalkit import paths

    pin = json.loads(paths.LM_EVAL_PIN_FILE.read_text(encoding="utf-8")) if paths.LM_EVAL_PIN_FILE.is_file() else {}
    commit = pin.get("commit", "unknown")
    lm_eval.evaluator.get_git_commit_hash = lambda: commit
