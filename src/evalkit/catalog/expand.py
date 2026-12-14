"""Expand group and tag names into the leaf tasks lm-eval will actually run."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from evalkit.errors import ConfigError

if TYPE_CHECKING:
    from lm_eval.tasks import TaskManager


def expand_to_leaf_tasks(name: str, task_manager: TaskManager) -> list[str]:
    """Return the leaf task names behind a task, group or tag name.

    Args:
        name: Any name lm-eval accepts in ``--tasks``.
        task_manager: The TaskManager from ``evalkit.lm_eval_bridge``.

    Returns:
        Leaf task names in lm-eval's order, without duplicates.

    Raises:
        ConfigError: If lm-eval does not know the name.
    """
    from lm_eval.tasks._index import Kind

    index = task_manager.task_index
    entry = index.get(name)
    if entry is None:
        raise ConfigError(
            f"lm-eval has no task, group or tag named '{name}'. "
            "Check the exact name with `evalkit tasks --search <text>`."
        )
    if entry.kind in (Kind.TASK, Kind.PY_TASK):
        return [name]
    if entry.kind is Kind.TAG:
        members = [n for n, e in index.items() if name in e.tags]
        return _unique([leaf for m in members for leaf in expand_to_leaf_tasks(m, task_manager)])

    leaves: list[str] = []
    for child in _member_names((entry.cfg or {}).get("task", []), index):
        leaves.extend(expand_to_leaf_tasks(child, task_manager))
    return _unique(leaves)


def _member_names(items: Any, index: dict) -> list[str]:
    """Names of a group's members, in the forms lm-eval group YAMLs use.

    A member can be a name (``- mmlu_pro_math``), ``{task: name, ...}`` (a task with overrides),
    ``{task: [name, ...]}`` (several tasks with shared overrides) or an inline sub-group
    ``{group: name, task: [...]}``. Unknown names are skipped (lm-eval reports them itself).
    """
    names: list[str] = []
    for item in items if isinstance(items, list) else [items]:
        if isinstance(item, str):
            if item in index:
                names.append(item)
        elif isinstance(item, dict):
            group = item.get("group")
            if isinstance(group, str) and group in index:
                names.append(group)
            else:
                names.extend(_member_names(item.get("task", []), index))
    return names


def _unique(names: list[str]) -> list[str]:
    return list(dict.fromkeys(names))
