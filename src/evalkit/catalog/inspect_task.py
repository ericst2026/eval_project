"""Build one lm-eval task offline and describe what running it involves."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lm_eval.tasks import TaskManager

from evalkit.task_types import request_type

log = logging.getLogger(__name__)


@dataclass
class TaskInfo:
    """Facts about one leaf task, as built from local data."""

    name: str
    status: str  # ok | error
    request_type: str = ""
    output_type: str = ""
    dataset: str = ""
    eval_split: str = ""
    fewshot_split: str = ""
    default_num_fewshot: int | None = None
    n_docs: int = 0
    avg_choices: float = 1.0
    error: str = ""


def inspect_task(name: str, task_manager: TaskManager) -> TaskInfo:
    """Build ``name`` and collect its type, splits and sample count.

    Args:
        name: A leaf task name.
        task_manager: TaskManager from ``evalkit.lm_eval_bridge``.

    Returns:
        A TaskInfo; ``status == "error"`` with a message if the task cannot
        be built offline (e.g. its data is missing).
    """
    from lm_eval.tasks import get_task_dict

    try:
        task = _first_task(get_task_dict([name], task_manager))
        return _describe(name, task)
    except Exception as exc:  # noqa: BLE001 - a broken task must not stop the catalog
        log.debug("cannot build %s", name, exc_info=True)
        return TaskInfo(name=name, status="error", error=f"{type(exc).__name__}: {exc}"[:300])


def _first_task(task_dict: dict) -> Any:
    from lm_eval.api.task import Task

    for value in task_dict.values():
        if isinstance(value, Task):
            return value
        if isinstance(value, dict):
            return _first_task(value)
    raise LookupError("lm-eval returned no task object")


def _describe(name: str, task: Any) -> TaskInfo:
    cfg = task.config
    docs = list(task.eval_docs)
    eval_split = cfg.test_split or cfg.validation_split or ""
    dataset = cfg.dataset_path or ("(generated)" if cfg.custom_dataset else "")
    if cfg.dataset_name:
        dataset += f" / {cfg.dataset_name}"
    return TaskInfo(
        name=name,
        status="ok",
        request_type=request_type(cfg),
        output_type=cfg.output_type,
        dataset=dataset,
        eval_split=eval_split,
        fewshot_split=cfg.fewshot_split or cfg.training_split or cfg.validation_split or "",
        default_num_fewshot=cfg.num_fewshot,
        n_docs=len(docs),
        avg_choices=_avg_choices(task, docs) if cfg.output_type == "multiple_choice" else 1.0,
    )


def _avg_choices(task: Any, docs: list, sample: int = 50) -> float:
    picked = docs[:sample]
    if not picked:
        return 1.0
    return sum(len(task.doc_to_choice(d)) for d in picked) / len(picked)
