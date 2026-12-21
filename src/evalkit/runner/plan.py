"""Turn a suite (or a task list) into the ordered list of leaf tasks to run."""

from __future__ import annotations

import fnmatch
import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from evalkit.catalog.expand import expand_to_leaf_tasks
from evalkit.config import Suite
from evalkit.errors import RunError
from evalkit.evaluations import get_evaluation
from evalkit.task_types import request_type

if TYPE_CHECKING:
    from lm_eval.tasks import TaskManager

    from evalkit.lm_eval_bridge import TaskManagers

log = logging.getLogger(__name__)


@dataclass
class PlannedTask:
    """One leaf task of a job."""

    name: str
    suite_entry: str  # the suite line it came from (task, group or tag)
    num_fewshot: int | None
    request_type: str
    n_total: int
    dataset: str
    # Decoding design of the task itself (from its YAML):
    sampling: bool = False                 # do_sample: true -> several sampled answers per problem
    repeats: int = 1                       # answers per problem (n)
    task_gen_keys: tuple[str, ...] = ()    # generation_kwargs keys the task sets itself
    task_decoding: dict | None = None      # the task's own do_sample / temperature / top_p / top_k / min_p
    prefills_reply: bool = False           # gen_prefix: the task writes the start of the model's reply
    chat_code: bool = False                # EXEC task that reads code from a chat answer (metadata.chat_code)
    images: bool = False                   # doc_to_image: the task sends images (vision-language)
    pass_k: tuple[int, ...] = ()           # k values of a pass@k metric (EXEC tasks)
    entry_gen_kwargs: dict | None = None   # the suite entry's gen_kwargs (benchmark protocol)
    limit: float | None = None             # the suite entry's per-task document limit


def leaf_tasks(suite: Suite, managers: TaskManagers, only: list[str] | None = None,
               exclude: list[str] | None = None) -> list[tuple[str, Any]]:
    """``(leaf task, suite entry)`` pairs of the suite, without building anything.

    ``exclude`` drops leaf tasks whose name (or whose suite entry's name)
    matches one of the patterns (``fnmatch`` globs, e.g. ``*gpqa*``).
    """
    pairs: dict[str, Any] = {}
    for entry in suite.entries:
        if get_evaluation(entry.name):  # evalkit's own evaluation (e.g. mt_bench), not an lm-eval task
            if (not only or entry.name in only) and not _excluded(entry.name, entry.name, exclude):
                pairs.setdefault(entry.name, entry)
            continue
        for leaf in expand_to_leaf_tasks(entry.name, managers.default):
            if ((not only or leaf in only or entry.name in only) and leaf not in pairs
                    and not _excluded(leaf, entry.name, exclude)):
                pairs[leaf] = entry
    return list(pairs.items())


def _excluded(leaf: str, entry: str, patterns: list[str] | None) -> bool:
    return any(fnmatch.fnmatchcase(leaf, p) or fnmatch.fnmatchcase(entry, p) for p in patterns or [])


def plan_tasks(suite: Suite, managers: TaskManagers, only: list[str] | None = None,
               exclude: list[str] | None = None) -> list[PlannedTask]:
    """Expand the suite into leaf tasks and build each one once.

    Building is needed to know each task's request type (for the capability
    check) and its number of documents (for subsets).

    Args:
        suite: The suite to run.
        managers: From ``evalkit.lm_eval_bridge.TaskManagers``.
        only: Optional leaf-task or entry names to keep (``--tasks``).
        exclude: Optional name patterns to drop (``--exclude``), e.g. tasks without local data.

    Raises:
        RunError: If a task cannot be built (e.g. its data is missing).
    """
    planned: dict[str, PlannedTask] = {}
    exclude = [*suite.exclude, *(exclude or [])]  # the suite's own exclusions + --exclude
    # A leaf task reached by several suite entries runs once, with the FIRST entry's
    # num_fewshot, gen_kwargs and limit (leaf_tasks keeps the first pair).
    for leaf, entry in leaf_tasks(suite, managers, only, exclude):
        planned[leaf] = _plan_one(leaf, entry.name, entry.num_fewshot, managers.for_task(leaf))
        # step 3b of evalkit.generation: combined with the profile by task_overrides at run time
        planned[leaf].entry_gen_kwargs = entry.gen_kwargs
        planned[leaf].limit = entry.limit
    if not planned:
        raise RunError(f"no tasks selected from suite '{suite.name}' (check --tasks / --exclude)")
    return list(planned.values())


def _plan_one(name: str, entry: str, num_fewshot: int | None, task_manager: TaskManager) -> PlannedTask:
    from lm_eval.tasks import get_task_dict

    evaluation = get_evaluation(name)
    if evaluation:
        return PlannedTask(name, entry, None, evaluation.request_type, evaluation.n_items(), evaluation.dataset())

    try:
        task = _first_task(get_task_dict([name], task_manager))
    except Exception as exc:
        if _is_missing_local_data(exc):
            raise RunError(
                f"task '{name}' cannot run: its dataset is not in data/ on this machine. evalkit never "
                "downloads at run time (offline mode blocked the attempt; nothing left this machine). "
                f"Leave the task out with --exclude \"{name}\" (or a glob like \"*gpqa*\"), or download the "
                "dataset on a machine with internet and copy it into data/hf/. "
                "`python main.py check-data` lists every task whose data is missing."
            ) from exc
        raise RunError(
            f"cannot build task '{name}': {type(exc).__name__}: {exc}{_where(exc)}. "
            "Run `python main.py check-data` to see which data is missing, and `python main.py check-env` "
            "to compare the installed packages with requirements/base.txt."
        ) from exc
    cfg = task.config
    dataset = (cfg.dataset_path or "(generated)") + (f" / {cfg.dataset_name}" if cfg.dataset_name else "")
    # Steps 1-2 of evalkit.generation: the task YAML's generation_kwargs, with lm-eval's
    # defaults already filled in. Recorded so task_overrides knows whether the task samples
    # by design and which keys it sets itself.
    gen = cfg.generation_kwargs or {}
    pass_k: list[int] = []
    for metric in cfg.metric_list or []:
        k = metric.get("k") if isinstance(metric, dict) else None
        if k is not None:
            pass_k.extend([k] if isinstance(k, int) else list(k))
    return PlannedTask(name, entry, num_fewshot, request_type(cfg), len(task.eval_docs), dataset,
                       sampling=bool(gen.get("do_sample")), repeats=int(cfg.repeats or 1),
                       task_gen_keys=tuple(sorted(gen)), pass_k=tuple(sorted(set(pass_k))),
                       task_decoding={k: gen[k] for k in ("do_sample", "temperature", "top_p", "top_k", "min_p")
                                      if k in gen},
                       prefills_reply=bool(getattr(cfg, "gen_prefix", None)),
                       chat_code=bool((cfg.metadata or {}).get("chat_code")),
                       images=cfg.doc_to_image is not None)


def _where(exc: BaseException) -> str:
    """`` (at file:line in function)`` of the innermost frame, so a bare IndexError says where it happened."""
    import traceback

    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return ""
    last = frames[-1]
    return f" (at {os.path.basename(last.filename)}:{last.lineno} in {last.name}; `python main.py -v run ...` shows the traceback)"


def _is_missing_local_data(exc: BaseException) -> bool:
    """True if building failed because a dataset is not local (the Hub was asked and offline mode refused)."""
    from evalkit.offline import LocalDatasetError

    while exc is not None:
        if isinstance(exc, LocalDatasetError) or "OfflineModeIsEnabled" in f"{type(exc).__name__}: {exc}":
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _first_task(task_dict: dict) -> Any:
    from lm_eval.api.task import Task

    for value in task_dict.values():
        if isinstance(value, Task):
            return value
        if isinstance(value, dict):
            return _first_task(value)
    raise LookupError("lm-eval returned no task object")
