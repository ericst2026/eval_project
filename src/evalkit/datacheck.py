"""Audit which lm-eval tasks can run from the local `data/` folder.

For every task in the vendored harness it reads the YAML config, takes
``dataset_path`` / ``dataset_name`` and checks whether the files exist
locally (``--load`` also loads every split the task uses).

Results are grouped by task family (the folder under ``lm_eval/tasks``) so
partly downloaded families stand out.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evalkit import offline, paths

log = logging.getLogger(__name__)

SPLIT_KEYS = ("test_split", "validation_split", "training_split", "fewshot_split")
GENERIC_BUILDERS = {"json", "csv", "parquet", "text", "arrow", "pandas"}


@dataclass
class TaskStatus:
    task: str
    family: str
    kind: str  # yaml | python
    dataset_path: str | None
    dataset_name: str | None
    status: str  # ok | missing | broken | not_downloaded | custom | unknown
    detail: str = ""


def _family(yaml_path: Path | None) -> str:
    if yaml_path is None:
        return "(generated)"
    resolved = yaml_path.resolve()
    for root, prefix in ((paths.TASKS_DIR, ""), (paths.CUSTOM_TASKS_DIR, "tasks/")):
        try:
            return prefix + resolved.relative_to(root.resolve()).parts[0]  # e.g. "mmlu" or "tasks/examples"
        except ValueError:
            continue
    return "(external)"


def _needed_splits(cfg: dict[str, Any]) -> list[str]:
    return sorted({cfg[k] for k in SPLIT_KEYS if isinstance(cfg.get(k), str)})


def _check_cfg(name: str, cfg: dict[str, Any], family: str, kind: str, load: bool) -> TaskStatus:
    dpath = cfg.get("dataset_path")
    dname = cfg.get("dataset_name")
    kwargs = cfg.get("dataset_kwargs") or {}
    st = TaskStatus(name, family, kind, dpath, dname, "unknown")

    if cfg.get("custom_dataset"):
        st.status, st.detail = "custom", "custom_dataset function (builds/downloads its own data)"
        return st
    if not dpath:
        st.status, st.detail = "unknown", "no dataset_path in YAML"
        return st
    if dpath in GENERIC_BUILDERS:
        files = kwargs.get("data_files")
        remote = json.dumps(files) if files else ""
        st.status = "custom"
        st.detail = f"generic '{dpath}' builder, data_files={remote[:120]}"
        return st
    if offline.local_repo_dir(dpath) is None:
        st.status = "not_downloaded"
        return st

    try:
        res = offline.resolve(dpath, dname, kwargs.get("data_files"))
    except offline.LocalDatasetError as e:
        st.status, st.detail = "missing", str(e)
        return st

    need = _needed_splits(cfg)
    lacking = [s for s in need if s not in res.data_files]
    if lacking:
        st.status = "missing"
        st.detail = f"splits {lacking} not found; local splits: {sorted(res.data_files)}"
        return st

    if load:
        try:
            ds = offline.load_local(dpath, dname, **kwargs)
            st.detail = ", ".join(f"{s}={len(ds[s])}" for s in need)
        except Exception as e:  # noqa: BLE001 - report every loader failure
            st.status, st.detail = "broken", f"{type(e).__name__}: {e}"[:300]
            return st
    else:
        st.detail = "splits " + ", ".join(need)
    st.status = "ok"
    return st


def audit(load: bool = False, families: set[str] | None = None) -> list[TaskStatus]:
    """Check every task (built-in and ours in tasks/) against the local data.

    Args:
        load: Also load every split the task uses (slower, catches broken files).
        families: Only check these task folders.

    Returns:
        One TaskStatus per leaf task.
    """
    from lm_eval.tasks._index import Kind

    from evalkit.lm_eval_bridge import make_task_manager

    tm = make_task_manager()
    results: list[TaskStatus] = []
    load_cache: dict[str, TaskStatus] = {}
    for name, entry in sorted(tm.task_index.items()):
        if entry.kind not in (Kind.TASK, Kind.PY_TASK):
            continue
        fam = _family(entry.yaml_path)
        if families and fam not in families:
            continue
        cfg = entry.cfg or {}
        kind = "python" if entry.kind is Kind.PY_TASK else "yaml"
        if kind == "python" and not cfg.get("dataset_path"):
            results.append(TaskStatus(name, fam, kind, None, None, "custom", "Python task class"))
            continue
        key = json.dumps(
            [cfg.get("dataset_path"), cfg.get("dataset_name"), cfg.get("dataset_kwargs"), _needed_splits(cfg)],
            sort_keys=True,
            default=str,
        )
        if key in load_cache:
            cached = load_cache[key]
            results.append(TaskStatus(name, fam, kind, cached.dataset_path, cached.dataset_name,
                                      cached.status, cached.detail))
            continue
        st = _check_cfg(name, cfg, fam, kind, load)
        load_cache[key] = st
        results.append(st)
    return results


def unused_local_repos(results: list[TaskStatus]) -> list[str]:
    used = {r.dataset_path for r in results if r.dataset_path}
    repos = []
    for root in offline.search_roots():
        if root.is_dir():
            repos += [f"{o.name}/{r.name}" for o in root.iterdir() if o.is_dir() for r in o.iterdir() if r.is_dir()]
    return sorted(set(repos) - used)


def summarize(results: list[TaskStatus]) -> dict[str, Any]:
    by_family: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in results:
        by_family[r.family][r.status] += 1
    touched = {
        fam: dict(c)
        for fam, c in by_family.items()
        if c.get("ok") or c.get("missing") or c.get("broken")
    }
    complete = sorted(f for f, c in touched.items() if set(c) <= {"ok"})
    partial = sorted(f for f in touched if f not in complete)
    return {
        "tasks_total": len(results),
        "tasks_ok": sum(r.status == "ok" for r in results),
        "families_complete": complete,
        "families_partial": {f: touched[f] for f in partial},
        "families_not_downloaded": sum(1 for f in by_family if f not in touched),
    }


def write_report(results: list[TaskStatus], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summarize(results),
        "unused_local_repos": unused_local_repos(results),
        "tasks": [asdict(r) for r in results],
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
