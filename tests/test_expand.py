"""Suite entries (tasks, groups, tags) expand to the right leaf tasks."""

from types import SimpleNamespace

from evalkit.catalog.expand import _member_names, expand_to_leaf_tasks


def test_every_group_member_form_is_understood():
    """Group YAMLs list members as names, {task: name}, {task: [names]} or inline {group: ...}.

    Before 2026-12-01 the {task: [names]} form crashed with "unhashable type: 'list'", so the
    whole qwen25_instruct_report suite could not run.
    """
    index = {name: None for name in ("a", "b", "c", "sub")}
    items = ["a", {"task": "b", "num_fewshot": 0}, {"task": ["c", "unknown"]}, {"group": "sub", "task": ["x"]},
             {"group": "inline_only", "task": ["a", "b"]}, "missing"]
    assert _member_names(items, index) == ["a", "b", "c", "sub", "a", "b"]


def test_group_with_task_lists_expands(monkeypatch):
    from lm_eval.tasks._index import Kind

    entries = {
        "grp": SimpleNamespace(kind=Kind.GROUP, cfg={"group": "grp", "task": [{"task": ["t1", "t2"]}, "t3"]}, tags=set()),
        "t1": SimpleNamespace(kind=Kind.TASK, cfg={}, tags=set()),
        "t2": SimpleNamespace(kind=Kind.TASK, cfg={}, tags=set()),
        "t3": SimpleNamespace(kind=Kind.TASK, cfg={}, tags=set()),
    }
    manager = SimpleNamespace(task_index=entries)
    assert expand_to_leaf_tasks("grp", manager) == ["t1", "t2", "t3"]
