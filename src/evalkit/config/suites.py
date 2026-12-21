"""Evaluation suites: ``configs/suites/<name>.yaml``.

Example::

    name: cosmos
    description: ...
    priority: 2
    defaults: {num_fewshot: null}
    tasks:
      - hellaswag                       # plain name: task, group or tag
      - {name: mmlu, num_fewshot: 5}    # per-task override
      - {name: humaneval_64_instruct, gen_kwargs: {temperature: 0.2, top_p: 0.95}}  # protocol
      - {name: arc_challenge, limit: 60}  # at most 60 documents per leaf task (time budget)
    exclude: ["*gpqa*"]                 # optional: leaf tasks to leave out (globs)

``num_fewshot: null`` keeps the task's own default from its lm-eval YAML.
``limit`` (a count, or a fraction < 1) evaluates only part of each leaf task of the
entry, like ``--limit``; with both, the smaller number of documents is used.
User guide: doc/user-guide/suites.html.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from evalkit.config.yaml_utils import find_config, read_yaml, reject_unknown_keys
from evalkit.errors import ConfigError

SUITE_KEYS = {"name", "description", "priority", "defaults", "tasks", "exclude"}
TASK_KEYS = {"name", "num_fewshot", "gen_kwargs", "limit"}


@dataclass
class SuiteEntry:
    """One line of a suite: an lm-eval task, group or tag name."""

    name: str
    num_fewshot: int | None = None
    gen_kwargs: dict | None = None  # benchmark protocol for this entry, e.g. {temperature: 0.2, top_p: 0.95}
    limit: float | None = None      # documents per leaf task (count, or fraction < 1); None = all


@dataclass
class Suite:
    """A named list of benchmarks that are run together."""

    name: str
    entries: list[SuiteEntry]
    description: str = ""
    priority: int = 2
    exclude: list[str] = field(default_factory=list)  # leaf-task / entry name globs left out
    source: str = ""


def load_suite(name_or_path: str) -> Suite:
    """Read and validate a suite.

    Args:
        name_or_path: Suite name (``configs/suites/<name>.yaml``) or a file path.

    Raises:
        ConfigError: If the file is missing or invalid.
    """
    path = find_config("suites", name_or_path)
    raw = read_yaml(path)
    reject_unknown_keys(raw, SUITE_KEYS, str(path))
    defaults = raw.get("defaults") or {}
    reject_unknown_keys(defaults, TASK_KEYS - {"name"}, f"{path} defaults")
    entries = [_parse_entry(item, defaults, str(path)) for item in raw.get("tasks") or []]
    if not entries:
        raise ConfigError(f"{path}: the suite has no tasks")
    return Suite(
        name=raw.get("name", path.stem),
        entries=entries,
        description=raw.get("description", ""),
        priority=int(raw.get("priority", 2)),
        exclude=_string_list(raw.get("exclude"), f"{path} exclude"),
        source=str(path),
    )


def _string_list(value: object, where: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return value
    raise ConfigError(f"{where}: expected a name pattern or a list of them, got {value!r}")


def _parse_entry(item: object, defaults: dict, where: str) -> SuiteEntry:
    if isinstance(item, str):
        item = {"name": item}
    if not isinstance(item, dict) or "name" not in item:
        raise ConfigError(f"{where}: bad task entry {item!r}; use a name or {{name: ..., num_fewshot: ...}}")
    reject_unknown_keys(item, TASK_KEYS, f"{where} task '{item.get('name')}'")
    # Key by key, the entry wins over the suite's `defaults`. This is not a deep merge:
    # an entry's gen_kwargs REPLACES defaults.gen_kwargs as a whole (repeat shared keys).
    # How gen_kwargs then combine with the profile and the task: evalkit.generation.
    entry = SuiteEntry(**{**defaults, **item})
    if entry.limit is not None and (isinstance(entry.limit, bool) or not isinstance(entry.limit, (int, float))
                                    or entry.limit <= 0):
        raise ConfigError(f"{where} task '{entry.name}': limit must be a count like 50 or a fraction like 0.1")
    return entry
