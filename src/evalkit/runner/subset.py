"""Choose which documents of a task to evaluate (requirement R3).

Modes:

* ``full``   - every document
* ``first``  - the first N documents (or the first fraction, e.g. 0.1 = 10%)
* ``random`` - N documents (or a fraction) drawn with a fixed seed

The chosen indices are stored with the job, so a subset is always exactly
reproducible and every result says which subset it is based on.
User guide: doc/user-guide/partial-evaluation.html.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from evalkit.errors import ConfigError

MODES = ("full", "first", "random")


@dataclass(frozen=True)
class SubsetSpec:
    """How much of each task to evaluate.

    Attributes:
        mode: ``full``, ``first`` or ``random``.
        size: A count (``>= 1``) or a fraction (``0 < size < 1``); unused for full.
        seed: Seed for ``random`` mode.
    """

    mode: str = "full"
    size: float | None = None
    seed: int = 1234

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ConfigError(f"subset mode must be one of {MODES}, got '{self.mode}'")
        if self.mode != "full" and (self.size is None or self.size <= 0):
            raise ConfigError("a partial subset needs a size: a count like 200 or a fraction like 0.1")

    def to_record(self) -> dict:
        """Plain-data form for manifests."""
        return {"mode": self.mode, "size": self.size, "seed": self.seed}


def count_for(spec: SubsetSpec, n_total: int) -> int:
    """How many documents the spec selects out of ``n_total``."""
    if spec.mode == "full" or spec.size is None:
        return n_total
    if spec.size < 1:
        return max(1, math.ceil(n_total * spec.size))
    return min(n_total, int(spec.size))


def task_subset_spec(spec: SubsetSpec, limit: float | None, n_total: int) -> SubsetSpec:
    """The subset of one task: ``spec`` (``--limit``) combined with its suite entry's ``limit``.

    The smaller number of documents wins. A suite limit on a full run draws a
    seeded random sample (``--seed``), so it is spread over the whole task.
    """
    if limit is None:
        return spec
    entry = SubsetSpec("random" if spec.mode == "full" else spec.mode, limit, spec.seed)
    if spec.mode != "full" and count_for(spec, n_total) <= count_for(entry, n_total):
        return spec
    return entry


def choose_indices(spec: SubsetSpec, n_total: int, task_name: str) -> list[int] | None:
    """Pick document indices for one task.

    Args:
        spec: The subset definition.
        n_total: Number of documents in the task's evaluation split.
        task_name: Mixed into the random seed so each task gets its own
            sample, while staying reproducible.

    Returns:
        Sorted indices, or None for a full run.
    """
    n = count_for(spec, n_total)
    if spec.mode == "full" or n >= n_total:
        return None
    if spec.mode == "first":
        return list(range(n))
    # Seed per task: adding a task to a suite never changes another task's sample.
    rng = random.Random(f"{spec.seed}:{task_name}")
    return sorted(rng.sample(range(n_total), n))


def subset_record(spec: SubsetSpec, n_total: int, indices: list[int] | None) -> dict:
    """What is stored per task: the definition plus the exact indices."""
    return {
        **spec.to_record(),
        "n_total": n_total,
        "n_selected": n_total if indices is None else len(indices),
        "is_full": indices is None,
        "indices": indices,
    }
