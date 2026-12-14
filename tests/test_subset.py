"""Partial evaluation: subset selection (R3)."""

import pytest

from evalkit.errors import ConfigError
from evalkit.runner.subset import SubsetSpec, choose_indices, count_for, subset_record


def test_full_returns_none():
    assert choose_indices(SubsetSpec(), 100, "t") is None


def test_first_count_and_fraction():
    assert choose_indices(SubsetSpec("first", 5), 100, "t") == [0, 1, 2, 3, 4]
    assert count_for(SubsetSpec("first", 0.1), 95) == 10  # ceil(9.5)
    assert count_for(SubsetSpec("first", 500), 20) == 20  # capped at n_total


def test_random_is_reproducible_and_task_specific():
    spec = SubsetSpec("random", 10, seed=7)
    a = choose_indices(spec, 1000, "task_a")
    assert a == choose_indices(spec, 1000, "task_a")
    assert a != choose_indices(spec, 1000, "task_b")
    assert a == sorted(a) and len(set(a)) == 10


def test_subset_larger_than_task_is_full():
    assert choose_indices(SubsetSpec("random", 50), 20, "t") is None


def test_record_says_partial():
    rec = subset_record(SubsetSpec("first", 3), 10, [0, 1, 2])
    assert rec["is_full"] is False and rec["n_selected"] == 3 and rec["n_total"] == 10


@pytest.mark.parametrize("mode,size", [("first", None), ("random", 0), ("bogus", 1)])
def test_invalid_specs(mode, size):
    with pytest.raises(ConfigError):
        SubsetSpec(mode, size)
