"""Statistics helpers and report generation."""

import pytest

from evalkit.reports.compare import holm_adjust
from evalkit.reports.job_data import choose_primary, describe_subset
from evalkit.reports.markdown import fmt_ci
from evalkit.stats import ci95, mcnemar, paired_difference, unpaired_difference, wilson_interval


def test_ci95_and_unknown_stderr():
    assert ci95(0.5, 0.1) == pytest.approx((0.304, 0.696))
    assert ci95(0.5, None) == (None, None)


def test_wilson_stays_inside_0_1():
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and 0 < high < 0.35
    low, high = wilson_interval(10, 10)
    assert 0.65 < low < 1 and high == 1.0


def test_unpaired_uses_root_sum_of_squares():
    r = unpaired_difference(0.50, 0.03, 0.60, 0.04)
    assert r["se"] == pytest.approx(0.05)
    assert r["significant"] is True and r["method"] == "unpaired"


def test_paired_binary_uses_mcnemar():
    a = [1, 1, 1, 1, 0, 0, 0, 0, 1, 1] * 5
    b = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1] * 5
    r = paired_difference(a, b)
    assert r["method"] == "paired (McNemar exact)"
    assert r["mcnemar_b_only"] == 20 and r["mcnemar_a_only"] == 0
    assert r["significant"] is True


def test_mcnemar_no_disagreement():
    assert mcnemar([1, 0], [1, 0])["mcnemar_p"] == 1.0


def test_holm_is_stricter_than_raw():
    results = [{"p_value": 0.01}, {"p_value": 0.03}, {"p_value": 0.04}]
    holm_adjust(results)
    # thresholds 0.05/3=0.0167, 0.05/2=0.025, 0.05/1 -> first passes, 0.03 fails, and Holm stops there
    # (all three would be "significant" without correction)
    assert [r["significant_holm"] for r in results] == [True, False, False]


def test_primary_metric_prefers_acc_norm_and_strict_match():
    rows = [{"metric": "acc", "filter": "none"}, {"metric": "acc_norm", "filter": "none"}]
    assert choose_primary(rows)["metric"] == "acc_norm"
    rows = [{"metric": "exact_match", "filter": "flexible-extract"},
            {"metric": "exact_match", "filter": "strict-match"}]
    assert choose_primary(rows)["filter"] == "strict-match"


def test_display_clamps_proportion_interval():
    assert fmt_ci(-0.016, 0.049, "exact_match") == "[0.0%, 4.9%] †"
    assert fmt_ci(10.0, 12.0, "word_perplexity") == "[10.000, 12.000]"


def test_describe_subset():
    assert describe_subset({"mode": "full", "size": None, "seed": 1}) == "full"
    assert describe_subset({"mode": "random", "size": 60.0, "seed": 1}) == "random 60 (seed 1)"
    assert describe_subset({"mode": "first", "size": 0.1, "seed": 1}) == "first 10%"
