"""Small statistics helpers used when storing and comparing results.

User guide: doc/user-guide/statistics.html (stderr, confidence intervals,
paired vs unpaired comparisons).
"""

from __future__ import annotations

import math
from typing import Any

Z_95 = 1.96  # two-sided 95% normal quantile


def to_float(value: Any) -> float | None:
    """Convert lm-eval numbers (incl. numpy and 'N/A') to float or None."""
    if value is None or isinstance(value, str):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def ci95(value: float | None, stderr: float | None) -> tuple[float | None, float | None]:
    """95% confidence interval ``value ± 1.96 × stderr``.

    Why the normal approximation: lm-eval reports a standard error per
    metric (analytic for means, bootstrap otherwise); with the sample sizes
    of real benchmarks the normal interval is the standard choice.
    See doc/user-guide/statistics.html#confidence-intervals.

    Returns:
        ``(low, high)``, or ``(None, None)`` when the stderr is unknown
        (e.g. a subset of 1 sample).
    """
    if value is None or stderr is None:
        return None, None
    return value - Z_95 * stderr, value + Z_95 * stderr


def wilson_interval(successes: int, n: int) -> tuple[float | None, float | None]:
    """95% Wilson score interval for a proportion.

    Why: the normal interval (value ± 1.96 × stderr) collapses to a single
    point at 0% or 100% and is too narrow for small n; Wilson stays honest.
    See doc/user-guide/statistics.html#small-samples.
    """
    if n == 0:
        return None, None
    p = successes / n
    denom = 1 + Z_95**2 / n
    centre = (p + Z_95**2 / (2 * n)) / denom
    half = Z_95 * math.sqrt(p * (1 - p) / n + Z_95**2 / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def unpaired_difference(value_a: float, se_a: float | None, value_b: float, se_b: float | None) -> dict[str, Any]:
    """Difference B - A for two jobs evaluated on DIFFERENT samples.

    Uses ``SE = sqrt(SE_A² + SE_B²)`` and a 95% normal interval (spec section 4).
    """
    diff = value_b - value_a
    if se_a is None or se_b is None:
        return {"diff": diff, "se": None, "ci95_low": None, "ci95_high": None, "p_value": None,
                "significant": None, "method": "unpaired (stderr unknown)"}
    se = math.sqrt(se_a**2 + se_b**2)
    return _with_interval(diff, se, "unpaired")


def paired_difference(values_a: list[float], values_b: list[float]) -> dict[str, Any]:
    """Difference B - A for two jobs scored on the SAME documents.

    Pairing removes the document-difficulty variance both jobs share, so
    the interval is much narrower than the unpaired one for the same data.
    See doc/user-guide/statistics.html#paired-comparisons.

    Args:
        values_a: Per-document metric values of job A.
        values_b: Per-document values of job B, same order and documents.
    """
    n = len(values_a)
    diffs = [b - a for a, b in zip(values_a, values_b, strict=True)]
    mean = sum(diffs) / n if n else 0.0
    if n < 2:
        return {"diff": mean, "se": None, "ci95_low": None, "ci95_high": None, "p_value": None,
                "significant": None, "method": "paired (n < 2)", "n_pairs": n}
    variance = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    result = _with_interval(mean, math.sqrt(variance / n), "paired")
    result["n_pairs"] = n
    if all(v in (0.0, 1.0) for v in values_a + values_b):
        # Right/wrong outcomes: the exact McNemar test is valid for any n, so it
        # decides significance; the interval above stays as an approximate range.
        result.update(mcnemar(values_a, values_b))
        result["p_value"] = result["mcnemar_p"]
        result["significant"] = result["mcnemar_p"] < 0.05
        result["method"] = "paired (McNemar exact)"
    return result


def mcnemar(values_a: list[float], values_b: list[float]) -> dict[str, Any]:
    """Exact McNemar test for paired right/wrong outcomes.

    Only documents where the two jobs DISAGREE carry information:
    ``a_only`` (A right, B wrong) vs ``b_only``. Under "no difference" each
    disagreement is a fair coin flip, so we use an exact binomial test.
    """
    from scipy.stats import binomtest

    a_only = sum(1 for a, b in zip(values_a, values_b, strict=True) if a == 1 and b == 0)
    b_only = sum(1 for a, b in zip(values_a, values_b, strict=True) if a == 0 and b == 1)
    discordant = a_only + b_only
    p = float(binomtest(b_only, discordant).pvalue) if discordant else 1.0
    return {"mcnemar_a_only": a_only, "mcnemar_b_only": b_only, "mcnemar_p": p}


def _with_interval(diff: float, se: float, method: str) -> dict[str, Any]:
    from scipy.stats import norm

    low, high = diff - Z_95 * se, diff + Z_95 * se
    p_value = float(2 * norm.sf(abs(diff) / se)) if se > 0 else (0.0 if diff else 1.0)
    return {"diff": diff, "se": se, "ci95_low": low, "ci95_high": high, "p_value": p_value,
            "significant": bool(not (low <= 0 <= high)), "method": method}
