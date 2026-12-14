"""Helpers of evalkit's reference-reproduction tasks.

* MBPP: re-export of lm-eval's helpers for the 0-shot task (scored by evalkit's executor).
* GSM8K: ``canonical_numbers`` filter, so "16.00" and "16" are the same answer.
"""

import re

from lm_eval.tasks.mbpp.utils import list_fewshot_samples, pass_at_1  # noqa: F401 - used by the YAML

_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


def canonical_number(text: str) -> str:
    """Write a number without "$", thousands separators, a final "." or trailing zeros.

    "$16.00." -> "16", "1,234.50" -> "1234.5", "-3" -> "-3". Anything that is not a
    plain number is returned unchanged (and is then compared as text, as before).
    """
    if not isinstance(text, str):
        return text
    cleaned = text.strip().replace("$", "").replace(",", "").rstrip(".")
    if not _NUMBER.match(cleaned):
        return text
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return "0" if cleaned in ("-0", "") else cleaned


def canonical_numbers(resps, docs):
    """lm-eval ``custom`` filter: canonical_number for every extracted answer."""
    return [[canonical_number(r) for r in rs] if isinstance(rs, list) else canonical_number(rs) for rs in resps]
