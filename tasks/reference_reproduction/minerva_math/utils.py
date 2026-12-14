"""MATH (Minerva 4-shot) as lm-eval's minerva_math, with one more metric: math_equiv.

lm-eval reports two checks of the final answer:
* exact_match: the original MATH / Minerva criterion (normalised strings, is_equiv);
* math_verify: symbolic comparison (math_verify.parse / verify).
math_verify cannot compare TEXT answers ("Evelyn", "neither", a letter): on
Qwen3-4B-Base (2026-11-24) 18 of 5,000 answers were correct by exact_match but
rejected by math_verify. math_equiv counts an answer as correct when EITHER check
accepts it; neither check accepts wrong answers (string equality after
normalisation cannot), so math_equiv only removes false negatives.
"""

from lm_eval.tasks.minerva_math.utils import (  # noqa: F401 - used by the YAML
    doc_to_text,
    list_fewshot_samples,
    process_docs,
    process_results,
)


def process_results_equiv(doc: dict, results: list[str]) -> dict[str, int]:
    scores = process_results(doc, results)
    scores["math_equiv"] = max(scores["exact_match"], scores["math_verify"])
    return scores
