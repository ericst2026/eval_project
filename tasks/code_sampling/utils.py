"""Helpers for evalkit's sampled code tasks (reuses lm-eval's MBPP helpers).

Scoring is NOT done here: evalkit generates the answers (predict_only) and
executes every sampled program in its own sandbox, then computes the unbiased
pass@k estimator (src/evalkit/sandbox/scoring.py).
"""

from lm_eval.tasks.mbpp.utils import build_predictions, list_fewshot_samples  # noqa: F401 - used by the YAML


def pass_at_k(references, predictions, k=None):
    raise RuntimeError("scored by evalkit's code executor (python main.py run ...), not by lm-eval")
