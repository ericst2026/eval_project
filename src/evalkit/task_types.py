"""Classify lm-eval tasks by the kind of model request they send.

* LL   - ``multiple_choice`` / ``loglikelihood``: score given answer options
* PPL  - ``loglikelihood_rolling``: score whole documents (perplexity)
* GEN  - ``generate_until``: free-form generation
* EXEC - GEN whose metric executes the generated code (pass@k)

User guide: doc/user-guide/concepts.html#request-types.
"""

from __future__ import annotations

from typing import Any

OUTPUT_TYPE_TO_REQUEST = {
    "multiple_choice": "LL",
    "loglikelihood": "LL",
    "loglikelihood_rolling": "PPL",
    "generate_until": "GEN",
}


def request_type(task_config: Any) -> str:
    """Request type of a task.

    Args:
        task_config: ``task.config`` of a built lm-eval task.

    Returns:
        ``"LL"``, ``"PPL"``, ``"GEN"`` or ``"EXEC"``.
    """
    kind = OUTPUT_TYPE_TO_REQUEST.get(task_config.output_type, task_config.output_type)
    metrics = " ".join(str(m.get("metric")) for m in (task_config.metric_list or []))
    # HumanEval/MBPP score with pass@k, which runs the generated code.
    return "EXEC" if kind == "GEN" and "pass" in metrics else kind
