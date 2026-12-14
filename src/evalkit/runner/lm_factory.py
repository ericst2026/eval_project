"""Create the lm-eval model object for a job (once per job, reused for every task).

Resume support: the executor passes ``use_cache=<work dir>/request_cache`` to
``lm_eval.simple_evaluate``, which wraps this model in lm-eval's
``CachingLM``. Every answered request is saved in that SQLite file, so an
interrupted job does not send finished requests again.
User guide: doc/user-guide/partial-evaluation.html#resume.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evalkit.backends import get_backend, register_lm_eval_models
from evalkit.config import ModelProfile


def build_lm(profile: ModelProfile, work_dir: Path, sampling_seed: int | None = None) -> Any:
    """Instantiate the lm-eval model for ``profile``.

    Args:
        profile: The model profile.
        work_dir: The job's work folder (holds the request log).

    Returns:
        An lm-eval ``LM`` instance.
    """
    from lm_eval.api.registry import get_model

    register_lm_eval_models()
    request_log = str(work_dir / "requests.jsonl")
    model_type, model_args = get_backend(profile.backend).lm_eval_model(profile, request_log)
    if sampling_seed is not None and profile.backend == "vllm":
        model_args["seed"] = sampling_seed  # API models: base seed of every request (repeats add 0, 1, 2, ...)
    return get_model(model_type).create_from_arg_obj(model_args)


def request_cache_path(work_dir: Path) -> str:
    """Path prefix for lm-eval's request cache (lm-eval appends ``_rank0.db``)."""
    return str(work_dir / "request_cache")
