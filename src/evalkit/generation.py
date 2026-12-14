"""The decoding parameters a task's requests really use.

Three layers decide them (later wins):

1. lm-eval's defaults: a generation task without ``generation_kwargs`` gets
   ``{temperature: 0, do_sample: false, max_gen_toks: 256, until: [<fewshot delimiter>]}``.
2. The task's YAML ``generation_kwargs`` (stop sequences, token limit, ...).
3. The model profile's ``gen_kwargs``: they OVERRIDE the same keys of every
   generation task (lm-eval ``simple_evaluate(gen_kwargs=...)``).

The model's ``max_gen_toks`` is used only when the result has no token limit.
Log-likelihood and perplexity tasks generate nothing: they score given text
with ``temperature 0, max_tokens 1, logprobs 1, echo`` and no sampling.
Everything else (vLLM defaults for unsent keys) is why profiles should send
every sampling parameter explicitly. User guide: doc/user-guide/generation-parameters.html.
"""

from __future__ import annotations

import fnmatch
from typing import Any

SEED = 1234  # lm-eval's per-request seed for API models
# Keys that decide HOW tokens are chosen. A task designed to sample keeps its own.
SAMPLING_KEYS = frozenset({"temperature", "top_p", "top_k", "min_p", "do_sample"})


def task_overrides(task_name: str, suite_entry: str, task_sampling: bool, task_gen_keys: tuple[str, ...] | list[str],
                   entry_gen_kwargs: dict[str, Any] | None, profile_gen_kwargs: dict[str, Any] | None,
                   profile_task_gen_kwargs: dict[str, dict[str, Any]] | None) -> dict[str, Any]:
    """Generation settings evalkit passes to lm-eval for one task (they override the task YAML).

    Precedence, later wins:

    1. profile ``gen_kwargs``: the model's default decoding for every generation task.
       Tasks DESIGNED to sample (YAML ``do_sample: true``, e.g. pass@k with n samples)
       keep their own temperature / top_p / top_k / min_p and every key they set.
    2. suite entry ``gen_kwargs``: the benchmark's protocol in that suite (same for every
       model, so scores stay comparable).
    3. profile ``task_gen_kwargs``: model-specific settings for tasks whose name or suite
       entry matches a glob (e.g. ``"aime*"``); recorded with every result.

    If the result samples (temperature > 0) ``do_sample: true`` is added, so every
    backend samples (lm-eval's in-process backend ignores temperature otherwise).
    """
    base = dict(profile_gen_kwargs or {})
    if task_sampling:
        base = {k: v for k, v in base.items() if k not in SAMPLING_KEYS and k not in set(task_gen_keys)}
    base.update(entry_gen_kwargs or {})
    for pattern, kwargs in (profile_task_gen_kwargs or {}).items():
        if fnmatch.fnmatchcase(task_name, pattern) or fnmatch.fnmatchcase(suite_entry, pattern):
            base.update(kwargs or {})
    if float(base.get("temperature", 0) or 0) > 0:
        base["do_sample"] = True
    elif "temperature" in base:
        base["do_sample"] = False
    return base


SCORING_ONLY = {"temperature": 0.0, "max_tokens": 1, "logprobs": 1, "echo": True}


def is_greedy(decoding: dict[str, Any]) -> bool:
    """True if these settings always pick the most likely token (same answer every time).

    Greedy: no sampling, temperature 0, or top_k 1 (only one candidate token left).
    """
    if not decoding.get("do_sample", float(decoding.get("temperature", 0) or 0) > 0):
        return True
    return float(decoding.get("temperature", 0) or 0) == 0 or decoding.get("top_k") == 1


def check_repeats_sample(task_name: str, repeats: int, task_decoding: dict[str, Any],
                         overrides: dict[str, Any]) -> str | None:
    """Problem text if a task takes several answers per problem but decodes greedily.

    Several answers per problem (pass@k, self-consistency, avg@k) only make sense
    with sampling: greedy decoding gives the same answer every time.
    """
    decoding = {**task_decoding, **overrides}
    if repeats > 1 and is_greedy(decoding):
        shown = {k: decoding[k] for k in ("do_sample", "temperature", "top_p", "top_k") if k in decoding}
        return (f"task '{task_name}' takes {repeats} answers per problem but would decode greedily ({shown}): "
                "every answer would be identical and pass@k / multiple trials meaningless. Remove the "
                "temperature/top_k override for this task (suite gen_kwargs or profile task_gen_kwargs) so it "
                "samples (temperature > 0, top_k != 1).")
    return None


def effective_generation(output_type: str | None, task_gen_kwargs: dict[str, Any] | None,
                         profile_gen_kwargs: dict[str, Any] | None, model_max_gen_toks: int) -> dict[str, Any]:
    """Decoding parameters sent for one task, as lm-eval builds the request.

    Args:
        output_type: The task's lm-eval ``output_type``.
        task_gen_kwargs: The task's ``generation_kwargs`` (with lm-eval's defaults applied).
        profile_gen_kwargs: The model profile's ``gen_kwargs`` (override); None if
            ``task_gen_kwargs`` already contains them (as in a finished job's config).
        model_max_gen_toks: The profile's ``max_gen_toks``.

    Returns:
        ``{"mode": "generate" | "score", ...request parameters}``.
    """
    if output_type != "generate_until":
        return {"mode": "score", **SCORING_ONLY, "seed": SEED}
    kwargs = dict(task_gen_kwargs or {})
    kwargs.update(profile_gen_kwargs or {})
    kwargs.pop("do_sample", None)  # not sent: temperature decides (0 = greedy)
    max_tokens = kwargs.pop("max_tokens", None) or kwargs.pop("max_gen_toks", None) or model_max_gen_toks
    kwargs.pop("max_gen_toks", None)
    until = kwargs.pop("until", None)
    stop = [until] if isinstance(until, str) else list(until or [])
    return {"mode": "generate", "temperature": float(kwargs.pop("temperature", 0.0)), "max_tokens": int(max_tokens),
            "stop": stop, "seed": SEED, **kwargs}
