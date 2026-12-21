"""The decoding parameters a task's requests really use, and the order that builds them.

For an lm-eval GENERATION task (``output_type: generate_until``) the final
parameters are built in this order; a later step overwrites the same KEY of an
earlier one (a shallow ``dict.update``: a list such as ``until`` is replaced,
never merged):

1. lm-eval's defaults (``lm_eval/config/task.py``): a task without
   ``generation_kwargs`` gets ``{temperature: 0.0, do_sample: false,
   max_gen_toks: 256, until: [<fewshot delimiter>]}``; a task with
   ``generation_kwargs`` but no ``until`` gets ``until: [<fewshot delimiter>]``.
2. The task's YAML ``generation_kwargs``: stop sequences, token limit, and for
   tasks designed to sample (``do_sample: true``, e.g. pass@k) their sampling.
3. evalkit's overrides for the task, built by :func:`task_overrides` from
   3a. the model profile's ``gen_kwargs``   (model default; skipped in part for sampling tasks),
   3b. the suite entry's ``gen_kwargs``     (benchmark protocol; suite ``defaults`` if the entry has none),
   3c. the profile's ``task_gen_kwargs``    (model-specific rules matched by glob),
   and a ``do_sample`` that agrees with the resulting temperature.
   The executor passes them as ``simple_evaluate(gen_kwargs=...)``; lm-eval
   applies them with ``task.config.generation_kwargs.update(...)`` (evaluator.py).
4. The answer-budget check (``backends/lm_models.py``): if ``max_gen_toks``
   plus the longest prompt does not fit ``max_length``, the task is run again
   with the largest ``max_gen_toks`` that fits (recorded as ``answer_budget_capped``).
5. The backend turns them into a request (``_create_payload`` in lm-eval's
   ``openai_completions.py``, wrapped by ``EvalkitCompletions`` / ``EvalkitChat``):
   ``max_tokens`` = ``max_tokens`` key, else ``max_gen_toks``, else the
   PROFILE's ``max_gen_toks``; ``do_sample`` is dropped (temperature decides);
   ``until`` becomes ``stop`` (plus the end-of-text token); the seed is
   ``--sampling-seed`` (default 1234), + k for the k-th sampled repeat of a
   prompt; every other key is sent
   as is (top_p, presence_penalty, ...). Keys that are not sent fall back to
   the SERVER's defaults (vLLM ``--generation-config``), which is why profiles
   should send every sampling parameter explicitly.

Log-likelihood and perplexity tasks generate nothing: every request scores
given text with ``temperature 0, max_tokens 1, logprobs 1, echo`` and none of
the above applies. evalkit's own evaluations (MT-Bench, SimpleQA) and judges
do not use steps 1-4 either: their temperature and token limits are fixed by
their reference implementations (``evaluations/*.py``, ``judges/llm_judge.py``)
and sent by ``evalkit.chat_client``, which adds the profile's
``chat_template_args`` and, LAST, ``chat_extra_body``.

``python main.py params --model <profile> --suite <suite>`` prints the result
per task without calling the model. User guide:
doc/user-guide/generation-parameters.html#where-the-parameters-come-from.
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

    The result is only the OVERRIDE: lm-eval applies it on top of the task's own
    ``generation_kwargs`` (step 3 of the module docstring), so keys not named
    here keep the task's values.
    """
    # 3a. Model default. A task designed to sample keeps its own decoding: the profile's
    #     sampling keys are dropped even where the task does not set them (top_p unset in
    #     the task -> server default, not the profile's greedy top_p), and so is every key
    #     the task sets itself. For greedy tasks the profile wins over the task's own keys,
    #     including until / max_gen_toks if a profile sets them (better left to the task).
    base = dict(profile_gen_kwargs or {})
    if task_sampling:
        base = {k: v for k, v in base.items() if k not in SAMPLING_KEYS and k not in set(task_gen_keys)}
    # 3b. Benchmark protocol from the suite entry (or the suite's `defaults`, which an entry's
    #     own gen_kwargs REPLACES as a whole, see config/suites.py). Wins over the model default.
    base.update(entry_gen_kwargs or {})
    # 3c. Model-specific rules, last: every pattern that matches the leaf task or its suite
    #     entry applies, in the order they are written in the profile (a later match wins).
    for pattern in matching_rules(task_name, suite_entry, profile_task_gen_kwargs):
        base.update((profile_task_gen_kwargs or {})[pattern] or {})
    # do_sample follows the temperature, so the API backends (which drop do_sample and use
    # temperature) and the hf backend (which uses do_sample) decode the same way. A
    # do_sample WITHOUT a temperature is left as given: set temperature, not do_sample.
    if float(base.get("temperature", 0) or 0) > 0:
        base["do_sample"] = True
    elif "temperature" in base:
        base["do_sample"] = False
    return base


def matching_rules(task_name: str, suite_entry: str, rules: dict[str, Any] | None) -> list[str]:
    """The ``task_gen_kwargs`` patterns that apply to a task (glob on leaf task or suite entry),
    in the order they are written in the profile."""
    return [pattern for pattern in (rules or {})
            if fnmatch.fnmatchcase(task_name, pattern) or fnmatch.fnmatchcase(suite_entry, pattern)]


def ignored_settings(task_name: str, suite_entry: str, entry_gen_kwargs: dict[str, Any] | None,
                     profile_task_gen_kwargs: dict[str, dict[str, Any]] | None) -> str | None:
    """Warning text if per-task generation settings name an evalkit evaluation (MT-Bench,
    SimpleQA): those fix their decoding by protocol and never read gen_kwargs."""
    sources = ([f"suite gen_kwargs {entry_gen_kwargs}"] if entry_gen_kwargs else []) + [
        f"profile task_gen_kwargs '{p}'" for p in matching_rules(task_name, suite_entry, profile_task_gen_kwargs)]
    if not sources:
        return None
    return (f"{task_name}: {' and '.join(sources)} ignored: this evaluation's temperature and token limits are "
            "fixed by its reference implementation (see doc/user-guide/generation-parameters.html)")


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
    """Decoding parameters sent for one task, as lm-eval builds the request (steps 1-3 and 5
    of the module docstring for the API backends; the answer-budget cap of step 4 is
    recorded separately as ``answer_budget_capped``).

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
