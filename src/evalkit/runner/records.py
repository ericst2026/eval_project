"""Per-sample records: everything needed to analyse a task later without re-running it.

lm-eval logs one entry per (document, filter). We merge them into one record
per document:

    {task, doc_id, request_type, prompt, gold,
     options:  [{text, loglikelihood, is_greedy}]   # LL tasks
     outputs:  [generated text or rolling loglikelihood]   # GEN / PPL
     filters:  {filter: {extracted, metrics: {metric: value}}}
     prompt_tokens, output_tokens, latency_s, request_errors,
     doc_meta: short scalar fields of the source document (e.g. category)}

User guide: doc/user-guide/results.html#per-sample-records.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from evalkit.backends.lm_models import prompt_text, request_key
from evalkit.stats import to_float

MAX_META_CHARS = 200  # keep record files small: long passages stay in data/


def load_request_log(path: Path) -> dict[str, dict[str, Any]]:
    """Sum latency and collect errors per prompt key from ``requests.jsonl``."""
    by_key: dict[str, dict[str, Any]] = defaultdict(lambda: {"latency_s": 0.0, "errors": []})
    if not path.is_file():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if not entry.get("key"):
            continue
        slot = by_key[entry["key"]]
        slot["latency_s"] += entry.get("latency_s") or 0.0
        if entry.get("error"):
            slot["errors"].append(entry["error"])
        if "thinking_finished" in entry:
            slot["thinking_finished"] = slot.get("thinking_finished", True) and bool(entry["thinking_finished"])
    return dict(by_key)


def build_records(task: str, request_type: str, samples: Iterable[dict[str, Any]],
                  request_log: dict[str, dict[str, Any]],
                  count_tokens: Callable[[str], int] | None) -> list[dict[str, Any]]:
    """Merge lm-eval's logged samples into one record per document.

    Args:
        task: Leaf task name.
        request_type: ``LL``, ``PPL``, ``GEN`` or ``EXEC``.
        samples: ``results["samples"][task]`` from ``simple_evaluate``.
        request_log: Output of :func:`load_request_log`.
        count_tokens: Tokenizer-based counter, or None to skip token counts.

    Returns:
        Records sorted by ``doc_id``.
    """
    records: dict[int, dict[str, Any]] = {}
    for sample in samples:
        doc_id = int(sample["doc_id"])
        if doc_id not in records:
            records[doc_id] = _base_record(task, request_type, sample, request_log, count_tokens)
        records[doc_id]["filters"][sample.get("filter", "none")] = {
            "extracted": _plain(sample.get("filtered_resps")),
            # "bypass" is lm-eval's placeholder in predict_only mode, not a metric.
            "metrics": {m: _metric_value(sample.get(m)) for m in sample.get("metrics", []) if m != "bypass"},
        }
    return [records[k] for k in sorted(records)]


def _base_record(task: str, request_type: str, sample: dict, request_log: dict,
                 count_tokens: Callable[[str], int] | None) -> dict[str, Any]:
    arguments = sample.get("arguments") or []
    prompt = _prompt(arguments[0][0]) if arguments and arguments[0] else ""
    record: dict[str, Any] = {
        "task": task,
        "doc_id": int(sample["doc_id"]),
        "request_type": request_type,
        "prompt": prompt,
        "gold": _plain(sample.get("target")),
        "options": None,
        "outputs": None,
        "filters": {},
        "prompt_tokens": count_tokens(prompt) if count_tokens and prompt else None,
        "output_tokens": None,
        "latency_s": None,
        "request_errors": [],
        "doc_hash": sample.get("doc_hash"),
        "prompt_hash": sample.get("prompt_hash"),
        "doc_meta": _doc_meta(sample.get("doc")),
    }
    resps = sample.get("resps") or []
    if request_type == "LL":
        record["options"] = [
            {"text": arg[1] if len(arg) > 1 else None,
             "loglikelihood": to_float(resp[0][0]), "is_greedy": bool(resp[0][1])}
            for arg, resp in zip(arguments, resps, strict=False)
        ]
    else:
        # One response per request; a task with `repeats: n` has n responses per request
        # (sampled pass@k): keep them all.
        record["outputs"] = _plain([x for r in resps for x in (r if isinstance(r, (list, tuple)) else [r])])
        texts = [o for o in record["outputs"] if isinstance(o, str)]
        if count_tokens and texts:
            record["output_tokens"] = sum(count_tokens(t) for t in texts)
    logged = request_log.get(request_key(prompt)) if prompt else None
    if logged:
        record["latency_s"] = round(logged["latency_s"], 4)
        record["request_errors"] = logged["errors"]
        if "thinking_finished" in logged:
            record["thinking_finished"] = logged["thinking_finished"]
    return record


def _prompt(context: Any) -> str:
    """The stored prompt: plain text, or for chat prompts the messages as JSON (images left out,
    see evalkit.backends.lm_models.prompt_text). A JsonChatStr may arrive as a 1-item list."""
    if isinstance(context, (list, tuple)) and len(context) == 1 and isinstance(context[0], str):
        context = _Chat(context[0])
    return prompt_text(context)


class _Chat:
    """Stand-in for lm-eval's JsonChatStr (a NamedTuple with one field, ``prompt``)."""

    def __init__(self, prompt: str) -> None:
        self.prompt = prompt


def _doc_meta(doc: Any) -> dict[str, Any]:
    if not isinstance(doc, dict):
        return {}
    return {k: v for k, v in doc.items()
            if isinstance(v, (int, float, bool)) or (isinstance(v, str) and len(v) <= MAX_META_CHARS)}


def _metric_value(value: Any) -> Any:
    number = to_float(value)
    return number if number is not None else _plain(value)


def _plain(value: Any) -> Any:
    """Make lm-eval values JSON-friendly (tuples -> lists, numpy -> float)."""
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value
