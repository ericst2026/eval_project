"""lm-eval model classes registered by evalkit: ``evalkit-completions`` and ``evalkit-chat``.

They are lm-eval's own ``local-completions`` / ``local-chat-completions``
with these additions:

1. Several replica URLs (``base_urls``) with a per-replica concurrency cap.
2. A per-request log (latency, replica, error) written to a JSONL file, so
   per-sample latency can be stored with the results.
3. Stop sequences: OpenAI-compatible servers (vLLM 0.34 checks it) accept at
   most ``MAX_SERVER_STOP`` = 4; tasks such as HumanEval define 5. The first 4
   go to the server and the generation is cut at the earliest of ALL of them
   here, so the result equals a server that applied every one.
5. Thinking mode (``thinking=True``): no stop sequences go to the server (they could
   match inside the reasoning); the answer is the text after ``</think>`` and the
   task's stop sequences are applied to it; unfinished thinking -> empty answer,
   logged per request (``thinking_finished``). See evalkit.thinking.
4. ``chat_template_args`` (e.g. ``{enable_thinking: false}`` for Qwen3/3.5):
   passed to the tokenizer's chat template when evalkit renders prompts itself
   (completions endpoint) and sent as ``chat_template_kwargs`` to chat endpoints.

Only ``amodel_call`` (one HTTP request) is replaced; prompt building,
payloads, response parsing, retries and caching all stay lm-eval's.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
import time
from typing import Any

from lm_eval.api.registry import register_model
from lm_eval.models.api_models import LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER
from lm_eval.models.openai_completions import LocalChatCompletion, LocalCompletionsAPI
from lm_eval.models.utils import handle_stop_sequences

from evalkit.backends.replica_pool import ReplicaPool
from evalkit.thinking import split_answer, thinking_open

log = logging.getLogger(__name__)
_LOG_LOCK = threading.Lock()
MAX_SERVER_STOP = 4  # OpenAI API limit, enforced by vLLM's request validation


def request_key(context: Any) -> str:
    """Short stable key for a prompt, used to join request logs to samples (see prompt_text)."""
    return hashlib.sha1(prompt_text(context).encode("utf-8")).hexdigest()[:16]


def prompt_text(context: Any) -> str:
    """The prompt as text: a plain prompt as is; a chat prompt (lm-eval's JsonChatStr, JSON
    messages) as its messages without images, so that the request (where lm-eval has added the
    images) and the stored record (where it has not) give the same text and the same key."""
    if isinstance(context, str):
        return context
    raw = getattr(context, "prompt", None)
    if not isinstance(raw, str):
        return ""
    try:
        messages = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(messages, list):
        return raw
    plain = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):  # [image parts..., {"type": "text", "text": ...}]: keep the text
            content = "\n".join(part.get("text", "") for part in content
                                if isinstance(part, dict) and part.get("type") == "text")
        plain.append({"role": message.get("role"), "content": content} if isinstance(message, dict) else message)
    return json.dumps(plain, ensure_ascii=False)


def split_chat_choice(choice: dict, think_end_token: str) -> tuple[str, bool]:
    """``(answer, thinking_finished)`` of one chat-endpoint choice in thinking mode.

    * ``</think>`` in the content (server without a reasoning parser): the answer follows it;
    * reasoning in a separate field (``reasoning_content`` / ``reasoning``, server with a
      reasoning parser): the content is the answer; an empty answer with ``finish_reason:
      length`` means the token limit was reached while thinking;
    * neither: the model never closed its thinking block (token limit): empty answer.
    """
    message = choice.get("message") or {}
    content = message.get("content") or ""
    if think_end_token in content:
        return content.rsplit(think_end_token, 1)[1].lstrip(), True
    if message.get("reasoning_content") or message.get("reasoning"):
        return content.lstrip(), bool(content.strip()) or choice.get("finish_reason") != "length"
    if content and choice.get("finish_reason") != "length":
        # the template closed the thinking block itself, or the server dropped the reasoning
        return content.lstrip(), True
    return "", False


def cut_at_stops(text: str, stops: list[str]) -> str:
    """Text up to the earliest occurrence of any stop sequence (what a server would return)."""
    positions = [i for i in (text.find(s) for s in stops) if i >= 0]
    return text[:min(positions)] if positions else text


CHAT_TEMPLATE_OVERHEAD = 64  # tokens a chat template adds around the messages (upper bound, chat endpoint)


class AnswerBudgetTooLarge(ValueError):
    """A task's answer budget (max_gen_toks) does not fit next to its prompts in max_length.

    Raised before any request is sent. The runner then runs the task again with the
    budget that fits (``fitting``), see evalkit.runner.executor; nothing is truncated
    silently and the change is recorded with the task's results.
    """

    def __init__(self, task: str, requested: int, longest_prompt: int, max_length: int, key: str) -> None:
        self.task, self.requested, self.longest_prompt, self.max_length, self.key = (
            task, requested, longest_prompt, max_length, key)
        self.fitting = max_length - longest_prompt
        super().__init__(f"{task}: the task asks for up to {requested} new tokens, but its longest prompt has "
                         f"{longest_prompt} tokens and max_length leaves {max_length} for prompt + answer")


class _ReplicaMixin:
    """Shared replica + request-log behaviour for both endpoint types."""

    _chat_template_args: dict[str, Any] = {}  # noqa: RUF012 - replaced per instance
    _thinking: bool = False
    _think_end_token: str = "</think>"

    def _prompt_tokens(self, context: Any) -> int:
        """Number of tokens of one prompt (an upper bound where no tokenizer is available)."""
        text = prompt_text(context)
        return len(text.encode("utf-8")) + CHAT_TEMPLATE_OVERHEAD  # byte-level BPE: <= 1 token per byte

    def _check_answer_budget(self, requests: list) -> None:
        """Before anything is sent: does every answer budget fit next to its prompt?

        lm-eval keeps only the last ``max_length - max_gen_toks`` prompt tokens. When the
        budget is the larger part (AIME asks for 32,768 new tokens; a 32K server cannot
        hold that plus any prompt), shortening the PROMPT would garble it, and a limit
        >= max_length even makes lm-eval keep the wrong end of it. Such a task gets
        :class:`AnswerBudgetTooLarge`, and the runner retries it with the budget that fits.
        A long prompt with a small budget keeps lm-eval's behaviour (prompt left-truncated,
        logged by lm-eval).
        """
        worst: tuple[int, int, str, str] | None = None  # (longest prompt, limit, key, task)
        for request in requests:
            gen_kwargs = request.args[1] if len(request.args) > 1 else {}
            key = "max_tokens" if gen_kwargs.get("max_tokens") else "max_gen_toks"
            limit = int(gen_kwargs.get(key) or self._max_gen_toks)
            if limit + len(prompt_text(request.args[0]).encode("utf-8")) + CHAT_TEMPLATE_OVERHEAD <= self.max_length:
                continue  # fits for sure (cheap upper bound), no tokenizing needed
            tokens = self._prompt_tokens(request.args[0])
            if limit + tokens > self.max_length and limit >= tokens and (worst is None or tokens > worst[0]):
                worst = (tokens, limit, key, getattr(request, "task_name", None) or "this task")
        if worst is None:
            return
        tokens, limit, key, task = worst
        if tokens >= self.max_length:
            raise ValueError(f"{task}: a prompt has {tokens} tokens, more than the profile's max_length "
                             f"({self.max_length}) holds; raise max_length (up to the server's max_model_len)")
        raise AnswerBudgetTooLarge(task, limit, tokens, self.max_length, key)

    def _require_open_thinking(self, messages: Any) -> None:
        """Thinking mode: every prompt evalkit renders must end inside an open thinking block.

        Guards against a request silently running in the other mode (e.g. a template
        that closed the block). Chat-endpoint prompts are rendered by the server."""
        prompts = messages if isinstance(messages, list) and messages and isinstance(messages[0], list) else [messages]
        for prompt in prompts:
            if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
                tail = self.tokenizer.decode(prompt[-32:])
            elif isinstance(prompt, str):
                tail = prompt[-200:]
            else:
                continue
            if not thinking_open(tail, self._think_end_token):
                raise ValueError(f"thinking mode, but this prompt does not end in an open thinking block "
                                 f"(ends with {tail[-60:]!r}); refusing to score it in the wrong mode")

    def _request_seed(self, messages: Any, gen_kwargs: dict | None, generate: bool) -> int:
        """lm-eval sends the same seed with every request; for SAMPLED generation that makes
        all repeats of a prompt identical (vLLM: same prompt + same seed = same sample).
        The k-th repeat of a prompt gets seed + k: samples differ, runs stay reproducible."""
        if not (generate and (gen_kwargs or {}).get("do_sample")):
            return self._seed
        if not hasattr(self, "_repeat_counter"):
            self._repeat_counter: dict[str, int] = {}
        key = hashlib.sha1(json.dumps([messages, gen_kwargs], sort_keys=True, default=str).encode()).hexdigest()
        index = self._repeat_counter.get(key, 0)
        self._repeat_counter[key] = index + 1
        return self._seed + index

    def _setup_replicas(self, base_urls: list[str], endpoint_path: str, per_replica: int,
                        request_log: str | None) -> tuple[str, int]:
        urls = [u.rstrip("/") + endpoint_path for u in base_urls]
        self._replicas = ReplicaPool(urls, per_replica)
        self._request_log = request_log
        # lm-eval only uses its async path when num_concurrent > 1; the pool
        # enforces the real per-replica limit, so we never pass less than 2.
        return urls[0], max(2, per_replica * len(urls))

    async def amodel_call(self, session, sem, messages, *, generate=True, cache_keys=None,
                          ctxlens=None, gen_kwargs=None, **kwargs) -> list:
        # Step 5 of evalkit.generation: gen_kwargs here are final (task YAML + evalkit's
        # override + any answer-budget cap). lm-eval's _create_payload maps them to the
        # request: max_tokens (max_tokens key > max_gen_toks > profile max_gen_toks),
        # temperature (default 0), stop (until + end-of-text), the seed below, and every
        # other key unchanged; do_sample is dropped. Unsent keys use the server's defaults.
        all_stops: list[str] = []
        if generate:
            until = copy.deepcopy((gen_kwargs or {}).get("until"))
            all_stops = [s for s in handle_stop_sequences(until, self.eos_string) or [] if s]
        payload = self._create_payload(
            self.create_message(messages), generate=generate,
            gen_kwargs=copy.deepcopy(gen_kwargs), seed=self._request_seed(messages, gen_kwargs, generate), **kwargs,
        )
        if generate and self._thinking:
            self._require_open_thinking(messages)
            payload.pop("stop", None)  # stop strings could occur inside the reasoning: applied to the answer below
        elif generate and isinstance(payload.get("stop"), list) and len(payload["stop"]) > MAX_SERVER_STOP:
            payload["stop"] = payload["stop"][:MAX_SERVER_STOP]  # the rest is applied below
        if generate and self._chat_template_args and "messages" in payload:
            payload.setdefault("chat_template_kwargs", dict(self._chat_template_args))
        async with sem, self._replicas.slot() as url:
            started = time.perf_counter()
            try:
                outputs = await self._post(session, url, payload)
            except Exception as exc:
                self._log_request(url, cache_keys, started, generate, error=repr(exc))
                raise  # lm-eval's retry wrapper decides whether to try again
        answers = (self.parse_generations(outputs=outputs) if generate
                   else self.parse_logprobs(outputs=outputs, tokens=messages, ctxlens=ctxlens))
        extra: dict[str, Any] = {}
        if generate and self._thinking and "messages" in payload and isinstance(outputs, dict):
            choices = sorted(outputs.get("choices") or [], key=lambda c: c.get("index", 0))
            split = [split_chat_choice(c, self._think_end_token) for c in choices] or [("", False)]
            answers = [cut_at_stops(answer, all_stops) for answer, _ in split]
            extra["thinking_finished"] = all(finished for _, finished in split)
        elif generate and self._thinking:
            split = [split_answer(a or "", self._think_end_token, "messages" in payload) for a in answers]
            answers = [cut_at_stops(answer, all_stops) for answer, _ in split]
            extra["thinking_finished"] = all(finished for _, finished in split)
        elif generate and len(all_stops) > MAX_SERVER_STOP:
            answers = [a if a is None else cut_at_stops(a, all_stops) for a in answers]
        self._log_request(url, cache_keys, started, generate, **extra)
        answers = [LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER if a is None else a for a in answers]
        if cache_keys:
            method = "generate_until" if generate else "loglikelihood"
            for answer, key in zip(answers, cache_keys, strict=False):
                # Rolling-perplexity windows have no cache key (None); CachingLM
                # caches the whole rolling request itself, so skipping is safe.
                if key is not None:
                    self.cache_hook.add_partial(method, key, answer)
        return answers

    async def _post(self, session, url: str, payload: dict) -> dict:
        async with session.post(url, json=payload, headers=self.header) as response:
            if not response.ok:
                log.warning("request to %s failed (%s): %s", url, response.status, (await response.text())[:300])
            response.raise_for_status()
            return await response.json()

    def _log_request(self, url: str, cache_keys: list | None, started: float, generate: bool,
                     error: str | None = None, **extra: Any) -> None:
        if not self._request_log:
            return
        contexts = [k[0] for k in cache_keys or [] if isinstance(k, (tuple, list)) and prompt_text(k[0])]
        record = {
            "key": request_key(contexts[0]) if contexts else None,
            "kind": "generate" if generate else "loglikelihood",
            "replica": url,
            "latency_s": round(time.perf_counter() - started, 4),
            "error": error,
            **extra,
        }
        with _LOG_LOCK, open(self._request_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


@register_model("evalkit-completions")
class EvalkitCompletions(_ReplicaMixin, LocalCompletionsAPI):
    """``/v1/completions`` on one or more replicas (serves LL, PPL and GEN)."""

    def __init__(self, base_urls: list[str], max_concurrent_per_replica: int = 1,
                 request_log: str | None = None, chat_template_args: dict | None = None,
                 thinking: bool = False, think_end_token: str = "</think>", **kwargs: Any) -> None:
        base_url, concurrent = self._setup_replicas(base_urls, "/completions",
                                                    max_concurrent_per_replica, request_log)
        self._chat_template_args = dict(chat_template_args or {})
        self._thinking, self._think_end_token = thinking, think_end_token
        super().__init__(base_url=base_url, num_concurrent=concurrent, **kwargs)

    def generate_until(self, requests: list, disable_tqdm: bool = False) -> list[str]:
        """lm-eval's generation, after checking every answer budget fits the context window
        (see ``_check_answer_budget``).

        Also refuses a task that is DESIGNED to sample (``do_sample: true``, e.g.
        humaneval_64 / self-consistency: several answers per problem) when the profile
        forces temperature 0: every answer would be identical and the score meaningless.
        """
        for request in requests:
            gen_kwargs = request.args[1] if len(request.args) > 1 else {}
            if gen_kwargs.get("do_sample") and float(gen_kwargs.get("temperature", 0) or 0) == 0:
                raise ValueError(
                    "this task samples several answers (do_sample: true) but the model profile forces "
                    "temperature 0, so all answers would be identical. Use a profile whose gen_kwargs do not "
                    "set temperature/top_p/top_k for this task (the task's own sampling settings then apply)."
                )
        self._check_answer_budget(requests)
        return super().generate_until(requests, disable_tqdm=disable_tqdm)

    def _prompt_tokens(self, context: Any) -> int:
        """Exact: the completions endpoint gets the rendered prompt as token ids from this tokenizer."""
        if isinstance(context, str) and self.tokenizer_backend == "huggingface":
            return len(self.tok_encode(context))
        return super()._prompt_tokens(context)

    def apply_chat_template(self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True) -> Any:
        """lm-eval's rendering plus the profile's chat_template_args (e.g. enable_thinking=False)."""
        if self.tokenizer_backend == "huggingface" and self.tokenized_requests:
            return self.tokenizer.apply_chat_template(
                chat_history, tokenize=False, add_generation_prompt=add_generation_prompt,
                continue_final_message=not add_generation_prompt, **self._chat_template_args,
            )
        return super().apply_chat_template(chat_history, add_generation_prompt)


@register_model("evalkit-chat")
class EvalkitChat(_ReplicaMixin, LocalChatCompletion):
    """``/v1/chat/completions`` on one or more replicas (serves GEN only)."""

    def __init__(self, base_urls: list[str], max_concurrent_per_replica: int = 1,
                 request_log: str | None = None, chat_template_args: dict | None = None,
                 thinking: bool = False, think_end_token: str = "</think>", **kwargs: Any) -> None:
        base_url, concurrent = self._setup_replicas(base_urls, "/chat/completions",
                                                    max_concurrent_per_replica, request_log)
        self._chat_template_args = dict(chat_template_args or {})
        self._thinking, self._think_end_token = thinking, think_end_token
        super().__init__(base_url=base_url, num_concurrent=concurrent, **kwargs)

    def generate_until(self, requests: list, disable_tqdm: bool = False) -> list[str]:
        """lm-eval's generation, after checking every answer budget fits (upper-bound prompt sizes:
        the server renders and tokenizes chat prompts)."""
        self._check_answer_budget(requests)
        return super().generate_until(requests, disable_tqdm=disable_tqdm)
