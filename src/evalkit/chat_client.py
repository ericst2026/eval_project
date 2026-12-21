"""Minimal chat client for OpenAI-compatible servers (vLLM), used by custom evaluations.

lm-eval tasks talk to models through lm-eval's own model classes. Custom
evaluations (MT-Bench) and judges need plain multi-turn chat, so this client
sends ``POST <base_url>/chat/completions`` using the same model profile
settings: replicas (round robin), max concurrency, timeout, retries, API key.
"""

from __future__ import annotations

import itertools
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TypeVar

import requests

from evalkit.config import ModelProfile
from evalkit.errors import BackendError, CapabilityError

log = logging.getLogger(__name__)
T = TypeVar("T")
R = TypeVar("R")


@dataclass
class ChatResult:
    """One chat completion."""

    text: str
    latency_s: float
    finish_reason: str | None


class ChatClient:
    """Chat with one model profile's server(s)."""

    def __init__(self, profile: ModelProfile) -> None:
        """Args:
            profile: A profile with ``backend: vllm`` and ``base_urls``.

        Raises:
            CapabilityError: If the profile cannot be reached over HTTP.
        """
        if profile.backend != "vllm" or not profile.base_urls:
            raise CapabilityError(f"model '{profile.name}' (backend {profile.backend}) cannot be used for chat "
                                  "evaluations; they need a vllm profile with base_urls")
        self.profile = profile
        self._urls = itertools.cycle([u.rstrip("/") + "/chat/completions" for u in profile.base_urls])
        self._lock = threading.Lock()
        self.max_workers = profile.max_concurrent_per_replica * len(profile.base_urls)

    def chat(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> ChatResult:
        """Send one conversation; retries per the profile's retry policy.

        Raises:
            BackendError: When all attempts fail.
        """
        if self.profile.system_instruction and messages[0]["role"] != "system":
            messages = [{"role": "system", "content": self.profile.system_instruction}, *messages]
        # Decoding of custom evaluations and judges: temperature and max_tokens come from the
        # evaluation's protocol (its caller), NOT from the profile's gen_kwargs, task_gen_kwargs
        # or the suite's gen_kwargs. Other sampling keys are not sent (server defaults).
        payload = {"model": self.profile.served_model_name, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        if self.profile.chat_template_args:
            payload["chat_template_kwargs"] = dict(self.profile.chat_template_args)
        payload.update(self.profile.chat_extra_body)  # last: it can override anything above
        last_error = ""
        for attempt in range(1, self.profile.retry.max_retries + 1):
            with self._lock:
                url = next(self._urls)
            started = time.perf_counter()
            try:
                response = requests.post(url, json=payload, headers=self._headers(), timeout=self.profile.timeout_s)
                response.raise_for_status()
                choice = response.json()["choices"][0]
                return ChatResult(choice["message"].get("content") or "", time.perf_counter() - started,
                                  choice.get("finish_reason"))
            except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"[:300]
                log.warning("chat request to %s failed (attempt %d): %s", url, attempt, last_error)
                time.sleep(min(10, 2 ** attempt))
        raise BackendError(f"model '{self.profile.name}' did not answer after {self.profile.retry.max_retries} "
                           f"attempts: {last_error}")

    def map(self, function: Callable[[T], R], items: Iterable[T]) -> list[R]:
        """Apply ``function`` to items in parallel, up to the profile's concurrency."""
        with ThreadPoolExecutor(max_workers=max(1, self.max_workers)) as pool:
            return list(pool.map(function, items))

    def _headers(self) -> dict[str, Any]:
        key = os.environ.get(self.profile.api_key_env, "") if self.profile.api_key_env else ""
        return {"Authorization": f"Bearer {key}"} if key else {}
