"""Reference backend plugin: models served by vLLM's OpenAI-compatible API.

* ``endpoint: completions`` -> ``/v1/completions``. Serves everything,
  because vLLM returns prompt-token logprobs (``echo`` + ``logprobs``),
  which log-likelihood (LL) and perplexity (PPL) tasks need.
* ``endpoint: chat`` -> ``/v1/chat/completions``. Generation only (chat
  endpoints never return prompt logprobs).

Any server with the same API (e.g. the evalkit mock server) works too.
"""

from __future__ import annotations

import os
from typing import Any

import requests

from evalkit.backends.base import EXEC, GEN, LL, PPL, BackendPlugin
from evalkit.config import ModelProfile
from evalkit.errors import BackendError, ConfigError


class VLLMBackend(BackendPlugin):
    """vLLM (or compatible) server reached over HTTP."""

    name = "vllm"
    serves_chat_api = True

    def capabilities(self, profile: ModelProfile) -> frozenset[str]:
        if profile.endpoint == "chat" or profile.thinking:
            # thinking mode: scoring answer options after an open <think> is meaningless
            return frozenset({GEN, EXEC})
        return frozenset({LL, PPL, GEN, EXEC})

    def lm_eval_model(self, profile: ModelProfile, request_log: str | None) -> tuple[str, dict[str, Any]]:
        if not profile.base_urls:
            raise ConfigError(f"model profile '{profile.name}': base_urls is empty")
        if not profile.served_model_name:
            raise ConfigError(f"model profile '{profile.name}': served_model_name is required for vLLM")
        args: dict[str, Any] = {
            "model": profile.served_model_name,
            "base_urls": profile.base_urls,
            "max_concurrent_per_replica": profile.max_concurrent_per_replica,
            "request_log": request_log,
            "max_retries": profile.retry.max_retries,
            "timeout": profile.timeout_s,
            "max_length": profile.max_length,
            "max_gen_toks": profile.max_gen_toks,
            "batch_size": 1,  # one prompt per request -> per-sample latency
            "chat_template_args": profile.chat_template_args,
            "thinking": bool(profile.thinking),
            "think_end_token": profile.think_end_token,
        }
        if profile.api_key_env:
            # The key itself only lives in the environment, never in files or manifests.
            args["header"] = {"Authorization": f"Bearer {os.environ.get(profile.api_key_env, '')}"}
        if profile.endpoint == "completions":
            if not profile.tokenizer:
                raise ConfigError(
                    f"model profile '{profile.name}': endpoint 'completions' needs the model's tokenizer "
                    "(log-likelihood requests are sent as token ids), and none was found in data/tokenizers/ "
                    f"for '{profile.served_model_name}'. Set `tokenizer:` to a local folder, or download it on "
                    "a machine with internet: python main.py dev tokenizers --repo <org>/<model>."
                )
            args.update(tokenizer_backend="huggingface", tokenizer=profile.tokenizer, tokenized_requests=True)
            return "evalkit-completions", args
        args.update(tokenizer_backend=None, tokenized_requests=False)
        if profile.max_images:
            args["max_images"] = profile.max_images  # lm-eval sends up to this many images per question
        return "evalkit-chat", args

    def preflight(self, profile: ModelProfile) -> None:
        from evalkit.thinking import verify_template

        verify_template(profile)  # the chat template must produce the profile's thinking mode
        if profile.api_key_env and profile.api_key_env not in os.environ:
            raise BackendError(f"environment variable {profile.api_key_env} (api_key_env) is not set")
        for base in profile.base_urls:
            url = base.rstrip("/") + "/models"
            try:
                requests.get(url, timeout=10).raise_for_status()
            except requests.RequestException as exc:
                raise BackendError(
                    f"cannot reach the model server at {url} ({exc}). Is vLLM running and the URL "
                    f"in {profile.source} correct?"
                ) from exc
