"""Base interface for model backends (an R8 extension point).

A backend plugin turns a :class:`~evalkit.config.ModelProfile` into the
lm-eval model type + ``model_args`` that ``lm_eval.simple_evaluate`` needs, and
declares which request types it can serve (the capability matrix).

How to add a backend: doc/development/extending/backends.html.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from evalkit.config import ModelProfile

# Request types (see doc/user-guide/concepts.html#request-types)
LL, PPL, GEN, EXEC = "LL", "PPL", "GEN", "EXEC"
ALL_REQUEST_TYPES = frozenset({LL, PPL, GEN, EXEC})


class BackendPlugin(ABC):
    """One way of reaching a model (e.g. a vLLM server)."""

    #: Name used in model profiles (``backend: <name>``).
    name: str = ""
    #: True if the model is reached over an OpenAI-style chat API. Custom
    #: evaluations (MT-Bench, SimpleQA) and judges talk to the model that way.
    serves_chat_api: bool = False

    @abstractmethod
    def capabilities(self, profile: ModelProfile) -> frozenset[str]:
        """Request types this backend can serve for ``profile``.

        Args:
            profile: The model profile (e.g. its endpoint type matters).

        Returns:
            A subset of ``{"LL", "PPL", "GEN", "EXEC"}``.
        """

    @abstractmethod
    def lm_eval_model(self, profile: ModelProfile, request_log: str | None) -> tuple[str, dict[str, Any]]:
        """lm-eval model type and constructor arguments for ``profile``.

        Args:
            profile: The model profile.
            request_log: JSONL file where per-request latency may be appended.

        Returns:
            ``(model_type, model_args)`` for ``lm_eval.api.registry.get_model``.
        """

    def preflight(self, profile: ModelProfile) -> None:  # noqa: B027 - optional hook
        """Optional check before a job starts (e.g. is the server reachable?).

        Raise :class:`evalkit.errors.BackendError` with an actionable message
        if the backend cannot be used. The default does nothing.
        """
