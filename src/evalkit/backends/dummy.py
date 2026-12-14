"""Backend plugin for lm-eval's built-in ``dummy`` model (random answers).

Useful to test task loading, subsets and storage without any server. Scores
are meaningless.
"""

from __future__ import annotations

from typing import Any

from evalkit.backends.base import ALL_REQUEST_TYPES, BackendPlugin
from evalkit.config import ModelProfile


class DummyBackend(BackendPlugin):
    """lm-eval's random ``dummy`` model."""

    name = "dummy"

    def capabilities(self, profile: ModelProfile) -> frozenset[str]:
        return ALL_REQUEST_TYPES

    def lm_eval_model(self, profile: ModelProfile, request_log: str | None) -> tuple[str, dict[str, Any]]:
        return "dummy", {}
