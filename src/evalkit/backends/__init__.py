"""Model backend plugins and their registry.

To add a backend: write a :class:`BackendPlugin` subclass in this package and
add one line to ``BACKENDS`` below. Guide: doc/development/extending/backends.html.
"""

from __future__ import annotations

from evalkit.backends.base import ALL_REQUEST_TYPES, EXEC, GEN, LL, PPL, BackendPlugin
from evalkit.backends.dummy import DummyBackend
from evalkit.backends.hf import HFBackend
from evalkit.backends.vllm import VLLMBackend
from evalkit.errors import ConfigError

BACKENDS: dict[str, BackendPlugin] = {
    plugin.name: plugin for plugin in (VLLMBackend(), HFBackend(), DummyBackend())
}


def get_backend(name: str) -> BackendPlugin:
    """Return the backend plugin called ``name``.

    Raises:
        ConfigError: If no such backend is registered.
    """
    if name not in BACKENDS:
        raise ConfigError(
            f"unknown backend '{name}'. Available: {', '.join(sorted(BACKENDS))}. "
            "Register new backends in src/evalkit/backends/__init__.py."
        )
    return BACKENDS[name]


def register_lm_eval_models() -> None:
    """Import our lm-eval model classes so lm-eval's registry knows them."""
    import evalkit.backends.lm_models  # noqa: F401 - import registers the models


__all__ = ["ALL_REQUEST_TYPES", "BACKENDS", "EXEC", "GEN", "LL", "PPL", "BackendPlugin", "get_backend",
           "register_lm_eval_models"]
