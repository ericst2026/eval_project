"""The one exception hierarchy used by every evalkit module.

Every error raised on purpose by evalkit is a subclass of :class:`EvalkitError`.
Messages should say what went wrong AND what the user can do about it, e.g.
"no model profile 'qwen'. Available: mock, vllm-example. Add configs/models/qwen.yaml".

The CLI catches ``EvalkitError`` and prints only the message (no traceback),
so unexpected bugs (any other exception) still show a full traceback.
"""

from __future__ import annotations


class EvalkitError(Exception):
    """Base class for all expected, user-facing evalkit errors."""


class ConfigError(EvalkitError):
    """A YAML config (model profile, suite, dataset registry) is missing or invalid."""


class DataNotFoundError(EvalkitError):
    """A dataset, config or split is not available in the local data/ folder."""


class CapabilityError(EvalkitError):
    """A task needs a request type the chosen model backend cannot serve."""


class BackendError(EvalkitError):
    """A model server is unreachable or returned an unusable response."""


class RunError(EvalkitError):
    """An evaluation job cannot be started, resumed or completed."""


class StorageError(EvalkitError):
    """Results cannot be written to or read from the storage backend."""


class ReportError(EvalkitError):
    """A report cannot be built from the stored results."""
