"""Storage backends and their registry.

To add a backend (e.g. MongoDB): subclass :class:`StorageBackend`, then add it
to ``STORAGE_BACKENDS``. Guide: doc/development/extending/storage.html.
"""

from __future__ import annotations

from collections.abc import Callable

from evalkit.errors import ConfigError
from evalkit.storage.base import StorageBackend
from evalkit.storage.files import FileStorage

STORAGE_BACKENDS: dict[str, Callable[[], StorageBackend]] = {
    "files": FileStorage,
}


def get_storage(name: str = "files") -> StorageBackend:
    """Create the storage backend called ``name``.

    Raises:
        ConfigError: If no such backend is registered.
    """
    if name not in STORAGE_BACKENDS:
        raise ConfigError(f"unknown storage '{name}'. Available: {', '.join(sorted(STORAGE_BACKENDS))}")
    return STORAGE_BACKENDS[name]()


__all__ = ["STORAGE_BACKENDS", "FileStorage", "StorageBackend", "get_storage"]
