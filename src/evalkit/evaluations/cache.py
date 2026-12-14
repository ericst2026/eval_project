"""Append-only JSONL cache so interrupted custom evaluations resume.

Every generated answer and every judgment is appended as soon as it exists.
On resume the stored value is reused, so nothing is generated twice and
sampled answers (temperature > 0) stay the same.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any


class JsonlCache:
    """``key -> value`` store backed by one JSONL file; thread-safe."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._data[entry["key"]] = entry["value"]

    def get(self, key: str) -> Any | None:
        """The cached value or None."""
        return self._data.get(key)

    def put(self, key: str, value: Any) -> Any:
        """Store and persist a value; returns it."""
        with self._lock:
            self._data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")
        return value
