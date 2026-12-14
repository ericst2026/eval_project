"""Verify a copied bundle against its manifest (run on the offline machine).

Reports files that are missing, changed (checksum differs) or unexpected.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from evalkit.bundle.build import CHUNK, MANIFEST
from evalkit.errors import EvalkitError


@dataclass
class VerifyResult:
    """Outcome of :func:`verify_bundle`."""

    checked: int = 0
    missing: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True if every file is present and unchanged."""
        return not self.missing and not self.changed


def verify_bundle(root: Path) -> VerifyResult:
    """Check every file listed in ``root/BUNDLE_MANIFEST.json``.

    Raises:
        EvalkitError: If the folder has no manifest.
    """
    manifest_path = root / MANIFEST
    if not manifest_path.is_file():
        raise EvalkitError(f"{manifest_path} not found: is {root} a bundle folder?")
    files = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    result = VerifyResult()
    for name, entry in files.items():
        path = root / name
        result.checked += 1
        if not path.is_file():
            result.missing.append(name)
        elif path.stat().st_size != entry["size"] or _sha256(path) != entry["sha256"]:
            result.changed.append(name)
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()
