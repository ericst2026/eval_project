"""Build the offline bundle: a folder with every needed file plus a checksum manifest.

Output folder::

    <out>/
        main.py, src/, configs/, data/, wheels/, ...   (see contents.py)
        BUNDLE_MANIFEST.json   versions, file count, size, sha256 of every file
        SHA256SUMS.txt         the same checksums in `sha256sum -c` format
        BUNDLE_README.html     how to install and verify on the offline machine

User guide: doc/user-guide/installation.html.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path

from evalkit import __version__, paths
from evalkit.bundle.contents import bundle_files
from evalkit.errors import EvalkitError
from evalkit.runner.job import now_iso, versions

log = logging.getLogger(__name__)
MANIFEST = "BUNDLE_MANIFEST.json"
CHECKSUMS = "SHA256SUMS.txt"
README = "BUNDLE_README.html"
CHUNK = 1024 * 1024


def build_bundle(out_dir: Path) -> Path:
    """Copy the bundle contents to ``out_dir`` and write the manifest.

    Args:
        out_dir: A new or empty folder OUTSIDE the project.

    Returns:
        The manifest path.

    Raises:
        EvalkitError: If the folder is unsuitable or an input is missing.
    """
    out_dir = out_dir.resolve()
    _check_target(out_dir)
    try:
        files = bundle_files(paths.PROJECT_ROOT)
    except FileNotFoundError as exc:
        hint = " (build the docs first: python main.py dev docs)" if str(exc) == "doc" else ""
        raise EvalkitError(f"bundle input '{exc}' is missing{hint}") from exc

    entries = {}
    total = 0
    for i, relative in enumerate(files, 1):
        digest, size = _copy_and_hash(paths.PROJECT_ROOT / relative, out_dir / relative)
        entries[relative.as_posix()] = {"size": size, "sha256": digest}
        total += size
        if i % 2000 == 0:
            log.info("copied %d / %d files (%.1f GB)", i, len(files), total / 1e9)

    manifest = {
        "created_at": now_iso(),
        "evalkit": __version__,
        "versions": versions(),
        "python_required": "3.12",
        "platforms": ["win_amd64", "manylinux_x86_64"],
        "git_history": False,
        "file_count": len(entries),
        "total_bytes": total,
        "files": entries,
    }
    manifest_path = out_dir / MANIFEST
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    with open(out_dir / CHECKSUMS, "w", encoding="utf-8", newline="\n") as f:
        for name, entry in entries.items():
            f.write(f"{entry['sha256']}  {name}\n")
    shutil.copy2(paths.DOC_DIR / "user-guide" / "installation.html", out_dir / README)
    log.info("bundle written: %d files, %.2f GB", len(entries), total / 1e9)
    return manifest_path


def _check_target(out_dir: Path) -> None:
    if out_dir == paths.PROJECT_ROOT or paths.PROJECT_ROOT in out_dir.parents:
        raise EvalkitError("the bundle folder must be OUTSIDE the project folder")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise EvalkitError(f"{out_dir} is not empty; choose a new folder")
    out_dir.mkdir(parents=True, exist_ok=True)


def _copy_and_hash(source: Path, target: Path) -> tuple[str, int]:
    """Copy one file and compute its SHA-256 in the same pass."""
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with open(source, "rb") as src, open(target, "wb") as dst:
        while chunk := src.read(CHUNK):
            digest.update(chunk)
            dst.write(chunk)
            size += len(chunk)
    shutil.copystat(source, target)
    return digest.hexdigest(), size
