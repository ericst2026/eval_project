"""Serve lm-eval datasets from the local `data/` folder instead of the HF Hub.

lm-eval loads data with ``datasets.load_dataset(path=<org/repo>, name=<config>)``.
The downloaded repos under ``data/hf`` are raw file snapshots without the
README metadata that maps config names to files, so ``load_dataset`` cannot
resolve ``name`` on its own. This module does that mapping from folder and
file names and calls the packaged builders (parquet/json/csv/arrow) directly.

Use :func:`install` once before lm-eval builds tasks. It wraps
``datasets.load_dataset`` and leaves the harness source untouched, so the
vendored lm-eval can be upgraded without merging patches.
"""

from __future__ import annotations

import functools
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evalkit import paths
from evalkit.errors import DataNotFoundError

log = logging.getLogger(__name__)

SPLIT_WORDS = ("train", "test", "validation", "dev", "val", "prompt")
BUILDER_BY_EXT = {
    ".parquet": "parquet",
    ".jsonl": "json",
    ".json": "json",
    ".csv": "csv",
    ".tsv": "csv",
    ".arrow": "arrow",
}
# "test-00000-of-00001", "history-00000-of-00001-7418d1a0b8c4a615"
_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}(-[0-9a-f]+)?$")

# Hand-written mappings for repos whose layout the generic rules get wrong.
# Key: (repo_id, config name or None). Value: {split: [paths relative to repo]}.
OVERRIDES: dict[tuple[str, str | None], dict[str, list[str]]] = {
    ("oskarvanderwal/winogender", "all"): {"test": ["test.tsv"]},
    ("oskarvanderwal/winogender", "gotcha"): {"test": ["gotcha.tsv"]},
}

# Per-repo split renames applied after inference ({inferred name: real HF split}).
# The HF README metadata that defines these names was not part of the download.
SPLIT_RENAMES: dict[str, dict[str, str]] = {
    "oskarvanderwal/bbq": {"train": "test"},
    "fxmarty/mmlu-redux-2.0-ok": {"train": "test"},  # data-*.arrow per subject
    "edinburgh-dawg/mmlu-redux-2.0": {"train": "test"},  # same layout, all 5,700 questions
    "edinburgh-dawg/mmlu-redux": {"train": "test"},  # version 1.0: 30 subjects, 3,000 questions
    "m-a-p/SuperGPQA": {"SuperGPQA-all": "train"},  # one JSONL file (HF split: train)
    "epfl-dlab/JSONSchemaBench": {"val": "valid"},
    "google/IFEval": {"ifeval_input_data": "train"},
    "wis-k/instruction-following-eval": {"input_data": "train"},
    "gneubig/aime-1983-2024": {"AIME_Dataset_1983_2024": "train"},
    "Maxwell-Jia/AIME_2024": {"aime_2024_problems": "train"},
    "baber/paul_graham_essays": {"essays": "train"},  # RULER haystack text
    "TAUR-Lab/MuSR": {"murder_mystery": "murder_mysteries"},
}


class LocalDatasetError(DataNotFoundError):
    """The dataset (or the requested config) is not available locally."""


@dataclass
class Resolved:
    repo_id: str
    name: str | None
    root: Path
    builder: str
    data_files: dict[str, list[str]] = field(default_factory=dict)
    builder_kwargs: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #
def search_roots() -> list[Path]:
    return [paths.CONVERTED_DATA_DIR, paths.HF_DATA_DIR]


@functools.lru_cache(maxsize=1)
def registry_folders() -> dict[str, Path]:
    """Dataset names from configs/datasets.yaml whose ``path`` is a folder.

    This is what lets a task YAML say ``dataset_path: my_dataset`` for data
    under ``data/custom/`` (requirement R5). Read once per process.
    """
    import yaml

    registry_file = paths.CONFIGS_DIR / "datasets.yaml"
    if not registry_file.is_file():
        return {}
    entries = (yaml.safe_load(registry_file.read_text(encoding="utf-8")) or {}).get("datasets", {})
    folders = {}
    for name, entry in entries.items():
        folder = paths.PROJECT_ROOT / str(entry.get("path", ""))
        if entry.get("path") and folder.is_dir():
            folders[name] = folder
    return folders


def local_repo_dir(repo_id: str) -> Path | None:
    """Local folder for a dataset id: a registry name, or ``org/repo`` (converted copies win)."""
    if "/" in repo_id:
        for root in search_roots():
            candidate = root / repo_id
            if candidate.is_dir():
                return candidate
    return registry_folders().get(repo_id)


def _data_files_under(folder: Path) -> list[Path]:
    files = sorted(
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in BUILDER_BY_EXT
        and ".cache" not in p.parts
        and p.name not in SAVE_TO_DISK_METADATA
    )
    # A folder written by Dataset.save_to_disk (dataset_info.json + .arrow) is the typed
    # copy: other files next to it (edinburgh-dawg/mmlu-redux has a test.csv) are exports
    # that lose types (the CSV stores the answer options as ONE string, "['a', 'b', ...]").
    saved = {p.parent for p in files if p.suffix.lower() == ".arrow" and (p.parent / "dataset_info.json").is_file()}
    return [p for p in files if p.parent not in saved or p.suffix.lower() == ".arrow"]


# Metadata that Dataset.save_to_disk writes next to its .arrow files: not data.
SAVE_TO_DISK_METADATA = {"dataset_info.json", "state.json"}


def _stem(p: Path) -> str:
    return _SHARD_RE.sub("", p.stem)


def _split_from_stem(stem: str, parent: str) -> str:
    """Infer the split from a shard-stripped file stem."""
    if stem in SPLIT_WORDS:
        return stem
    for word in SPLIT_WORDS:
        for sep in ("-", "_", "."):
            if stem.endswith(sep + word):
                return word
    if parent in SPLIT_WORDS:
        return parent  # e.g. default/test/default.parquet, de/test/de.parquet
    if stem in ("data", "default"):
        return "train"
    return stem  # split named after the file (e.g. babilong 'qa1')


def _group_by_split(files: list[Path], name_prefix: str | None = None) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for f in files:
        stem = _stem(f)
        if name_prefix and stem != name_prefix:
            remainder = stem[len(name_prefix) + 1 :]
            split = _split_from_stem(remainder, f.parent.name) if remainder else "train"
        elif name_prefix:
            split = "train"  # file is exactly the config name -> HF default split
        else:
            split = _split_from_stem(stem, f.parent.name)
        groups.setdefault(split, []).append(str(f))
    return groups


def resolve(repo_id: str, name: str | None = None, data_files: Any = None) -> Resolved:
    """Map (repo, config) to concrete local files grouped by split."""
    root = local_repo_dir(repo_id)
    if root is None:
        raise LocalDatasetError(f"{repo_id}: not downloaded")

    if name == "default" and not (root / "default").is_dir():
        name = None

    groups: dict[str, list[str]] | None = None
    if (repo_id, name) in OVERRIDES:
        groups = {s: [str(root / f) for f in fs] for s, fs in OVERRIDES[(repo_id, name)].items()}
    elif data_files is not None:
        groups = _resolve_task_data_files(root, data_files)
    elif name:
        for folder in (root / name, root / "data" / name):
            if folder.is_dir():
                groups = _group_by_split(_data_files_under(folder))
                break
        else:
            # e.g. config 'Math' -> data/math-test.csv (case differs)
            pattern = re.compile(re.escape(name) + r"([-_.]|$)", re.IGNORECASE)
            matches = [f for f in _data_files_under(root) if pattern.match(_stem(f))]
            if matches:
                groups = _group_by_split(matches, name_prefix=name)
    else:
        groups = _group_by_split(_data_files_under(root))

    if not groups:
        raise LocalDatasetError(f"{repo_id}: config {name!r} not found under {root}")
    renames = SPLIT_RENAMES.get(repo_id, {})
    groups = {renames.get(s, s): fs for s, fs in groups.items()}

    exts = {Path(f).suffix.lower() for fs in groups.values() for f in fs}
    builders = {BUILDER_BY_EXT[e] for e in exts}
    if len(builders) != 1:
        raise LocalDatasetError(f"{repo_id}/{name}: mixed file types {sorted(exts)}")
    builder = builders.pop()
    kwargs: dict[str, Any] = {}
    if exts == {".tsv"}:
        kwargs["delimiter"] = "\t"
    return Resolved(repo_id, name, root, builder, groups, kwargs)


def _resolve_task_data_files(root: Path, data_files: Any) -> dict[str, list[str]]:
    """Rewrite a task's own ``data_files`` (relative to the repo) to local paths."""
    if isinstance(data_files, str):
        data_files = {"train": [data_files]}
    elif isinstance(data_files, list):
        data_files = {"train": data_files}
    out: dict[str, list[str]] = {}
    for split, files in data_files.items():
        files = [files] if isinstance(files, str) else files
        local = []
        for f in files:
            hits = sorted(root.glob(f)) or sorted(root.rglob(Path(f).name))
            if not hits:
                raise LocalDatasetError(f"{root.name}: data file {f!r} not found")
            local.extend(str(h) for h in hits)
        out[split] = local
    return out


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
_original_load_dataset = None


def load_local(path: str, name: str | None = None, **kwargs: Any):
    """``datasets.load_dataset`` replacement for repo ids that exist locally."""
    import datasets

    loader = _original_load_dataset or datasets.load_dataset
    split = kwargs.pop("split", None)
    data_files = kwargs.pop("data_files", None)
    for ignored in ("trust_remote_code", "data_dir", "revision", "verification_mode", "token"):
        kwargs.pop(ignored, None)
    res = resolve(path, name, data_files)
    if res.builder == "arrow" and all(
        (Path(fs[0]).parent / "dataset_info.json").exists() for fs in res.data_files.values()
    ):
        # Folders written by Dataset.save_to_disk
        dsets = {s: datasets.load_from_disk(str(Path(fs[0]).parent)) for s, fs in res.data_files.items()}
        dd = datasets.DatasetDict(dsets)
        return dd[split] if split else dd
    # Convert with the datasets library's own reader (identical rows and types),
    # but into a throw-away folder, and keep the result in memory: nothing is
    # cached on disk, the files in data/ are the only copy.
    kwargs.pop("cache_dir", None)
    kwargs.pop("keep_in_memory", None)
    scratch = Path(tempfile.mkdtemp(prefix="load-", dir=paths.process_scratch_dir()))
    try:
        return loader(res.builder, data_files=res.data_files, split=split, cache_dir=str(scratch),
                      keep_in_memory=True, **res.builder_kwargs, **kwargs)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _patched_load_dataset(path: str, name: str | None = None, *args: Any, **kwargs: Any):
    if not args and isinstance(path, str) and local_repo_dir(path) is not None:
        return load_local(path, name, **kwargs)
    return _original_load_dataset(path, name, *args, **kwargs)


_original_evaluate_load = None


def local_metric_dir(name: str) -> Path | None:
    """``data/raw/evaluate_metrics/<name>/`` if it holds ``<name>.py``."""
    if not isinstance(name, str) or "/" in name or "\\" in name:
        return None
    folder = paths.EVALUATE_METRICS_DIR / name
    return folder if (folder / f"{name}.py").is_file() else None


def _patched_evaluate_load(path: str, *args: Any, **kwargs: Any):
    folder = local_metric_dir(path)
    return _original_evaluate_load(str(folder) if folder else path, *args, **kwargs)


def install() -> None:
    """Redirect dataset and metric loading to local files. Safe to call twice."""
    global _original_load_dataset, _original_evaluate_load
    paths.apply_offline_env()
    from evalkit.compat import install_math_verify_fix

    install_math_verify_fix()  # before lm-eval task utils import math_verify (Windows scoring fix)
    import datasets

    if _original_load_dataset is not None:
        return
    _original_load_dataset = datasets.load_dataset
    functools.update_wrapper(_patched_load_dataset, _original_load_dataset)
    datasets.load_dataset = _patched_load_dataset

    # lm-eval calls evaluate.load("code_eval") etc.; offline that needs a cached
    # copy, so serve the metric scripts kept in data/raw/evaluate_metrics.
    import evaluate

    _original_evaluate_load = evaluate.load
    functools.update_wrapper(_patched_evaluate_load, _original_evaluate_load)
    evaluate.load = _patched_evaluate_load
    log.info("evalkit offline loader installed (roots: %s)", [str(r) for r in search_roots()])
