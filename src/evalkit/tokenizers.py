"""Local tokenizers: find them by model name (offline) and download them (online).

Log-likelihood requests are sent to vLLM as token ids, so evalkit needs the
served model's tokenizer files locally (no weights). They live in
``data/tokenizers/<org>/<repo>/``, mirroring the Hugging Face repo id, e.g.
``data/tokenizers/Qwen/Qwen3-8B/``.

If a model profile has no ``tokenizer``, it is looked up from
``served_model_name`` (see :func:`find_tokenizer`):

1. the exact repo id, e.g. ``Qwen/Qwen3-8B``;
2. the same without a quantization suffix (``-FP8``, ``-AWQ``,
   ``-GPTQ-Int4``, ...): quantized releases use their base model's tokenizer;
3. both again matching only the repo name, ignoring case, so a server started
   with ``--served-model-name qwen3-8b`` is still found.

``python main.py dev tokenizers`` downloads the Qwen (>= 3) tokenizers and
writes ``data/tokenizers/INDEX.json`` (repo, revision, license, files).
User guide: doc/user-guide/model-profiles.html#tokenizer.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from evalkit import paths

INDEX_FILE = "INDEX.json"
# Everything AutoTokenizer and chat templates need; config.json for the
# model type and context length. Never weights.
TOKENIZER_FILES = [
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
    "added_tokens.json", "chat_template.jinja", "chat_template.json", "generation_config.json",
    "config.json", "LICENSE",
]
QUANT_SUFFIX = re.compile(r"-(FP8|AWQ|GPTQ-Int\d+|Int\d+|GGUF|MLX-[\w]+|bnb-\dbit)$", re.IGNORECASE)

# Qwen repos worth serving with vLLM for evaluation: version 3 and later
# chat / base / coder / vision-language models. Not: quantized copies (same
# tokenizer as their base), embedding, reranker, speech, omni and guard models.
QWEN_VERSION = re.compile(r"^Qwen/Qwen(\d+(?:\.\d+)?)-")
QWEN_PIPELINES = {"text-generation", "image-text-to-text"}
QWEN_SKIP = re.compile(r"Embedding|Reranker|ASR|TTS|Omni|Guard|ForcedAligner|SafeRL", re.IGNORECASE)


def strip_quantization(name: str) -> str:
    """``Qwen/Qwen3-8B-FP8`` -> ``Qwen/Qwen3-8B`` (unchanged if no suffix)."""
    return QUANT_SUFFIX.sub("", name)


def find_tokenizer(model_name: str, root: Path | None = None) -> Path | None:
    """The local tokenizer folder for a served model name, or None."""
    root = root or paths.TOKENIZERS_DIR
    if not model_name or not root.is_dir():
        return None
    by_id, by_repo = _local_tokenizers(root)
    for name in (model_name, strip_quantization(model_name)):
        if name.lower() in by_id:
            return by_id[name.lower()]
    for name in (model_name, strip_quantization(model_name)):
        repo = name.rsplit("/", 1)[-1].lower()
        if repo in by_repo:
            return by_repo[repo]
    return None


def _local_tokenizers(root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """Folders holding a tokenizer, keyed by lower-case ``org/repo`` and by ``repo``."""
    by_id: dict[str, Path] = {}
    by_repo: dict[str, Path] = {}
    for config in sorted(root.rglob("tokenizer_config.json")):
        folder = config.parent
        rel = folder.relative_to(root).as_posix().lower()
        by_id[rel] = folder
        by_repo.setdefault(folder.name.lower(), folder)
    return by_id, by_repo


# ----------------------------------------------------------------- download

def qwen_repos(api: Any) -> list[str]:
    """Qwen >= 3 language models (base repos only) published on the Hub."""
    repos = []
    for model in api.list_models(author="Qwen", limit=5000):
        match = QWEN_VERSION.match(model.id)
        if not match or float(match.group(1)) < 3:
            continue
        if model.pipeline_tag not in QWEN_PIPELINES or QWEN_SKIP.search(model.id):
            continue
        if strip_quantization(model.id) != model.id:
            continue
        repos.append(model.id)
    return sorted(repos)


def download_tokenizers(repos: list[str] | None = None, root: Path | None = None) -> Path:
    """Download tokenizer files (no weights) and update ``INDEX.json``.

    Needs internet; run on the development machine (``dev tokenizers``).
    Quantized repos whose base is not in the list are downloaded under their own name.
    """
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    root = root or paths.TOKENIZERS_DIR
    repos = repos or qwen_repos(api)
    index_path = root / INDEX_FILE
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    for repo in repos:
        info = api.model_info(repo)
        target = root / repo
        snapshot_download(repo, revision=info.sha, local_dir=target, allow_patterns=TOKENIZER_FILES)
        _remove_download_metadata(target)
        card = info.card_data.to_dict() if info.card_data else {}
        index[repo] = {
            "revision": info.sha,
            "license": card.get("license", "unknown"),
            "files": sorted(p.name for p in target.iterdir() if p.is_file()),
            "downloaded": date.today().isoformat(),
        }
        print(f"  {repo}: {len(index[repo]['files'])} files")
    index_path.write_text(json.dumps(dict(sorted(index.items())), indent=2) + "\n", encoding="utf-8")
    return index_path


def _remove_download_metadata(folder: Path) -> None:
    """snapshot_download leaves a .cache/ folder next to the files; not needed offline."""
    import shutil

    shutil.rmtree(folder / ".cache", ignore_errors=True)
