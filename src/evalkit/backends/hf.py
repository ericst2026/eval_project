"""Backend plugin ``hf``: a local model loaded in-process from ``.safetensors`` files.

No server needed: evalkit loads the weights with transformers (lm-eval's
``hf`` model, see ``hf_model.py``) on this machine's GPU, or on the CPU, which is
slow and only practical for small models.

What ``model_path`` may point to:

* a model folder: ``config.json`` + ``model.safetensors`` (or sharded
  ``model-0000x-of-0000y.safetensors`` + ``model.safetensors.index.json``),
  as written by ``save_pretrained``: loaded directly;
* a single ``.safetensors`` file (or a folder of them) without
  ``config.json``, e.g. a fine-tuning checkpoint: the architecture comes from
  the ``config.json`` in the tokenizer folder (``data/tokenizers/Qwen/...``
  ships one), and the file must contain exactly that model's weights.

Only safetensors are accepted (pickled ``.bin`` checkpoints can run code when loaded).
User guide: doc/user-guide/backends.html#hf-local-safetensors.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from evalkit import paths
from evalkit.backends.base import ALL_REQUEST_TYPES, EXEC, GEN, BackendPlugin
from evalkit.config import ModelProfile
from evalkit.errors import BackendError, ConfigError

log = logging.getLogger(__name__)

STANDARD_WEIGHTS = ("model.safetensors", "model.safetensors.index.json")


class HFBackend(BackendPlugin):
    """A local safetensors model run in-process with transformers."""

    name = "hf"

    def capabilities(self, profile: ModelProfile) -> frozenset[str]:
        if profile.thinking:
            return frozenset({GEN, EXEC})  # thinking mode: no answer-option scoring after an open <think>
        return ALL_REQUEST_TYPES  # in-process: full logits, so LL and PPL work too

    def preflight(self, profile: ModelProfile) -> None:
        try:
            import accelerate  # noqa: F401 - lm-eval's hf model imports it
            import torch
        except ImportError as exc:
            raise BackendError(
                f"backend 'hf' needs torch and accelerate ({exc}). Install your torch wheel, then "
                "`pip install --no-index --find-links wheels/common --no-deps -r requirements/hf-local.txt`."
            ) from exc
        if resolve_device(profile.device) == "cpu":
            log.warning("model '%s' runs on the CPU: fine for small models (< ~2B parameters), very slow "
                        "for large ones. Use a GPU machine or serve the model with vLLM.", profile.name)
        elif not torch.cuda.is_available():
            raise BackendError(f"model profile '{profile.name}': device '{profile.device}' requested, but "
                               "torch sees no CUDA GPU. Use `device: cpu` or a CUDA build of torch.")
        model_files(profile)  # raises a clear error if files are missing
        from evalkit.thinking import verify_template

        verify_template(profile)  # the chat template must produce the profile's thinking mode

    def lm_eval_model(self, profile: ModelProfile, request_log: str | None) -> tuple[str, dict[str, Any]]:
        import evalkit.backends.hf_model  # noqa: F401 - registers "evalkit-hf" with lm-eval

        files = model_files(profile)
        device = resolve_device(profile.device)
        args: dict[str, Any] = {
            "tokenizer": str(files.tokenizer),
            "device": device,
            "dtype": profile.dtype,
            "batch_size": profile.batch_size,
            "max_length": profile.max_length,
            "max_gen_toks": profile.max_gen_toks,
            "trust_remote_code": False,  # never run code shipped with a checkpoint
            "chat_template_args": profile.chat_template_args or None,
        }
        if profile.thinking:
            args["think_end_token"] = profile.think_end_token  # lm-eval keeps only the text after it
        if files.standard_folder:
            args["pretrained"] = str(files.folder)
        else:
            args["pretrained"] = load_from_weights(files, profile.dtype, device)
        return "evalkit-hf", args


class ModelFiles:
    """Where the config, weights and tokenizer of a local model are."""

    def __init__(self, folder: Path, weights: list[Path], config: Path, tokenizer: Path) -> None:
        self.folder, self.weights, self.config, self.tokenizer = folder, weights, config, tokenizer

    @property
    def standard_folder(self) -> bool:
        """True if transformers can load the folder as it is (save_pretrained layout)."""
        return (self.config.parent == self.folder
                and any((self.folder / name).is_file() for name in STANDARD_WEIGHTS)
                and set(self.weights) == set(self.folder.glob("*.safetensors")))


def model_files(profile: ModelProfile) -> ModelFiles:
    """Locate weights, config and tokenizer for an ``hf`` profile (clear errors if missing)."""
    if not profile.model_path:
        raise ConfigError(f"model profile '{profile.name}': backend 'hf' needs `model_path` "
                          "(a model folder or a .safetensors file)")
    path = Path(profile.model_path)
    path = path if path.is_absolute() else paths.PROJECT_ROOT / path
    if path.is_file():
        if path.suffix != ".safetensors":
            raise ConfigError(f"{path}: only .safetensors weights are supported (pickled .bin/.pt files "
                              "can execute code when loaded; convert them to safetensors first)")
        folder, weights = path.parent, [path]
    elif path.is_dir():
        folder, weights = path, sorted(path.glob("*.safetensors"))
        if not weights:
            raise ConfigError(f"{path}: no .safetensors files in this folder")
    else:
        raise ConfigError(f"model profile '{profile.name}': model_path '{path}' does not exist")

    tokenizer = Path(profile.tokenizer) if profile.tokenizer else None
    if tokenizer is None and (folder / "tokenizer_config.json").is_file():
        tokenizer = folder
    if tokenizer is None:
        raise ConfigError(f"model profile '{profile.name}': no tokenizer. Put the tokenizer files next to the "
                          "weights, or set `tokenizer:` to a folder or a model name such as Qwen/Qwen3-8B.")

    for candidate in (folder / "config.json", tokenizer / "config.json"):
        if candidate.is_file():
            return ModelFiles(folder, weights, candidate, tokenizer)
    raise ConfigError(f"model profile '{profile.name}': no config.json next to the weights or in the "
                      f"tokenizer folder {tokenizer}; copy the base model's config.json next to the weights.")


def resolve_device(device: str) -> str:
    """``auto`` -> ``cuda`` if a GPU is visible, else ``cpu``."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_from_weights(files: ModelFiles, dtype: str, device: str) -> Any:
    """Build the architecture from config.json and load the weights from the safetensors file(s).

    Every weight in the files must match the model, and every model weight must
    be in the files (tied output embeddings excepted); otherwise loading stops,
    because a partially loaded model gives meaningless scores without any error.
    """
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(files.config.parent)
    torch_dtype = getattr(torch, dtype) if dtype != "auto" else getattr(config, "dtype", None) or torch.float32
    model = AutoModelForCausalLM.from_config(config, dtype=torch_dtype)
    state: dict[str, Any] = {}
    for weight_file in files.weights:
        state.update(load_file(str(weight_file)))
    mismatch = f"{files.weights[0]}: the weights do not match the architecture in {files.config}"
    advice = "Use the config.json of the model these weights belong to."
    try:
        missing, unexpected = model.load_state_dict(state, strict=False)
    except RuntimeError as exc:  # tensor shapes differ
        raise ConfigError(f"{mismatch} ({str(exc).splitlines()[1].strip()[:200]} ...). {advice}") from exc
    tied = set(getattr(model, "_tied_weights_keys", None) or [])
    missing = [k for k in missing if k not in tied and not (config.tie_word_embeddings and k == "lm_head.weight")]
    if missing or unexpected:
        raise ConfigError(f"{mismatch} ({len(missing)} missing, e.g. {missing[:3]}; {len(unexpected)} "
                          f"unexpected, e.g. {unexpected[:3]}). {advice}")
    if config.tie_word_embeddings:
        model.tie_weights()
    log.info("loaded %d tensors from %d safetensors file(s), config %s", len(state), len(files.weights), files.config)
    return model.to(device).eval()
