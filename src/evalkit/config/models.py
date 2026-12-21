"""Model profiles: ``configs/models/<name>.yaml`` (requirement R4).

Example::

    name: qwen2.5-7b-instruct
    backend: vllm                 # backend plugin (see evalkit.backends)
    endpoint: completions         # completions (LL+GEN) | chat (GEN only)
    served_model_name: Qwen/Qwen2.5-7B-Instruct
    base_urls:                    # one entry per vLLM replica, ending in /v1
      - http://10.0.0.5:8000/v1
      - http://10.0.0.6:8000/v1
    tokenizer: null               # LOCAL folder or model name; null = look up
                                  # served_model_name in data/tokenizers/
    max_concurrent_per_replica: 8
    timeout_s: 300
    retry: {max_retries: 3}
    max_length: 32768             # context window of the served model
    max_gen_toks: 1024
    gen_kwargs: {temperature: 0.0}
    apply_chat_template: false
    system_instruction: null
    api_key_env: null             # name of an env var holding an API key

User guide: doc/user-guide/model-profiles.html.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evalkit import paths
from evalkit.config.yaml_utils import expand_variables, find_config, read_yaml, reject_unknown_keys
from evalkit.errors import ConfigError

ENDPOINTS = ("completions", "chat")


@dataclass
class RetryPolicy:
    """How often a failed request is retried before the job stops."""

    max_retries: int = 3


@dataclass
class ModelProfile:
    """Everything evalkit needs to talk to one model."""

    name: str
    backend: str
    endpoint: str = "completions"
    served_model_name: str = ""
    base_urls: list[str] = field(default_factory=list)
    tokenizer: str | None = None
    max_concurrent_per_replica: int = 1
    timeout_s: int = 300
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    max_length: int = 4096
    # Fallback answer budget: used only by generation tasks whose YAML has generation_kwargs
    # but no max_gen_toks (a task without generation_kwargs gets lm-eval's 256 instead).
    max_gen_toks: int = 256
    # The model's default decoding (step 3a of evalkit.generation): overrides the same keys
    # of every GREEDY generation task; tasks that sample by design keep their sampling.
    # Put sampling knobs and penalties here, not until / max_gen_toks (task-specific).
    gen_kwargs: dict[str, Any] = field(default_factory=dict)
    # Model-specific settings for some tasks: {glob on task or suite entry: gen_kwargs},
    # e.g. {"aime*": {max_gen_toks: 32768}}. Applied LAST, after the suite's settings
    # (step 3c), so they beat the benchmark protocol: keep them in a separate profile.
    task_gen_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    apply_chat_template: bool = False
    system_instruction: str | None = None
    api_key_env: str | None = None
    # Arguments for the model's chat template wherever it is rendered: by evalkit
    # (completions endpoint, backend hf) and by the server (sent as
    # chat_template_kwargs to chat endpoints). Qwen3/3.5: {enable_thinking: false}.
    chat_template_args: dict[str, Any] = field(default_factory=dict)
    # Reasoning models: true = thinking mode, false = non-thinking mode, omit for models
    # without one. Sets enable_thinking for the chat template and is verified at job start
    # (evalkit.thinking). think_end_token closes the reasoning part of an answer.
    thinking: bool | None = None
    think_end_token: str = "</think>"
    # Extra JSON fields for chat requests (MT-Bench, SimpleQA, judges), added LAST: a
    # temperature or max_tokens here would override those evaluations' fixed protocol.
    # Not used by lm-eval tasks (their decoding: gen_kwargs / task_gen_kwargs).
    chat_extra_body: dict[str, Any] = field(default_factory=dict)
    # Image tasks (vision-language models): at most this many images are sent per question
    # (lm-eval's max_images; extra images are dropped). 0 = the model takes no images: image
    # tasks are refused. Images need backend vllm with endpoint chat (the server renders them).
    max_images: int = 0
    # backend: hf only (local .safetensors model loaded in-process)
    model_path: str | None = None
    device: str = "auto"          # auto | cpu | cuda | cuda:0 ...
    dtype: str = "auto"           # auto | float32 | bfloat16 | float16
    batch_size: int | str = 1     # or "auto" (GPU only)
    description: str = ""
    source: str = ""

    def to_record(self) -> dict[str, Any]:
        """Profile as plain data for run manifests (contains no secrets:
        API keys are referenced by environment variable name only)."""
        data = {k: getattr(self, k) for k in self.__dataclass_fields__}
        data["retry"] = {"max_retries": self.retry.max_retries}
        return data


def load_model_profile(name_or_path: str) -> ModelProfile:
    """Read and validate a model profile.

    Args:
        name_or_path: Profile name (``configs/models/<name>.yaml``) or a file path.

    Returns:
        The validated profile.

    Raises:
        ConfigError: If the file is missing or invalid.
    """
    path = find_config("models", name_or_path)
    raw = expand_variables(read_yaml(path))
    allowed = set(ModelProfile.__dataclass_fields__) - {"source"}
    reject_unknown_keys(raw, allowed, str(path))
    for key in ("name", "backend"):
        if key not in raw:
            raise ConfigError(f"{path}: missing required key '{key}'")
    retry = RetryPolicy(**(raw.pop("retry", None) or {}))
    profile = ModelProfile(**raw, retry=retry, source=str(path))
    profile.tokenizer = _resolve_tokenizer(profile, path)
    _apply_thinking(profile, path)
    _validate(profile, path)
    return profile


def _apply_thinking(profile: ModelProfile, path: Path) -> None:
    """``thinking: true/false`` -> enable_thinking for the chat template (one switch, no conflicts)."""
    if profile.thinking is None:
        return
    if not isinstance(profile.thinking, bool):
        raise ConfigError(f"{path}: thinking must be true or false (or omitted for models without thinking mode)")
    if not profile.apply_chat_template:
        raise ConfigError(f"{path}: thinking: {str(profile.thinking).lower()} needs apply_chat_template: true "
                          "(the chat template switches the mode)")
    current = profile.chat_template_args.get("enable_thinking")
    if current is not None and current != profile.thinking:
        raise ConfigError(f"{path}: thinking: {str(profile.thinking).lower()} contradicts chat_template_args "
                          f"enable_thinking: {str(current).lower()}; keep only `thinking:`")
    profile.chat_template_args = {**profile.chat_template_args, "enable_thinking": profile.thinking}


def _resolve_tokenizer(profile: ModelProfile, path: Path) -> str | None:
    """The tokenizer folder: as given, or found in data/tokenizers/ by name.

    ``tokenizer`` may be a folder, a model name (``Qwen/Qwen3-8B``), or left
    out, in which case ``served_model_name`` is looked up (see evalkit.tokenizers).
    """
    from evalkit.tokenizers import find_tokenizer

    if profile.tokenizer and Path(profile.tokenizer).exists():
        return profile.tokenizer
    if not profile.tokenizer and profile.model_path:  # backend hf: tokenizer files next to the weights
        model_path = Path(profile.model_path)
        model_path = model_path if model_path.is_absolute() else paths.PROJECT_ROOT / model_path
        folder = model_path if model_path.is_dir() else model_path.parent
        if (folder / "tokenizer_config.json").is_file():
            return str(folder)
    wanted = profile.tokenizer or profile.served_model_name
    found = find_tokenizer(wanted) if wanted else None
    if found:
        return str(found)
    if profile.tokenizer:
        raise ConfigError(
            f"{path}: tokenizer '{profile.tokenizer}' is neither a folder nor a model found in data/tokenizers/. "
            "Copy the model's tokenizer files (no weights) to data/tokenizers/<org>/<model>/ "
            "(on a machine with internet: python main.py dev tokenizers --repo <org>/<model>)."
        )
    return None


def _validate(profile: ModelProfile, path: Path) -> None:
    if profile.endpoint not in ENDPOINTS:
        raise ConfigError(f"{path}: endpoint must be one of {ENDPOINTS}, got '{profile.endpoint}'")
    if profile.backend == "hf" and not profile.model_path:
        raise ConfigError(f"{path}: backend 'hf' needs `model_path` (a model folder or a .safetensors file)")
    if profile.max_images < 0:
        raise ConfigError(f"{path}: max_images must be >= 0")
    if profile.max_images and not (profile.backend == "vllm" and profile.endpoint == "chat"):
        raise ConfigError(f"{path}: max_images needs backend vllm with endpoint chat: images are sent to the "
                          "server inside chat messages, which renders them with the model's processor")
    if profile.max_concurrent_per_replica < 1:
        raise ConfigError(f"{path}: max_concurrent_per_replica must be >= 1")
