"""Sandbox settings from ``configs/sandbox.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, field, fields

from evalkit import paths
from evalkit.config.yaml_utils import read_yaml, reject_unknown_keys
from evalkit.errors import ConfigError

SANDBOX_CONFIG = paths.CONFIGS_DIR / "sandbox.yaml"
BACKENDS = ("local", "docker")


@dataclass
class DockerSettings:
    """Extra limits used only by the optional ``docker`` backend."""

    image: str = "evalkit-sandbox:1"
    container_memory_mb: int = 2048
    cpus: float = 2
    pids_limit: int = 128
    tmpfs_mb: int = 256
    container_timeout_s: int = 3600


@dataclass
class SandboxSettings:
    """Switches and limits for executing model-generated code."""

    enabled: bool = False
    backend: str = "local"
    timeout_s: int = 10
    # longer limits for tasks whose program runs many tests (glob -> seconds), e.g. LiveCodeBench
    task_timeout_s: dict = field(default_factory=dict)
    program_memory_mb: int = 512
    workers: int = 4
    docker: DockerSettings = field(default_factory=DockerSettings)


def load_sandbox_settings() -> SandboxSettings:
    """Read configs/sandbox.yaml (defaults if the file is missing: disabled)."""
    if not SANDBOX_CONFIG.is_file():
        return SandboxSettings()
    raw = read_yaml(SANDBOX_CONFIG)
    reject_unknown_keys(raw, {f.name for f in fields(SandboxSettings)}, str(SANDBOX_CONFIG))
    docker_raw = raw.pop("docker", None) or {}
    reject_unknown_keys(docker_raw, {f.name for f in fields(DockerSettings)}, f"{SANDBOX_CONFIG} docker")
    settings = SandboxSettings(**raw, docker=DockerSettings(**docker_raw))
    if settings.backend not in BACKENDS:
        raise ConfigError(f"{SANDBOX_CONFIG}: backend must be one of {BACKENDS}")
    if settings.timeout_s <= 0 or settings.program_memory_mb <= 0 or settings.workers < 1:
        raise ConfigError(f"{SANDBOX_CONFIG}: timeout_s, program_memory_mb and workers must be positive")
    if any(not isinstance(v, (int, float)) or v <= 0 for v in settings.task_timeout_s.values()):
        raise ConfigError(f"{SANDBOX_CONFIG}: task_timeout_s values must be positive seconds")
    return settings


def settings_for_task(settings: SandboxSettings, task: str) -> SandboxSettings:
    """The settings with the task's own time limit, if task_timeout_s has a matching glob."""
    import dataclasses
    import fnmatch

    for pattern, seconds in settings.task_timeout_s.items():
        if fnmatch.fnmatchcase(task, pattern):
            return dataclasses.replace(settings, timeout_s=int(seconds))
    return settings
