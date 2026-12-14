"""Shared helpers for reading evalkit YAML config files.

Values may reference ``${PROJECT_ROOT}``, ``${DATA_DIR}`` and ``${env:VAR}``
(an environment variable, e.g. for API keys that must not be written in files).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from evalkit import paths
from evalkit.errors import ConfigError

_VAR_RE = re.compile(r"\$\{(env:)?([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_variables(value: Any) -> Any:
    """Replace ``${...}`` references in strings, recursively.

    Args:
        value: A string, list, dict or scalar from a YAML file.

    Returns:
        The same structure with variables replaced.

    Raises:
        ConfigError: For unknown variables or unset environment variables.
    """
    if isinstance(value, str):
        return _VAR_RE.sub(_replace_one, value)
    if isinstance(value, dict):
        return {k: expand_variables(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_variables(v) for v in value]
    return value


def _replace_one(match: re.Match) -> str:
    is_env, key = match.group(1), match.group(2)
    if is_env:
        if key not in os.environ:
            raise ConfigError(f"environment variable {key} is not set (referenced as ${{env:{key}}})")
        return os.environ[key]
    builtins = {"PROJECT_ROOT": paths.PROJECT_ROOT, "DATA_DIR": paths.DATA_DIR}
    if key not in builtins:
        raise ConfigError(f"unknown variable ${{{key}}}; use PROJECT_ROOT, DATA_DIR or env:NAME")
    return str(builtins[key])


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file whose top level must be a mapping."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level must be a mapping (key: value)")
    return data


def find_config(kind: str, name_or_path: str) -> Path:
    """Locate ``configs/<kind>/<name>.yaml`` or accept a direct file path.

    Args:
        kind: Sub-folder of ``configs/`` (``models`` or ``suites``).
        name_or_path: A config name such as ``core`` or a path to a YAML file.

    Raises:
        ConfigError: Listing the available names when nothing matches.
    """
    direct = Path(name_or_path)
    if direct.suffix in (".yaml", ".yml") and direct.is_file():
        return direct
    candidate = paths.CONFIGS_DIR / kind / f"{name_or_path}.yaml"
    if candidate.is_file():
        return candidate
    available = ", ".join(list_config_names(kind)) or "(none)"
    raise ConfigError(
        f"no {kind[:-1]} config '{name_or_path}'. Available: {available}. "
        f"Create configs/{kind}/{name_or_path}.yaml to add one."
    )


def list_config_names(kind: str) -> list[str]:
    """Names of all YAML files in ``configs/<kind>/``."""
    folder = paths.CONFIGS_DIR / kind
    return sorted(p.stem for p in folder.glob("*.yaml")) if folder.is_dir() else []


def reject_unknown_keys(raw: dict[str, Any], allowed: set[str], where: str) -> None:
    """Fail on misspelled keys instead of silently ignoring them."""
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}. Allowed: {sorted(allowed)}")
