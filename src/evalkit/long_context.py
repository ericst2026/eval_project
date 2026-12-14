"""RULER settings: which tasks are RULER, which context lengths, which tokenizer.

RULER builds its samples at run time with a tokenizer and a list of context
lengths, passed to lm-eval as task *metadata*. That metadata must only reach
RULER tasks: babilong reads the same key (``max_seq_lengths``) with a
different meaning (a config name such as ``"0k"``). evalkit therefore uses a
separate TaskManager for RULER tasks (see ``lm_eval_bridge.TaskManagers``).

User guide: doc/user-guide/suites.html#notes-on-specific-benchmarks.
"""

from __future__ import annotations

from evalkit.errors import ConfigError

RULER_PREFIXES = ("niah_", "ruler_")
DEFAULT_RULER_LENGTHS = (4096, 8192, 16384, 32768)


def is_ruler_task(name: str) -> bool:
    """True for RULER leaf tasks (niah_* and ruler_*)."""
    return name.startswith(RULER_PREFIXES)


def ruler_lengths(requested: list[int] | tuple[int, ...], max_length: int) -> list[int]:
    """Requested context lengths that fit the model's context window.

    Raises:
        ConfigError: If none of the requested lengths fits.
    """
    fitting = sorted(length for length in requested if length <= max_length)
    if not fitting:
        raise ConfigError(f"no RULER length in {list(requested)} fits the model's max_length {max_length}; "
                          "pass smaller values with --ruler-lengths")
    return fitting


def ruler_metadata(tokenizer: str | None, lengths: list[int]) -> dict:
    """lm-eval metadata for RULER tasks.

    Raises:
        ConfigError: If the profile has no local tokenizer (RULER needs one).
    """
    if not tokenizer:
        raise ConfigError("RULER tasks need the model profile's local `tokenizer` path to build their samples")
    return {"tokenizer": tokenizer, "max_seq_lengths": list(lengths)}
