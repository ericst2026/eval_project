"""Judge prompts (FastChat's MT-Bench prompts, pinned to one commit).

Source: data/raw/mt_bench/judge_prompts.jsonl from lm-sys/FastChat at the
commit in data/raw/mt_bench/FASTCHAT_COMMIT.txt (Apache-2.0). The prompts are
used verbatim so scores follow the published MT-Bench protocol.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from evalkit import paths
from evalkit.errors import DataNotFoundError

MT_BENCH_DIR = paths.RAW_DATA_DIR / "mt_bench"


@dataclass(frozen=True)
class JudgePrompt:
    """One judge prompt template."""

    name: str  # e.g. "single-v1", "pair-math-v1-multi-turn"
    kind: str  # "single" (score 1-10) or "pairwise" (A / B / tie)
    system_prompt: str
    template: str

    def render(self, **values: str) -> list[dict[str, str]]:
        """The chat messages for the judge with the template filled in."""
        return [{"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.template.format(**values)}]


@lru_cache(maxsize=1)
def load_prompts() -> dict[str, JudgePrompt]:
    """All judge prompts by name.

    Raises:
        DataNotFoundError: If the prompt file is missing.
    """
    path = MT_BENCH_DIR / "judge_prompts.jsonl"
    if not path.is_file():
        raise DataNotFoundError(f"{path} is missing; it is part of the offline bundle (data/raw/mt_bench/)")
    prompts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        prompts[raw["name"]] = JudgePrompt(raw["name"], raw["type"], raw["system_prompt"], raw["prompt_template"])
    return prompts


def prompt_version() -> str:
    """Identifier of the prompt set, stored with every judgment."""
    commit_file = MT_BENCH_DIR / "FASTCHAT_COMMIT.txt"
    commit = commit_file.read_text(encoding="utf-8").strip() if commit_file.is_file() else "unknown"
    return f"fastchat-llm_judge@{commit[:12]}"
