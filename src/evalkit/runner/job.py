"""Job identity, run settings and the job manifest."""

from __future__ import annotations

import json
import platform
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from evalkit import __version__, paths
from evalkit.long_context import DEFAULT_RULER_LENGTHS
from evalkit.runner.subset import SubsetSpec

# Fixed seeds so two runs with the same settings build identical prompts
# (few-shot example choice, random subsets). lm-eval's defaults.
SEEDS = {"random_seed": 0, "numpy_random_seed": 1234, "torch_random_seed": 1234, "fewshot_random_seed": 1234}


@dataclass
class RunRequest:
    """Everything the user chose for one evaluation job (CLI options)."""

    model: str
    suite: str
    tasks: list[str] = field(default_factory=list)  # optional filter
    exclude: list[str] = field(default_factory=list)  # task/entry names or globs to drop, e.g. *gpqa*
    subset: SubsetSpec = field(default_factory=SubsetSpec)
    bootstrap_iters: int = 1000
    ruler_lengths: list[int] = field(default_factory=lambda: list(DEFAULT_RULER_LENGTHS))
    judge: str | None = None  # judge model profile for judged evaluations (mt_bench)
    # Base seed of SAMPLED generation (temperature > 0). Repeated runs of a sampling
    # configuration need DIFFERENT values, or the server returns the same samples.
    sampling_seed: int = 1234
    resume: str | None = None  # job id to continue
    storage: str = "files"


def now_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_job_id(model: str, suite: str) -> str:
    """Readable, sortable, unique-enough id: ``20261120-153000_mock_core``."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{model}_{suite}")
    return f"{stamp}_{safe}"


def versions() -> dict[str, Any]:
    """Versions that can change results; stored in every job and result row."""
    import lm_eval

    pin = json.loads(paths.LM_EVAL_PIN_FILE.read_text(encoding="utf-8")) if paths.LM_EVAL_PIN_FILE.is_file() else {}
    return {
        "evalkit": __version__,
        "lm_eval": getattr(lm_eval, "__version__", "unknown"),
        "lm_eval_commit": pin.get("commit", "unknown"),
        "lm_eval_local_changes": local_harness_changes(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def local_harness_changes() -> list[str]:
    """Titles of the entries (level-2 headings) of doc/development/LM_EVAL_CHANGES.html."""
    import html
    import re

    changes = paths.DOC_DIR / "development" / "LM_EVAL_CHANGES.html"
    if not changes.is_file():
        return []
    page = changes.read_text(encoding="utf-8")
    titles = [html.unescape(re.sub(r"<[^>]+>", "", h)).replace("¶", "").strip()
              for h in re.findall(r"<h2[^>]*>(.*?)</h2>", page, flags=re.S)]
    return [t for t in titles if re.match(r"\d+\.", t)]  # numbered entries; "Runtime wrappers" is not a change


def new_manifest(job_id: str, request: RunRequest, profile_record: dict, suite_record: dict,
                 tasks: list[dict]) -> dict[str, Any]:
    """The job.json written when a job starts."""
    return {
        "job_id": job_id,
        "status": "running",
        "created_at": now_iso(),
        "finished_at": None,
        "model": profile_record,
        "suite": suite_record,
        "subset": request.subset.to_record(),
        "settings": {"bootstrap_iters": request.bootstrap_iters, **SEEDS, "sampling_seed": request.sampling_seed},
        "versions": versions(),
        "tasks": {t["name"]: {**t, "status": "pending"} for t in tasks},
    }
