"""Enforce the task x backend capability matrix before a job starts.

Each backend plugin declares which request types it serves
(``BackendPlugin.capabilities``); each task has one request type:

* LL   - log-likelihood of given answer options (multiple choice)
* PPL  - rolling log-likelihood of whole documents (perplexity)
* GEN  - free-form generation
* EXEC - generation whose output is executed as code (sandbox)

LL and PPL need prompt-token logprobs, which only completions endpoints
return. Checking up front avoids failing after hours of work.
User guide: doc/user-guide/backends.html#capability-matrix.
"""

from __future__ import annotations

from evalkit.backends import get_backend
from evalkit.config import ModelProfile
from evalkit.errors import CapabilityError


def check_tasks(profile: ModelProfile, task_request_types: dict[str, str]) -> None:
    """Fail early if any task needs a request type the profile's backend lacks.

    Args:
        profile: The model profile to run.
        task_request_types: ``{leaf task name: "LL" | "PPL" | "GEN" | "EXEC"}``.

    Raises:
        CapabilityError: Listing the unsupported tasks and how to fix it.
    """
    supported = get_backend(profile.backend).capabilities(profile)
    bad = {task: kind for task, kind in task_request_types.items() if kind not in supported}
    if not bad:
        return
    listing = ", ".join(f"{t} ({k})" for t, k in sorted(bad.items())[:10])
    more = f" and {len(bad) - 10} more" if len(bad) > 10 else ""
    raise CapabilityError(
        f"model '{profile.name}' (backend {profile.backend}, endpoint {profile.endpoint}) "
        f"cannot run {len(bad)} task(s): {listing}{more}. Supported: {sorted(supported)}. "
        "LL/PPL tasks need a completions endpoint with prompt logprobs; use such a profile "
        "or remove these tasks from the suite."
    )
