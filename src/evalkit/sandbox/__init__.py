"""Executing model-generated code for EXEC tasks (HumanEval, MBPP).

* settings:        configs/sandbox.yaml (enabled, backend, limits)
* scoring:         self-test, build programs, execute, store pass@1
* local_executor:  DEFAULT backend, no Docker: one guarded Python process per
                   program (child_harness.py) with OS limits (win_job.py on Windows)
* docker_sandbox:  optional backend: the same inside a locked-down container
                   (container/Dockerfile + container/runner.py)

User guide (risks!): doc/user-guide/code-execution.html.
"""

from evalkit.sandbox.scoring import score_task
from evalkit.sandbox.settings import SandboxSettings, load_sandbox_settings

__all__ = ["SandboxSettings", "load_sandbox_settings", "score_task"]
