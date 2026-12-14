"""Running evaluation jobs: plan -> subset -> lm-eval -> records + metric rows.

Modules:
    job:        RunRequest, job ids, manifest, versions
    plan:       suite -> leaf tasks (with request type and size)
    subset:     partial evaluation (first N / fraction / seeded random)
    lm_factory: the lm-eval model object with a resumable request cache
    records:    per-sample records
    results:    metric rows with stderr and 95% CI
    executor:   run_job(), the orchestration
"""

from evalkit.runner.executor import run_job
from evalkit.runner.job import RunRequest
from evalkit.runner.subset import SubsetSpec

__all__ = ["RunRequest", "SubsetSpec", "run_job"]
