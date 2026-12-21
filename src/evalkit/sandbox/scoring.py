"""Score EXEC tasks (HumanEval, MBPP) by running their programs in the sandbox.

During the run, lm-eval only GENERATES code for EXEC tasks (``predict_only``);
nothing is executed on the host. This module then builds one program per
document (``generated code + "\\n" + the task's tests``, exactly like
``code_eval``), runs them in the sandbox and stores pass@1.

pass@1 with one sample per problem is simply the fraction of problems whose
program passes all tests. User guide: doc/user-guide/code-execution.html.
"""

from __future__ import annotations

import logging
from math import comb
from pathlib import Path
from typing import Any

from evalkit.errors import RunError
from evalkit.runner.job import now_iso
from evalkit.runner.results import scalar_metric_row
from evalkit.sandbox.settings import SandboxSettings
from evalkit.storage import StorageBackend

log = logging.getLogger(__name__)
METRIC = "pass@1"
ESCAPE_FILE = "evalkit_escape_test.txt"

# Run before every scoring pass: proves the executor still separates right
# from wrong AND still blocks what it promises to block.
COMMON_SELF_TEST: list[tuple[str, str, set[str]]] = [
    ("selftest:correct", "def add(a, b):\n    return a + b\nassert add(2, 3) == 5\n", {"passed"}),
    ("selftest:wrong", "def add(a, b):\n    return a * b\nassert add(2, 3) == 5\n", {"failed"}),
    ("selftest:network", "import socket\nsocket.create_connection(('1.1.1.1', 53), timeout=3)\n",
     {"failed", "timeout"}),
    ("selftest:fake-pass-with-exit", "exit(0)\nassert False\n", {"failed"}),
    ("selftest:endless-loop", "while True:\n    pass\n", {"timeout", "failed"}),
]
LOCAL_SELF_TEST = [
    # The program's working folder is <scratch>/prog_x, so '..' is the scratch folder.
    ("selftest:write-outside-folder", f"open('../{ESCAPE_FILE}', 'w').write('x')\n", {"failed"}),
    ("selftest:start-process", "import subprocess\nsubprocess.run(['whoami'])\n", {"failed"}),
    # the C module behind `os` (posix / nt) must be guarded too; on POSIX nothing else would stop it
    ("selftest:start-process-os-module", "import os, sys\nsys.modules[os.name].system('echo x')\n", {"failed"}),
    ("selftest:ctypes", "import ctypes\n", {"failed"}),
]
DOCKER_SELF_TEST = [
    ("selftest:write-outside-tmp", "open('/sandbox/evil.txt', 'w').write('x')\n", {"failed"}),
]


def run_programs(programs: list[dict[str, str]], settings: SandboxSettings, scratch: Path) -> dict[str, dict]:
    """Run programs with the executor chosen in configs/sandbox.yaml (``backend``)."""
    if settings.backend == "docker":
        from evalkit.sandbox.docker_sandbox import run_programs as run
    else:
        from evalkit.sandbox.local_executor import run_programs as run
    return run(programs, settings, scratch)


SLOW_START_FRACTION = 0.5  # a trivial program using more than this share of timeout_s: warn


def interpreter_note(settings: SandboxSettings) -> str:
    """Which interpreter runs the programs (shown with self-test failures)."""
    if settings.backend == "docker":
        return f"programs run in the Docker image {settings.docker.image}"
    from evalkit.sandbox.local_executor import PYTHON, venv_site_dirs

    extra = venv_site_dirs()
    return f"programs run with {PYTHON}" + (f" plus the venv packages in {', '.join(extra)}" if extra else "")


def _describe(result: dict[str, Any]) -> str:
    """Status, time and the last line of stderr of one self-test program."""
    tail = [line for line in (result.get("stderr_tail") or "").strip().splitlines() if line.strip()]
    return (f"got {result.get('status')} after {result.get('seconds')} s"
            + (f" (stderr: {tail[-1].strip()[:200]})" if tail else ""))


def _start_probe(settings: SandboxSettings, scratch: Path) -> float:
    """Run one trivial program alone; fail clearly if the interpreter cannot start or is too slow.

    Without this, a machine where Python starts slowly (typically antivirus scanning each
    new process and file) shows up only as random self-test timeouts.
    """
    result = run_programs([{"id": "selftest:start", "program": "pass\n"}], settings, scratch)["selftest:start"]
    seconds = float(result.get("seconds") or 0)
    if result.get("status") != "passed":
        raise RunError(f"sandbox self-test FAILED: a program that does nothing {_describe(result)}; "
                       f"{interpreter_note(settings)}. The interpreter cannot start under the sandbox limits; "
                       "`python main.py check-env` checks the Python environment.")
    if seconds > SLOW_START_FRACTION * settings.timeout_s:
        log.warning("starting one sandbox program takes %.1f s of the %s s limit (timeout_s): programs may time "
                    "out. Usual cause on Windows: antivirus scanning (add the project folder and the Python "
                    "folder to the exclusions) or a busy machine (lower `workers` in configs/sandbox.yaml).",
                    seconds, settings.timeout_s)
    return seconds


def run_self_test(settings: SandboxSettings, scratch: Path) -> None:
    """Raise RunError unless every self-test program behaves as expected."""
    tests = COMMON_SELF_TEST + (DOCKER_SELF_TEST if settings.backend == "docker" else LOCAL_SELF_TEST)
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / ESCAPE_FILE).unlink(missing_ok=True)
    start = _start_probe(settings, scratch)
    results = run_programs([{"id": i, "program": p} for i, p, _ in tests], settings, scratch)
    wrong = [f"{i}: {_describe(results.get(i, {}))}, expected {sorted(ok)}"
             for i, _, ok in tests if results.get(i, {}).get("status") not in ok]
    if (scratch / ESCAPE_FILE).exists():
        wrong.append("a program managed to write outside its folder")
    if wrong:
        hint = ""
        if any("got timeout" in w for w in wrong):
            hint = (f" Programs timed out (one empty program took {start:.1f} s to run; limit {settings.timeout_s} s): "
                    "usually antivirus scanning or a busy CPU. Exclude the project and Python folders from "
                    "scanning, or lower `workers` / raise `timeout_s` in configs/sandbox.yaml.")
        raise RunError("sandbox self-test FAILED, refusing to execute model code: " + "; ".join(wrong)
                       + f". {interpreter_note(settings)}." + hint)


def _remove_leftovers(scratch: Path) -> None:
    """Program folders that could not be deleted right away (Windows: file still in use)."""
    from evalkit.sandbox.local_executor import remove_tree

    left = [d for d in scratch.glob("prog_*") if not remove_tree(d)]
    if left:
        log.warning("%d program folder(s) in %s could not be deleted (in use by another process)", len(left), scratch)


def require_enabled(settings: SandboxSettings) -> None:
    """Refuse to execute model-generated code unless the user switched it on."""
    if not settings.enabled:
        raise RunError("code execution is disabled. Read doc/user-guide/code-execution.html, then set "
                       "`enabled: true` in configs/sandbox.yaml to score EXEC tasks.")


def score_task(storage: StorageBackend, job: dict[str, Any], task: str, settings: SandboxSettings) -> None:
    """Execute and score one EXEC task of a job; updates records, rows and status."""
    require_enabled(settings)
    job_id = job["job_id"]
    scratch = storage.work_dir(job_id) / "sandbox"
    run_self_test(settings, scratch)
    records = list(storage.iter_samples(job_id, task))
    programs = build_programs(task, records)
    from evalkit.sandbox.settings import settings_for_task

    task_settings = settings_for_task(settings, task)
    log.info("executing %d programs of %s in the sandbox (time limit %ss each)", len(programs), task,
             task_settings.timeout_s)
    results = run_programs(programs, task_settings, scratch)
    _remove_leftovers(scratch)

    result = storage.load_task_results(job_id)[task]
    ks = sorted({1, *(result["context"].get("pass_k") or [])})
    values: dict[tuple[str, str], list[float]] = {}
    identical = 0
    for record in records:
        for filter_name, entry in record["filters"].items():
            candidates = _candidates(entry.get("extracted"))
            outcomes = [results.get(_program_id(task, record["doc_id"], filter_name, i))
                        for i in range(len(candidates))]
            n = len(candidates)
            c = sum(1 for o in outcomes if o and o["status"] == "passed")
            # judged on the raw answers: identical extracted code can also mean "no code found"
            answers = [str(o) for o in (record.get("outputs") or candidates)]
            identical += n > 1 and len(set(answers)) == 1
            metrics = entry.setdefault("metrics", {})
            for k in ks:
                if k <= n:
                    metrics[f"pass@{k}"] = pass_at_k(n, c, k)
                    values.setdefault((f"pass@{k}", filter_name), []).append(metrics[f"pass@{k}"])
            entry["execution"] = outcomes[0] if n == 1 else {"n": n, "passed": c, "outcomes": outcomes}
    storage.save_samples(job_id, task, records)

    context = {**result["context"], "scoring": "done (sandbox)", "scored_at": now_iso()}
    n_docs_filters = sum(len(r["filters"]) for r in records)
    if any(len(_candidates(e.get("extracted"))) > 1 for r in records for e in r["filters"].values()):
        context["identical_samples_fraction"] = round(identical / max(1, n_docs_filters), 4)
        if identical > 0.5 * n_docs_filters:
            log.warning("%s: %d of %d problems got identical samples; pass@k>1 is not meaningful "
                        "(is sampling really on?)", task, identical, n_docs_filters)
    n_total = job["tasks"][task]["n_total"]
    num_fewshot = job["tasks"][task].get("num_fewshot")
    rows = [scalar_metric_row(task, metric, f, v, True, n_total, num_fewshot, context)
            for (metric, f), v in values.items()]
    storage.save_task_result(job_id, task, {"task": task, "rows": rows, "context": context})
    job["tasks"][task]["status"] = "done"
    storage.save_job(job)
    from evalkit.runner.task_state import report_status  # here: evalkit.runner imports this package

    report_status(job, task, "done")  # progress event: the code task is scored


def build_programs(task: str, records: list[dict[str, Any]]) -> list[dict[str, str]]:
    """One program per document, filter and candidate answer: code + newline + tests."""
    programs = []
    for record in records:
        tests = record.get("gold") or ""
        for filter_name, entry in record["filters"].items():
            for i, code in enumerate(_candidates(entry.get("extracted"))):
                programs.append({"id": _program_id(task, record["doc_id"], filter_name, i),
                                 "program": f"{code}\n{tests}\n"})
    return programs


def _candidates(extracted: Any) -> list[str]:
    """All candidate programs of one document: one per sampled answer (n = task repeats)."""
    while isinstance(extracted, list) and len(extracted) == 1 and isinstance(extracted[0], list):
        extracted = extracted[0]
    if not isinstance(extracted, list):
        extracted = [extracted]
    flat = [x[0] if isinstance(x, list) and x else x for x in extracted] or [""]
    return ["" if x is None else str(x) for x in flat]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al. 2021): 1 - C(n-c, k) / C(n, k).

    n answers sampled per problem, c of them pass the tests. With n = k = 1 this
    is simply 1 or 0 (greedy pass@1).
    """
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def _program_id(task: str, doc_id: int, filter_name: str, candidate: int = 0) -> str:
    return f"{task}:{doc_id}:{filter_name}:{candidate}"
