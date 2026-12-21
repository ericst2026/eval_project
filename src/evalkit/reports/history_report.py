"""History / trend report: one model profile (or a family via a glob) over time.

Regression alerts: each job is compared with the previous COMPARABLE job
(same model profile, suite, subset and settings). An alert is raised when a
task's headline metric got significantly worse (Holm-corrected) by at least
``min_drop``. User guide: doc/user-guide/reports.html#history-report.
"""

from __future__ import annotations

import fnmatch
from pathlib import Path

from evalkit.errors import ReportError
from evalkit.reports.aggregate import entry_scores
from evalkit.reports.compare import compare_metric, direction, holm_adjust, setting_differences
from evalkit.reports.job_data import JobData
from evalkit.reports.markdown import fmt_diff, fmt_value, save_report, table, warning
from evalkit.runner.job import job_time_label
from evalkit.storage import StorageBackend


def build_history_report(storage: StorageBackend, model_pattern: str, suite: str | None, out_dir: Path,
                         min_drop: float = 0.01) -> Path:
    """Write the history report for jobs whose model name matches ``model_pattern``.

    Args:
        storage: Where jobs are stored.
        model_pattern: Model profile name or glob (``qwen2.5-*`` = a model family).
        suite: Restrict to one suite (recommended: scores of different suites differ).
        out_dir: Output folder.
        min_drop: Smallest drop (0.01 = 1 percentage point) that raises an alert.
    """
    jobs = [JobData(storage, j["job_id"]) for j in reversed(storage.list_jobs())
            if fnmatch.fnmatch(j["model"]["name"], model_pattern) and (suite is None or j["suite"]["name"] == suite)]
    jobs = [j for j in jobs if j.tasks]
    if not jobs:
        raise ReportError(f"no jobs with results for model '{model_pattern}'" + (f" and suite '{suite}'" if suite
                                                                                 else ""))
    name = f"history_{model_pattern}_{suite or 'all'}".replace("*", "x")
    alerts = _regression_alerts(jobs, min_drop)
    parts = [
        f"# History report: `{model_pattern}`" + (f" on `{suite}`" if suite else ""),
        _timeline(jobs),
        _alerts_section(alerts, min_drop),
        _trend_table(jobs),
        _trend_chart(jobs, out_dir, name),
        "## Notes\n\n- Only jobs with identical settings are compared for alerts; others start a new series.\n"
        "- Partial jobs (marked *) estimate the full score with wider uncertainty.",
    ]
    return save_report("\n\n".join(p for p in parts if p) + "\n", out_dir, name, f"History {model_pattern}")


def _timeline(jobs: list[JobData]) -> str:
    rows = [(f"`{j.job_id}`", j.manifest["model"]["name"], j.manifest["suite"]["name"], j.manifest["created_at"],
             j.manifest["status"], "partial" if j.is_partial else "full") for j in jobs]
    return "## Jobs (oldest first)\n\n" + table(["Job", "Model", "Suite", "Created", "Status", "Data"], rows)


def _regression_alerts(jobs: list[JobData], min_drop: float) -> list[dict]:
    alerts = []
    for previous, current in _comparable_pairs(jobs):
        results = []
        for task in [t for t in previous.tasks if t in current.tasks]:
            base, new = previous.primary_row(task), current.primary_row(task)
            if base and new and base["value"] is not None and new["value"] is not None:
                results.append(compare_metric(previous, current, task, base, new))
        holm_adjust(results)
        for r in results:
            if r["significant_holm"] and direction(r) == "worse" and abs(r["diff"]) >= min_drop:
                alerts.append({**r, "previous": previous.job_id, "current": current.job_id})
    return alerts


def _comparable_pairs(jobs: list[JobData]) -> list[tuple[JobData, JobData]]:
    pairs = []
    for i, current in enumerate(jobs):
        for previous in reversed(jobs[:i]):
            same_identity = (previous.manifest["model"]["name"] == current.manifest["model"]["name"]
                             and previous.manifest["suite"]["name"] == current.manifest["suite"]["name"])
            if same_identity and not setting_differences([previous, current]):
                pairs.append((previous, current))
                break
    return pairs


def _alerts_section(alerts: list[dict], min_drop: float) -> str:
    if not alerts:
        return (f"## Regression alerts\n\nNo significant regressions of at least {min_drop * 100:.1f} points "
                "between consecutive comparable jobs.")
    rows = [(f"`{a['task']}`", f"{a['metric']} ({a['filter']})", f"`{a['previous']}`", f"`{a['current']}`",
             fmt_value(a["base"], a["metric"]), fmt_value(a["other"], a["metric"]), fmt_diff(a["diff"], a["metric"]),
             a["method"]) for a in alerts]
    return "## Regression alerts\n\n" + warning(f"{len(alerts)} significant regression(s) found.") + "\n\n" + table(
        ["Task", "Metric", "Previous job", "Current job", "Before", "After", "Change", "Test"], rows)


def _trend_table(jobs: list[JobData]) -> str:
    entries: dict[str, dict[str, str]] = {}
    for job in jobs:
        for s in entry_scores(job):
            mark = "*" if job.is_partial else ""
            label = f"{s['entry']} ({s['metric']})"
            entries.setdefault(label, {})[job.job_id] = fmt_value(s["value"], s["metric"]) + mark
    headers = ["Entry"] + [job_time_label(j.job_id) for j in jobs]
    rows = [[f"`{e}`"] + [values.get(j.job_id, "-") for j in jobs] for e, values in entries.items()]
    return "## Scores over time\n\n" + table(headers, rows)


def _trend_chart(jobs: list[JobData], out_dir: Path, name: str) -> str:
    """Line chart of headline entry scores with 95% CI error bars (PNG)."""
    import matplotlib

    matplotlib.use("Agg")  # no display needed
    import matplotlib.pyplot as plt

    series: dict[str, tuple[list[int], list[float], list[float]]] = {}
    for i, job in enumerate(jobs):
        for s in entry_scores(job):
            if s["value"] is None or not 0 <= s["value"] <= 1:
                continue
            xs, ys, errs = series.setdefault(s["entry"], ([], [], []))
            xs.append(i)
            ys.append(s["value"] * 100)
            errs.append((s["ci95_high"] - s["value"]) * 100 if s["ci95_high"] is not None else 0)
    if not series:
        return ""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for entry, (xs, ys, errs) in series.items():
        ax.errorbar(xs, ys, yerr=errs, marker="o", capsize=3, label=entry)
    ax.set_xticks(range(len(jobs)), [job_time_label(j.job_id) for j in jobs], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("score (%) with 95% CI")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=120)
    plt.close(fig)
    return f"## Trend chart\n\n![Scores over time]({name}.png)"
