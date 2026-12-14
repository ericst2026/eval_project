"""Comparison report: two or more jobs against the first one (the baseline).

Typical uses: two models; the same model before/after fine-tuning,
quantization or a prompt change. User guide: doc/user-guide/reports.html#comparison-report.
"""

from __future__ import annotations

from pathlib import Path

from evalkit.reports.compare import compare_metric, direction, holm_adjust, setting_differences
from evalkit.reports.job_data import JobData, describe_subset
from evalkit.reports.markdown import fmt_diff, fmt_value, save_report, table, warning
from evalkit.stats import Z_95


def build_compare_report(jobs: list[JobData], out_dir: Path) -> Path:
    """Write a comparison of ``jobs[1:]`` against ``jobs[0]``; return the Markdown path."""
    base = jobs[0]
    parts = [f"# Comparison report (baseline `{base.job_id}`)", _jobs_table(jobs)]
    differences = setting_differences(jobs)
    if differences:
        parts.append("## Comparability warnings\n\n" + warning(
            "the jobs differ in more than the model. Differences below may be caused by these settings.")
            + "\n\n" + "\n".join(f"- {d}" for d in differences))
    if any(j.is_partial for j in jobs):
        parts.append(warning("at least one job is PARTIAL (subset of documents); intervals are wider and "
                             "results may not match full-benchmark numbers."))
    for other in jobs[1:]:
        parts.append(_pairwise_section(base, other))
    parts.append(_missing_tasks(jobs))
    parts.append(_how_to_read())
    name = "compare_" + "_vs_".join(j.job_id for j in jobs)[:150]
    return save_report("\n\n".join(parts) + "\n", out_dir, name, "Comparison report")


def _jobs_table(jobs: list[JobData]) -> str:
    rows = []
    for i, job in enumerate(jobs):
        m = job.manifest
        rows.append(("baseline" if i == 0 else f"B{i}", f"`{job.job_id}`", m["model"]["name"],
                     m["suite"]["name"], describe_subset(m["subset"]), m["model"].get("apply_chat_template"),
                     m["created_at"]))
    return "## Jobs\n\n" + table(["Role", "Job", "Model", "Suite", "Subset", "Chat template", "Created"], rows)


def _pairwise_section(base: JobData, other: JobData) -> str:
    results = []
    for task in [t for t in base.tasks if t in other.tasks]:
        other_rows = {(r["metric"], r["filter"]): r for r in other.rows(task)}
        for row in base.rows(task):
            match = other_rows.get((row["metric"], row["filter"]))
            if match and row["value"] is not None and match["value"] is not None:
                results.append(compare_metric(base, other, task, row, match))
    holm_adjust(results)
    counts = {"better": 0, "worse": 0, "no clear difference": 0, "not testable": 0}
    rows = []
    for r in results:
        verdict = direction(r)
        counts[verdict] += 1
        holm = "" if r["significant_holm"] is None else ("yes" if r["significant_holm"] else "no")
        rows.append((f"`{r['task']}`", r["metric"], r["filter"], fmt_value(r["base"], r["metric"]),
                     fmt_value(r["other"], r["metric"]), fmt_diff(r["diff"], r["metric"]),
                     _diff_ci(r),
                     _p(r.get("p_value")), holm, r["method"], verdict))
    n_tests = sum(1 for r in results if r.get("p_value") is not None)
    summary = (f"**{other.manifest['model']['name']}** (`{other.job_id}`) vs baseline: "
               f"{counts['better']} better, {counts['worse']} worse, {counts['no clear difference']} with no clear "
               f"difference, {counts['not testable']} not testable (no standard error) "
               f"(95% level, before multiple-testing correction). With {n_tests} tests, about "
               f"{0.05 * n_tests:.1f} 'significant' results are expected by chance alone; the *Holm* column "
               "controls for that.")
    unpaired = [r for r in results if r["method"].startswith("unpaired")]
    if unpaired:
        reasons = sorted({r.get("why_unpaired", "") for r in unpaired})
        summary += f"\n\n{len(unpaired)} metric(s) used the unpaired test because: {'; '.join(reasons)}."
    return (f"## `{other.job_id}` vs baseline\n\n{summary}\n\n" + table(
        ["Task", "Metric", "Filter", "Baseline", "Other", "Diff", "95% CI of diff", "p", "Holm sig.",
         "Test", "Verdict"], rows))


def _missing_tasks(jobs: list[JobData]) -> str:
    all_tasks = sorted(set().union(*(j.tasks for j in jobs)))
    missing = [(f"`{t}`", ", ".join(f"`{j.job_id}`" for j in jobs if t not in j.tasks))
               for t in all_tasks if any(t not in j.tasks for j in jobs)]
    if not missing:
        return "## Tasks not in every job\n\nNone: all jobs have results for the same tasks."
    return "## Tasks not in every job\n\nThese are excluded from the comparison.\n\n" + table(
        ["Task", "Missing in"], missing)


def _how_to_read() -> str:
    return ("## How to read this\n\n"
            f"- *Diff* is Other - Baseline; *95% CI of diff* = diff ± {Z_95} × SE.\n"
            "- *paired*: both jobs scored the same documents; the interval uses per-document differences. "
            "This is much more sensitive than comparing two independent scores. For right/wrong metrics, "
            "significance and *p* come from McNemar's exact test (valid for any sample size), which only "
            "looks at documents where the two jobs disagree.\n"
            "- *not testable*: the metric has no standard error (e.g. perplexity, corpus F1), so no "
            "significance statement is possible; only the raw difference is shown.\n"
            "- *unpaired*: SE = sqrt(SE_A² + SE_B²).\n"
            "- A difference is *significant* when its interval excludes 0. 'No clear difference' does NOT "
            "mean the models are equal: the data cannot tell them apart at this sample size.\n"
            "- For metrics where lower is better (perplexity), 'better' means a decrease.")


def _diff_ci(result: dict) -> str:
    if result["ci95_low"] is None:
        return "n/a"
    return f"[{fmt_diff(result['ci95_low'], result['metric'])}, {fmt_diff(result['ci95_high'], result['metric'])}]"


def _p(value: float | None) -> str:
    if value is None:
        return "n/a"
    return "<0.001" if value < 0.001 else f"{value:.3f}"
