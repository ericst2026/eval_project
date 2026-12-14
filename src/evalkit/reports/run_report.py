"""Run report: what one job evaluated, how, the results, and how far to trust them.

Sections: summary, setup, headline scores per suite entry, all metrics per
task, diagnostics (chance level, format failures, truncation, errors),
limitations, reproducibility. User guide: doc/user-guide/reports.html#run-report.
"""

from __future__ import annotations

from pathlib import Path

from evalkit.reports.aggregate import entry_scores
from evalkit.reports.diagnostics import TaskDiagnostics, diagnose
from evalkit.reports.job_data import JobData, describe_subset, is_proportion
from evalkit.reports.limitations import job_limitations
from evalkit.reports.markdown import CLAMP_NOTE, fmt_ci, fmt_value, save_report, table, warning


def build_run_report(job: JobData, out_dir: Path) -> Path:
    """Write the run report of ``job`` and return the Markdown path."""
    max_gen = job.manifest["model"].get("max_gen_toks")
    diagnostics = {t: diagnose(job.samples(t), max_gen) for t in job.tasks}
    parts = [
        f"# Run report: `{job.job_id}`",
        _summary(job),
        _setup(job),
        _headline(job),
        _all_metrics(job, diagnostics),
        _diagnostics_section(diagnostics),
        "## Limitations\n\n" + ("\n".join(f"- {n}" for n in job_limitations(job)) or "- None found."),
        _reproducibility(job),
    ]
    return save_report("\n\n".join(parts) + "\n", out_dir, f"run_{job.job_id}", f"Run {job.job_id}")


def _summary(job: JobData) -> str:
    m = job.manifest
    n_docs = sum((job.primary_row(t) or {}).get("n_evaluated") or 0 for t in job.tasks)
    text = (f"Model **{m['model']['name']}** (`{m['model'].get('served_model_name')}`) was evaluated on suite "
            f"**{m['suite']['name']}**: {len(job.tasks)} of {len(m['tasks'])} tasks finished, "
            f"{n_docs:,} documents scored. Status: **{m['status']}**.")
    if job.is_partial:
        text += "\n\n" + warning("this job evaluated only PART of the benchmark data (see Limitations). "
                                 "Scores are estimates of the full-benchmark score, with wider uncertainty.")
    return "## Summary\n\n" + text


def _setup(job: JobData) -> str:
    m, model = job.manifest, job.manifest["model"]
    subset_text = describe_subset(m["subset"])
    rows = [
        ("Backend / endpoint", f"{model['backend']} / {model.get('endpoint')}"),
        ("Replicas", ", ".join(model.get("base_urls") or []) or "-"),
        ("Chat template", model.get("apply_chat_template")),
        ("Generation settings", model.get("gen_kwargs") or "task defaults"),
        ("max_length / max_gen_toks", f"{model.get('max_length')} / {model.get('max_gen_toks')}"),
        ("Subset", subset_text),
        ("Bootstrap iterations", m["settings"]["bootstrap_iters"]),
        ("Started / finished", f"{m['created_at']} / {m.get('finished_at') or '-'}"),
    ]
    return "## How it was evaluated\n\n" + table(["Setting", "Value"], rows)


def _headline(job: JobData) -> str:
    rows = []
    for s in entry_scores(job):
        rows.append((f"`{s['entry']}`", f"{s['metric']} ({s['filter']})", fmt_value(s["value"], s["metric"]),
                     fmt_ci(s["ci95_low"], s["ci95_high"], s["metric"]), _precision(s),
                     f"{s['n_evaluated']:,} / {s['n_total']:,}", s["n_tasks"]))
    note = ("Scores of groups (e.g. `mmlu`) are means over their tasks weighted by document count, as in "
            "lm-eval. The 95% CI is the range of plausible values for the score on the whole population of "
            "such questions: intervals built this way contain the true value 95% of the time. *Precision* "
            "is half its width.")
    return "## Headline scores\n\n" + table(
        ["Suite entry", "Metric", "Score", "95% CI", "Precision", "Docs (evaluated / total)", "Tasks"], rows
    ) + "\n\n" + note


def _precision(score: dict) -> str:
    """Half-width of the 95% interval, e.g. '± 2.1 pp'."""
    if score["ci95_high"] is None or score["value"] is None:
        return "unknown"
    half = score["ci95_high"] - score["value"]
    return f"± {half * 100:.1f} pp" if is_proportion(score["metric"]) else f"± {half:.3f}"


def _all_metrics(job: JobData, diagnostics: dict[str, TaskDiagnostics]) -> str:
    rows = []
    for task in job.tasks:
        chance = diagnostics[task].chance_level
        for r in job.rows(task):
            rows.append((f"`{task}`", r["metric"], r["filter"], fmt_value(r["value"], r["metric"]),
                         fmt_ci(r["ci95_low"], r["ci95_high"], r["metric"]),
                         f"{r['n_evaluated']} / {r['n_total']}", r["num_fewshot"], _verdict(r, chance)))
    return "## All metrics\n\n" + table(
        ["Task", "Metric", "Filter", "Score", "95% CI", "n / total", "Shots", "Reading"], rows) + "\n\n" + CLAMP_NOTE


def _verdict(row: dict, chance: float | None) -> str:
    """One-phrase interpretation of a score against random guessing."""
    if chance is None or row["value"] is None or not row["metric"].startswith("acc"):
        return ""
    if row["ci95_low"] is None:
        return f"chance = {chance:.0%}; uncertainty unknown"
    if row["ci95_low"] > chance:
        return f"above chance ({chance:.0%})"
    if row["ci95_high"] < chance:
        return f"BELOW chance ({chance:.0%}): check prompt/format"
    return f"not distinguishable from chance ({chance:.0%})"


def _diagnostics_section(diagnostics: dict[str, TaskDiagnostics]) -> str:
    rows = []
    for task, d in diagnostics.items():
        failures = ", ".join(f"{k}: {v}" for k, v in d.extraction_failures.items()) or "-"
        rows.append((f"`{task}`", d.n_records, failures, d.truncated, d.empty_outputs, d.request_errors,
                     _num(d.mean_prompt_tokens), _num(d.mean_output_tokens), _num(d.mean_latency_s, 3)))
    explain = ("*Extraction failures*: no answer could be read from the output (format problem, not "
               "necessarily a reasoning problem). *Truncated*: the output used the whole token budget and was "
               "probably cut off. Use `python main.py report errors <job> <task>` for a deep dive.")
    return "## Diagnostics\n\n" + table(
        ["Task", "Docs", "Extraction failures", "Truncated", "Empty", "Request errors",
         "Prompt tokens (mean)", "Output tokens (mean)", "Latency s (mean)"], rows) + "\n\n" + explain


def _reproducibility(job: JobData) -> str:
    v = job.manifest["versions"]
    rows = [(k, v.get(k)) for k in ("evalkit", "lm_eval", "lm_eval_commit", "python", "platform")]
    datasets = sorted({(r["context"]["dataset"], r["context"].get("dataset_revision") or "unknown")
                       for r in job.results.values()})
    return ("## Reproducibility\n\n" + table(["Component", "Version"], rows) + "\n\n"
            + table(["Dataset", "Revision"], [(f"`{d}`", f"`{rev}`") for d, rev in datasets]))


def _num(value: float | None, digits: int = 0) -> str:
    return "-" if value is None else f"{value:.{digits}f}"
