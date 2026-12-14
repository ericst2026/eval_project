"""Overall result of one benchmark with subtasks (e.g. MMLU's 57 subjects).

Written by the file storage into the benchmark's folder whenever one of its
subtasks finishes (``outputs/jobs/<job>/tasks/<benchmark>/summary.json`` and
``summary.md``), so the folder always holds the combined numbers so far.

Combination rule (as lm-eval's group aggregation and ``report run``): the mean
of the subtask scores weighted by the number of evaluated documents, with the
standard error ``sqrt(sum(w_i^2 * SE_i^2))``, ``w_i = n_i / N``.
User guide: doc/user-guide/results.html#benchmarks-with-subtasks.
"""

from __future__ import annotations

import math
from typing import Any

from evalkit.reports.job_data import JobData, choose_primary, describe_subset
from evalkit.stats import ci95


def entry_tasks(manifest: dict[str, Any], entry: str) -> list[str]:
    """Leaf tasks of a suite entry, in manifest order."""
    return [t for t, info in manifest["tasks"].items() if info.get("suite_entry") == entry]


def combine(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Size-weighted value, stderr and 95% interval of rows of ONE metric/filter."""
    total = sum(r["n_evaluated"] or 0 for r in rows)
    value = sum(r["value"] * (r["n_evaluated"] or 0) for r in rows) / total if total else None
    stderr = None
    if total and all(r.get("stderr") is not None for r in rows):
        stderr = math.sqrt(sum(((r["n_evaluated"] or 0) / total) ** 2 * r["stderr"] ** 2 for r in rows))
    low, high = ci95(value, stderr)
    return {"value": value, "stderr": stderr, "ci95_low": low, "ci95_high": high, "n_evaluated": total,
            "n_total": sum(r.get("n_total") or 0 for r in rows), "n_subtasks": len(rows)}


def build_entry_summary(job: JobData, entry: str) -> dict[str, Any]:
    """Combined scores of one suite entry over its finished subtasks."""
    tasks = entry_tasks(job.manifest, entry)
    done = [t for t in tasks if t in job.results]
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for task in done:
        for row in job.rows(task):
            if isinstance(row.get("value"), (int, float)):
                by_key.setdefault((row["metric"], row["filter"]), []).append(row)
    # only metric/filter pairs that every finished subtask has (no apples and pears)
    metrics = [{"metric": m, "filter": f, **combine(rows)} for (m, f), rows in by_key.items() if len(rows) == len(done)]
    headline = choose_primary([{**m, "value": m["value"]} for m in metrics]) if metrics else None
    subtasks = []
    for task in tasks:
        row = None
        if headline and task in job.results:
            row = next((r for r in job.rows(task)
                        if (r["metric"], r["filter"]) == (headline["metric"], headline["filter"])), None)
        status = "done" if task in job.results else job.manifest["tasks"][task].get("status")
        subtasks.append({"task": task, "status": status,
                         "value": row["value"] if row else None, "stderr": row.get("stderr") if row else None,
                         "n_evaluated": row["n_evaluated"] if row else None,
                         "n_total": row.get("n_total") if row else job.manifest["tasks"][task].get("n_total")})
    info = job.manifest["tasks"][tasks[0]] if tasks else {}
    return {
        "entry": entry, "job_id": job.job_id, "model": job.manifest["model"]["name"],
        "suite": job.manifest["suite"]["name"], "subset": describe_subset(job.manifest["subset"]),
        "num_fewshot": info.get("num_fewshot"), "n_subtasks": len(tasks), "n_done": len(done),
        "complete": len(done) == len(tasks), "headline": headline, "metrics": metrics, "subtasks": subtasks,
        "rule": "mean of subtask scores weighted by evaluated documents; "
                "stderr = sqrt(sum((n_i/N)^2 * SE_i^2))",
    }


def summary_markdown(summary: dict[str, Any]) -> str:
    """Readable form of :func:`build_entry_summary`."""
    def pct(v: float | None) -> str:
        return "-" if v is None else f"{v * 100:.2f}"

    head = summary["headline"]
    lines = [f"# {summary['entry']}: overall result",
             f"Job `{summary['job_id']}`, model `{summary['model']}`, suite `{summary['suite']}`, "
             f"subset {summary['subset']}, {summary['num_fewshot']} shots. "
             f"Subtasks finished: {summary['n_done']} of {summary['n_subtasks']}"
             + ("." if summary["complete"] else " (incomplete: numbers will change)."), ""]
    if head:
        lines += [f"**{head['metric']}** ({head['filter']}): **{pct(head['value'])}** "
                  f"[95% CI {pct(head['ci95_low'])} - {pct(head['ci95_high'])}], "
                  f"{head['n_evaluated']} of {head['n_total']} documents.", ""]
    lines += ["## All metrics (percent; values that are not proportions are shown x100)", "",
              "| Metric | Filter | Value | Std. error | 95% CI | Documents |", "|---|---|---:|---:|---|---:|"]
    lines += [f"| {m['metric']} | {m['filter']} | {pct(m['value'])} | {pct(m['stderr'])} | "
              f"{pct(m['ci95_low'])} - {pct(m['ci95_high'])} | {m['n_evaluated']} |" for m in summary["metrics"]]
    if head:
        lines += ["", f"## Subtasks ({head['metric']}, {head['filter']}), lowest first", "",
                  "| Subtask | Value | Std. error | Documents | Status |", "|---|---:|---:|---:|---|"]
        ordered = sorted(summary["subtasks"], key=lambda s: (s["value"] is None, s["value"] or 0))
        lines += [f"| {s['task']} | {pct(s['value'])} | {pct(s['stderr'])} | "
                  f"{s['n_evaluated'] if s['n_evaluated'] is not None else '-'} / {s['n_total']} | {s['status']} |"
                  for s in ordered]
    lines += ["", f"Combination rule: {summary['rule']}. Small subtask samples have wide intervals; "
              "compare subtasks only where the intervals do not overlap."]
    return "\n".join(lines) + "\n"
