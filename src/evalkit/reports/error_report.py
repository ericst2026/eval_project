"""Error-analysis report: why does the model fail on one task?

Builds on ``error_analysis`` (computations) and ``diagnostics``.
User guide: doc/user-guide/reports.html#error-analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evalkit.errors import ReportError
from evalkit.reports import error_analysis as ea
from evalkit.reports.diagnostics import diagnose, predicted_option
from evalkit.reports.job_data import JobData
from evalkit.reports.limitations import job_limitations
from evalkit.reports.markdown import fmt_ci, fmt_value, save_report, shorten, table, warning

N_EXAMPLES_WRONG, N_EXAMPLES_RIGHT = 6, 3


def build_error_report(job: JobData, task: str, out_dir: Path) -> Path:
    """Write the error analysis of ``task`` in ``job``; return the Markdown path."""
    if task not in job.tasks:
        raise ReportError(f"task '{task}' has no results in job {job.job_id}. Finished tasks: {', '.join(job.tasks)}")
    row = job.primary_row(task)
    records = job.samples(task)
    values = ea.correctness(records, row["metric"], row["filter"])
    diag = diagnose(records, job.manifest["model"].get("max_gen_toks"))
    findings: list[str] = []
    sections = [
        _overview(job, task, row, values, diag.chance_level, findings),
        _format_section(records, row, diag, findings),
        _multiple_choice_section(records, values, findings),
        _categories_section(records, values, findings, row["metric"]),
        _length_section(records, values),
        _examples(records, values, row),
    ]
    limitations = [n for n in job_limitations(job) if "PARTIAL" in n or "MOCK" in n]
    parts = [f"# Error analysis: `{task}` in `{job.job_id}`",
             "## Key findings\n\n" + ("\n".join(f"- {f}" for f in findings) or "- No specific failure pattern found."),
             *[s for s in sections if s]]
    if limitations:
        parts.insert(1, "\n\n".join(warning(n) for n in limitations))
    return save_report("\n\n".join(parts) + "\n", out_dir, f"errors_{job.job_id}_{task}", f"Errors {task}")


def _overview(job: JobData, task: str, row: dict, values: dict, chance: float | None, findings: list) -> str:
    lines = [f"Headline metric: **{row['metric']}** ({row['filter']}) = **{fmt_value(row['value'], row['metric'])}** "
             f"{fmt_ci(row['ci95_low'], row['ci95_high'], row['metric'])}, on {row['n_evaluated']} of "
             f"{row['n_total']} documents."]
    if ea.is_binary(values):
        acc = ea.accuracy_with_interval(list(values.values()))
        lines.append(f"Right: {acc['right']} / {acc['n']}; Wilson 95% interval "
                     f"[{acc['low']:.1%}, {acc['high']:.1%}] (more reliable than ± 1.96 SE for small n).")
        if chance is not None and acc["high"] is not None and acc["high"] < chance + 0.05:
            findings.append(f"The score is close to random guessing ({chance:.0%}): the model shows little "
                            "real ability on this task, or the prompt format does not suit it.")
    if chance is not None:
        lines.append(f"Random guessing would score about {chance:.1%} (mean of 1 / number of options).")
    return "## Overview\n\n" + "\n\n".join(lines)


def _format_section(records: list, row: dict, diag: Any, findings: list) -> str:
    if records and records[0]["request_type"] not in ("GEN", "EXEC"):
        return ""
    n = len(records) or 1
    lines = []
    agreement = ea.filter_agreement(records, row["metric"])
    if agreement:
        fmt_err = agreement.get("format_error", 0)
        lines.append(table(["Outcome", "Docs", "Meaning"], [
            ("right with both filters", agreement.get("both_right", 0), "correct and well formatted"),
            ("right only with flexible extraction", fmt_err, "reasoning fine, answer FORMAT wrong"),
            ("wrong with both", agreement.get("both_wrong", 0), "real reasoning / knowledge error"),
        ]))
        if fmt_err / n >= 0.05:
            findings.append(f"{fmt_err / n:.0%} of answers are correct but in the wrong format (strict extraction "
                            "fails). A chat template, a system instruction or few-shot examples usually fix this.")
    if diag.extraction_failures:
        lines.append("No answer could be extracted: " + ", ".join(f"{k}: {v}" for k, v in
                                                                  diag.extraction_failures.items()) + " docs.")
    if diag.truncated:
        lines.append(f"{diag.truncated} outputs used the whole token budget (probably cut off).")
        if diag.truncated / n >= 0.05:
            findings.append(f"{diag.truncated / n:.0%} of outputs hit max_gen_toks and were likely cut off before "
                            "the answer: raise max_gen_toks in the model profile.")
    if diag.request_errors:
        findings.append(f"{diag.request_errors} documents had request errors (server problems), see records.")
    return "## Answer format and generation\n\n" + "\n\n".join(lines) if lines else ""


def _multiple_choice_section(records: list, values: dict, findings: list) -> str:
    if not records or records[0]["request_type"] != "LL":
        return ""
    lines = []
    bias = ea.position_bias(records)
    if bias:
        lines.append("Answer position: how often each option is chosen vs how often it is correct.\n\n" + table(
            ["Position", "Predicted", "Correct answer"],
            [(chr(65 + b["position"]), f"{b['predicted']:.0%}", f"{b['gold']:.0%}") for b in bias]))
        worst = max(bias, key=lambda b: b["predicted"] - b["gold"])
        if worst["predicted"] - worst["gold"] >= 0.15:
            findings.append(f"Position bias: option {chr(65 + worst['position'])} is chosen {worst['predicted']:.0%} "
                            f"of the time but correct only {worst['gold']:.0%} of the time.")
    norm = ea.acc_vs_acc_norm(records)
    if norm:
        lines.append(f"acc vs acc_norm disagree on {sum(norm.values())} docs: only acc_norm right on "
                     f"{norm.get('only_acc_norm_right', 0)}, only acc right on {norm.get('only_acc_right', 0)}. "
                     "If acc_norm wins clearly, the model is biased against long answer options.")
    conf = ea.confidence(records, values)
    if conf:
        lines.append("Accuracy by confidence (log-likelihood margin between the top two options):\n\n" + table(
            ["Quartile", "Margin", "Docs", "Accuracy", "95% CI"],
            [(c["quartile"], c["margin"], c["n"], f"{c['mean']:.1%}", f"[{c['low']:.1%}, {c['high']:.1%}]")
             for c in conf]))
        # Require the whole interval below 60%, not just the point estimate,
        # so a few unlucky documents do not produce a "finding".
        if conf[-1]["high"] is not None and conf[-1]["high"] < 0.6:
            findings.append(f"Even the most confident quarter of answers is only {conf[-1]['mean']:.0%} correct: "
                            "the model is often confidently wrong (knowledge gaps, or label errors in the data).")
    return "## Multiple-choice behaviour\n\n" + "\n\n".join(lines) if lines else ""


def _categories_section(records: list, values: dict, findings: list, metric: str) -> str:
    groups = ea.by_category(records, values)
    if not groups:
        return ""
    interval = "95% CI (Wilson)" if ea.is_binary(values) else "95% CI"
    lines = []
    for field, rows in groups.items():
        lines.append(f"By `{field}` (weakest first):\n\n" + table(
            ["Value", "Docs", "Score", interval],
            [(shorten(r["value"], 60), r["n"], fmt_value(r["mean"], metric), fmt_ci(r["low"], r["high"], metric))
             for r in rows]))
        weakest, strongest = rows[0], rows[-1]
        if weakest["high"] is not None and strongest["low"] is not None and weakest["high"] < strongest["low"]:
            findings.append(f"Clear weakness by `{field}`: '{shorten(weakest['value'], 40)}' "
                            f"{fmt_value(weakest['mean'], metric)} vs '{shorten(strongest['value'], 40)}' "
                            f"{fmt_value(strongest['mean'], metric)} (intervals do not overlap).")
    return "## By category\n\n" + "\n\n".join(lines)


def _length_section(records: list, values: dict) -> str:
    lines = []
    for field, label in (("prompt_tokens", "Prompt length"), ("output_tokens", "Output length")):
        rows = ea.by_length(records, values, field) if ea.is_binary(values) else []
        if rows:
            lines.append(f"{label} (tokens, quartiles):\n\n" + table(
                ["Tokens", "Docs", "Accuracy", "95% CI"],
                [(r["range"], r["n"], f"{r['mean']:.1%}", f"[{r['low']:.1%}, {r['high']:.1%}]") for r in rows]))
    return "## By length\n\n" + "\n\n".join(lines) if lines else ""


def _examples(records: list, values: dict, row: dict) -> str:
    wrong = [r for r in records if values.get(r["doc_id"]) == 0][:N_EXAMPLES_WRONG]
    right = [r for r in records if values.get(r["doc_id"]) == 1][:N_EXAMPLES_RIGHT]
    if not wrong and not right:
        return ""

    def answer(record: dict) -> str:
        if record.get("options"):
            choice = predicted_option(record)
            return f"option {chr(65 + choice)}: {shorten(record['options'][choice]['text'], 120)}" \
                if choice is not None else "-"
        extracted = record["filters"].get(row["filter"], {}).get("extracted")
        return f"{shorten(record['outputs'], 200)} -> extracted {shorten(extracted, 60)}"

    rows = [("wrong" if values.get(r["doc_id"]) == 0 else "right", r["doc_id"], shorten(r["prompt"][-400:], 400),
             shorten(r["gold"], 120), answer(r)) for r in wrong + right]
    return "## Examples\n\n" + table(["", "Doc", "Prompt (end)", "Gold", "Model"], rows)
