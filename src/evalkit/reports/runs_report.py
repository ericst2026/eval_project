"""Repeated runs of the SAME configuration: mean ± standard deviation per benchmark.

``python main.py report runs <job1> <job2> <job3> ...``

With sampling (temperature > 0) one run per question varies; reports such as
Qwen3's average several samples (AIME: 64). Run the same model, suite, subset
and settings 3-5 times and report the mean ± sample standard deviation across
runs. evalkit refuses to combine jobs whose settings differ.
User guide: doc/user-guide/reproducing-published-scores.html#repeated-runs.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from evalkit.errors import ReportError
from evalkit.reports.aggregate import entry_scores
from evalkit.reports.job_data import JobData, describe_subset
from evalkit.reports.markdown import save_report, table

SAME = ("served_model_name", "model_path", "endpoint", "gen_kwargs", "task_gen_kwargs", "max_gen_toks",
        "apply_chat_template", "chat_template_args", "thinking", "system_instruction")


def build_runs_report(jobs: list[JobData], out_dir: Path) -> Path:
    if len(jobs) < 2:
        raise ReportError("give at least two jobs of the same configuration")
    first = jobs[0].manifest
    for job in jobs[1:]:
        m = job.manifest
        diff = [k for k in SAME if m["model"].get(k) != first["model"].get(k)]
        if m["suite"]["name"] != first["suite"]["name"]:
            diff.append("suite")
        if m["subset"] != first["subset"]:
            diff.append("subset")
        if diff:
            raise ReportError(f"job {job.job_id} differs from {jobs[0].job_id} in {', '.join(diff)}; "
                              "repeated runs must share every setting")
    temperature = float((first["model"].get("gen_kwargs") or {}).get("temperature") or 0)
    seeds = [j.manifest["settings"].get("sampling_seed", 1234) for j in jobs]
    if temperature > 0 and len(set(seeds)) < len(seeds):
        raise ReportError(f"these jobs sample (temperature {temperature}) but share sampling seeds {seeds}: "
                          "repeats with the same seed return the same samples. Rerun with different "
                          "--sampling-seed values")
    per_entry: dict[str, list[dict[str, Any]]] = {}
    for job in jobs:
        for score in entry_scores(job):
            per_entry.setdefault(score["entry"], []).append(score)
    rows = []
    for entry, scores in per_entry.items():
        values = [s["value"] * 100 for s in scores if s["value"] is not None]
        if not values:
            continue
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        rows.append((entry, scores[0]["metric"], len(values), f"{statistics.mean(values):.2f}", f"{sd:.2f}",
                     f"{min(values):.2f} - {max(values):.2f}"))
    text = "\n\n".join([
        f"# Repeated runs: `{first['model']['name']}` on `{first['suite']['name']}`",
        f"{len(jobs)} runs ({', '.join(f'`{j.job_id}`' for j in jobs)}), subset {describe_subset(first['subset'])}, "
        f"temperature {temperature}, sampling seeds {seeds}.",
        "## Mean ± standard deviation across runs (percent)\n\n" + table(
            ["Suite entry", "Metric", "Runs", "Mean", "SD", "Range"], rows),
        "SD is the sample standard deviation of the run scores: how much one run moves because of sampling. "
        "With greedy decoding (temperature 0) it should be ~0; a larger value then means the server is not "
        "deterministic (batching, different hardware).",
    ]) + "\n"
    return save_report(text, out_dir, f"runs_{jobs[0].job_id}_x{len(jobs)}", "Repeated runs")
