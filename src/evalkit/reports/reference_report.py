"""Compare a job with PUBLISHED scores (configs/references/<id>.yaml).

``python main.py report reference <job> --reference qwen3_base --as Qwen3-4B-Base``

For every benchmark of the reference: the published value, evalkit's measured
value with its 95% interval, the difference, and a verdict:

* **consistent**: the published value lies inside the measured 95% interval;
* **differs**: it lies outside (a real difference in model, settings or pipeline,
  not just sampling noise of this run);
* **not run** / **not reproducible**: the job has no result for it, or evalkit
  cannot run that benchmark (reason given).

Every row also shows the report's setting and evalkit's, because published
pipelines (prompts, answer extraction) are usually not public: "differs" is
expected for some rows even when nothing is wrong.
User guide: doc/user-guide/reproducing-published-scores.html.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from evalkit import paths
from evalkit.config.yaml_utils import read_yaml
from evalkit.errors import ConfigError, ReportError
from evalkit.reports.job_data import JobData, describe_subset
from evalkit.reports.markdown import save_report, table, warning
from evalkit.stats import ci95

REFERENCES_DIR = paths.CONFIGS_DIR / "references"
MIN_SAMPLES = 30  # below this the 95% interval is too unreliable for a verdict


def load_reference(ref_id: str) -> dict[str, Any]:
    """A reference file by id (``configs/references/<id>.yaml``) or path."""
    path = Path(ref_id) if ref_id.endswith((".yaml", ".yml")) else REFERENCES_DIR / f"{ref_id}.yaml"
    if not path.is_file():
        available = ", ".join(sorted(p.stem for p in REFERENCES_DIR.glob("*.yaml")))
        raise ConfigError(f"reference '{ref_id}' not found. Available: {available}")
    return read_yaml(path)


def match_model(reference: dict[str, Any], job: JobData, requested: str | None) -> str:
    """The reference's model key for this job (``--as`` wins; else from the served model name)."""
    keys = list(reference["models"])
    if requested:
        if requested not in reference["models"]:
            raise ConfigError(f"model '{requested}' is not in reference {reference['id']}: {', '.join(keys)}")
        return requested
    model = job.manifest["model"]
    candidates = {str(model.get("served_model_name") or ""), str(model.get("model_path") or ""), str(model["name"])}
    names = {c.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower() for c in candidates if c}
    for key in keys:
        if key.lower() in names:
            return key
    raise ConfigError(f"cannot tell which model of reference {reference['id']} this job is; "
                      f"add --as with one of: {', '.join(keys)}")


def measure(job: JobData, spec: dict[str, Any]) -> dict[str, Any] | None:
    """Size-weighted score of one suite entry for one metric/filter (as lm-eval groups)."""
    rows = [r for task in job.tasks if job.manifest["tasks"][task]["suite_entry"] == spec["entry"]
            for r in job.rows(task) if r["metric"] == spec["metric"] and r["value"] is not None]
    by_filter = [r for r in rows if r["filter"] == spec.get("filter", "none")]
    if not by_filter and len({r["filter"] for r in rows}) == 1:
        by_filter = rows  # one filter only: use it whatever its name
    if not by_filter:
        return None
    total = sum(r["n_evaluated"] or 0 for r in by_filter)
    if not total:
        return None
    value = sum(r["value"] * (r["n_evaluated"] or 0) for r in by_filter) / total
    stderr = None
    if all(r["stderr"] is not None for r in by_filter):
        stderr = math.sqrt(sum(((r["n_evaluated"] or 0) / total) ** 2 * r["stderr"] ** 2 for r in by_filter))
    return {"value": value, "stderr": stderr, "n": total}


def compare_benchmark(job: JobData, name: str, bench: dict[str, Any], published: float | None) -> dict[str, Any]:
    """One row: published vs measured (percent)."""
    row: dict[str, Any] = {"benchmark": name, "published": published, "setting": bench.get("setting", ""),
                           "note": bench.get("note", "")}
    if not bench.get("evalkit"):
        return {**row, "verdict": "not reproducible", "note": bench.get("why", "")}
    parts = [measure(job, spec) for spec in bench["evalkit"]]
    if any(p is None for p in parts):
        missing = [s["entry"] for s, p in zip(bench["evalkit"], parts, strict=True) if p is None]
        return {**row, "verdict": "not run", "note": f"no result for {', '.join(missing)} in this job"}
    value = sum(p["value"] for p in parts) / len(parts)  # one part, or EvalPlus-style mean of several
    stderr = (math.sqrt(sum(p["stderr"] ** 2 for p in parts)) / len(parts)
              if all(p["stderr"] is not None for p in parts) else None)
    low, high = ci95(value, stderr)
    measured = value * 100
    # proportions: the interval cannot leave 0-100 (normal approximation does for tiny n)
    lo = max(0.0, (low if low is not None else value) * 100)
    hi = min(100.0, (high if high is not None else value) * 100)
    n = min(p["n"] for p in parts)
    row.update(measured=measured, low=lo, high=hi, n=n)
    if published is None:
        row["verdict"] = "no published value"
        return row
    row["diff"] = measured - published
    if n < MIN_SAMPLES:
        row["verdict"] = f"too few samples (n={n})"
    else:
        row["verdict"] = "consistent" if lo <= published <= hi else "differs"
    return row


def build_reference_report(job: JobData, ref_id: str, model_key: str | None, out_dir: Path) -> Path:
    reference = load_reference(ref_id)
    key = match_model(reference, job, model_key)
    published = reference["models"][key]
    rows = [compare_benchmark(job, name, bench, published.get(name)) for name, bench in reference["benchmarks"].items()]
    if not any("measured" in r for r in rows):
        raise ReportError(f"job {job.job_id} has no result for any benchmark of {reference['id']}; "
                          f"run the suite '{reference.get('suite')}'")
    model = job.manifest["model"]
    kind = reference.get("model_kind")
    mismatch = []
    if kind == "base" and model.get("apply_chat_template"):
        mismatch.append("the reference evaluates BASE models without a chat template, but this job used one")
    if kind == "instruct" and not model.get("apply_chat_template"):
        mismatch.append("the reference evaluates INSTRUCT models with a chat template, but this job did not use one")
    mismatch.extend(_shot_mismatch(job, reference))
    counts = {v: sum(r["verdict"] == v for r in rows) for v in ("consistent", "differs", "not run", "not reproducible")}
    counts["too few"] = sum(r["verdict"].startswith("too few") for r in rows)
    lines = [
        f"# Published vs measured: `{model['name']}` as {key}",
        f"Reference: **{reference['title']}** ({reference['source']}, {reference['url']}; values verified "
        f"{reference['verified']}). Job `{job.job_id}`, suite `{job.manifest['suite']['name']}`, subset "
        f"{describe_subset(job.manifest['subset'])}.",
        *[warning(m) for m in mismatch],
        *([warning("Partial run: intervals are wide, so 'consistent' is a weak statement.")] if job.is_partial else []),
        f"**{counts['consistent']} consistent**, **{counts['differs']} differ**, {counts['too few']} with too few "
        f"samples for a verdict (< {MIN_SAMPLES}), {counts['not run']} not run, {counts['not reproducible']} not "
        "reproducible with evalkit.",
        "## Benchmarks\n\n" + table(
            ["Benchmark", "Published", "Measured (95% CI)", "Difference", "Verdict", "Report setting", "Note"],
            [(r["benchmark"], _pct(r.get("published")),
              f"{r['measured']:.2f} [{r['low']:.2f}, {r['high']:.2f}]" if "measured" in r else "-",
              f"{r['diff']:+.2f}" if "diff" in r else "-", r["verdict"], r["setting"], r.get("note") or "")
             for r in rows]),
        "## How to read this\n\n"
        "- **consistent**: the published value lies inside this run's 95% interval.\n"
        "- **differs**: outside the interval. Causes, most likely first: different prompts / answer extraction "
        "(published pipelines are usually not public), a different model version or quantization, different "
        "settings (shots, chat template, decoding), or a problem in the evaluation.\n"
        "- Published numbers have no error bars; small benchmarks (e.g. HumanEval, 164 problems) move by several "
        "points between pipelines.\n- Reference notes: " + " ".join(reference.get("notes") or []),
    ]
    name = f"reference_{job.job_id}_{reference['id']}"
    return save_report("\n\n".join(lines) + "\n", out_dir, name, f"Published vs measured {job.job_id}")


def _shot_mismatch(job: JobData, reference: dict[str, Any]) -> list[str]:
    """Warnings where the job's shot counts differ from the reproduction suite's (any suite name is fine)."""
    from evalkit.config.suites import load_suite

    suite = job.manifest["suite"]
    if suite["name"] == reference.get("suite"):
        return []
    try:
        wanted = {e.name: e.num_fewshot for e in load_suite(reference["suite"]).entries}
    except ConfigError:
        return [f"this job ran suite '{suite['name']}', not the reproduction suite '{reference.get('suite')}'"]
    ran = {e["name"]: e.get("num_fewshot") for e in suite.get("entries") or []}
    differ = [f"{name} ({ran[name]} shots, report {shots})" for name, shots in wanted.items()
              if name in ran and ran[name] != shots]
    if differ:
        return [f"shot counts differ from the reproduction suite '{reference['suite']}': {', '.join(differ)}"]
    return []


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"
