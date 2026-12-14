"""Validate a judge against human labels (MT-Bench human judgments).

Data: lmsys/mt_bench_human_judgments (CC-BY-4.0), 3,355 expert verdicts on
pairs of answers to the 80 MT-Bench questions (winner: model_a / model_b /
tie, for turn 1 or turn 2). The judge compares the same pairs (twice, with
the order swapped) and we measure how often it agrees with the humans.

Agreement is reported the way the MT-Bench paper does:

* without ties: only pairs where neither the human nor the judge said "tie";
* with ties: all pairs, a tie must match a tie.

The paper reports over 80% agreement without ties for strong judges such
as GPT-4, about the same as between two human experts.
User guide: doc/user-guide/mt-bench.html#validating-the-judge.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

from evalkit import paths
from evalkit.errors import DataNotFoundError
from evalkit.evaluations.mt_bench import MTBench
from evalkit.judges.llm_judge import LLMJudge
from evalkit.reports.markdown import save_report, table
from evalkit.stats import wilson_interval

HUMAN_DIR = paths.HF_DATA_DIR / "lmsys" / "mt_bench_human_judgments" / "data"
HUMAN_TO_VERDICT = {"model_a": "A", "model_b": "B", "tie": "tie"}


def load_human_labels() -> list[dict[str, Any]]:
    """All human pairwise judgments as plain dicts."""
    import pandas as pd

    files = sorted(HUMAN_DIR.glob("human-*.parquet"))
    if not files:
        raise DataNotFoundError(f"human judgments not found in {HUMAN_DIR} (part of the offline bundle)")
    frame = pd.read_parquet(files[0])
    rows = frame.to_dict("records")
    for row in rows:
        row["conversation_a"] = [dict(m) for m in row["conversation_a"]]
        row["conversation_b"] = [dict(m) for m in row["conversation_b"]]
    return rows


def validate_judge(judge: LLMJudge, limit: int, seed: int, out_dir: Path) -> Path:
    """Judge a seeded random sample of human-labelled pairs; write a report.

    Returns:
        Path of the Markdown report (an HTML copy is written next to it).
    """
    labels = load_human_labels()
    sample = sorted(random.Random(seed).sample(range(len(labels)), min(limit, len(labels))))
    references = {q["question_id"]: q["references"] for q in MTBench().questions()}
    items = [labels[i] for i in sample]
    judgments = judge.client.map(lambda row: _judge_one(judge, row, references.get(row["question_id"])), items)
    results = [{"human": HUMAN_TO_VERDICT[row["winner"]], "turn": int(row["turn"]),
                "judge": j.winner, **j.details} for row, j in zip(items, judgments, strict=True)]
    name = f"judge_validation_{judge.profile.name}_n{len(items)}_seed{seed}"
    return save_report(_render(judge, results, len(labels), seed), out_dir, name, "Judge validation")


def _judge_one(judge: LLMJudge, row: dict[str, Any], references: list[str] | None):
    questions = [m["content"] for m in row["conversation_a"] if m["role"] == "user"]
    answers_a = [m["content"] for m in row["conversation_a"] if m["role"] == "assistant"]
    answers_b = [m["content"] for m in row["conversation_b"] if m["role"] == "assistant"]
    return judge.compare_pair(questions, answers_a, answers_b, int(row["turn"]), references)


def agreement(results: list[dict[str, Any]], with_ties: bool) -> dict[str, Any]:
    """Agreement rate with a Wilson 95% interval."""
    usable = [r for r in results if r["judge"] is not None]
    if not with_ties:
        usable = [r for r in usable if r["human"] != "tie" and r["judge"] != "tie"]
    agree = sum(r["judge"] == r["human"] for r in usable)
    low, high = wilson_interval(agree, len(usable))
    return {"n": len(usable), "agree": agree, "rate": agree / len(usable) if usable else None, "low": low, "high": high}


def _render(judge: LLMJudge, results: list[dict[str, Any]], n_labels: int, seed: int) -> str:
    info = judge.describe()
    failures = sum(r["judge"] is None for r in results)
    consistent = sum(bool(r.get("consistent")) for r in results if r["judge"] is not None)
    first_choice = Counter(r.get("verdict_original") for r in results)
    rows = []
    for label, subset in (("all turns", results), ("turn 1", [r for r in results if r["turn"] == 1]),
                          ("turn 2", [r for r in results if r["turn"] == 2])):
        for with_ties in (False, True):
            a = agreement(subset, with_ties)
            rate = "n/a" if a["rate"] is None else f"{a['rate']:.1%} [{a['low']:.1%}, {a['high']:.1%}]"
            rows.append((label, "with ties" if with_ties else "without ties", a["n"], rate))
    return "\n\n".join([
        f"# Judge validation: `{info['judge_model']}`",
        f"Judge `{info['served_model_name']}`, prompts `{info['prompt_version']}`, temperature {info['temperature']}. "
        f"{len(results)} of {n_labels} human expert judgments (lmsys/mt_bench_human_judgments, random sample, "
        f"seed {seed}). Every pair was judged twice with the answer order swapped; "
        "disagreeing verdicts count as a tie.",
        "## Agreement with human experts\n\n"
        + table(["Turns", "Counting", "Pairs", "Agreement (95% Wilson CI)"], rows),
        "## Judge behaviour\n\n" + table(["Measure", "Value"], [
            ("Order consistency (same verdict after swapping)", f"{consistent} / {len(results) - failures}"),
            ("First-position verdicts A / B / tie", f"{first_choice.get('A', 0)} / {first_choice.get('B', 0)} / "
                                                   f"{first_choice.get('tie', 0)}"),
            ("Unparsable verdicts (excluded)", failures),
        ]),
        "## How to read this\n\n- The MT-Bench paper reports over 80% agreement *without ties* for strong judges "
        "such as GPT-4, about the same as between two human experts.\n- Low order consistency means the judge "
        "prefers a position rather than an answer; such a judge is unreliable even when swapping evens it out.\n"
        "- A small sample gives a wide interval: increase `--limit` for a tighter estimate.",
    ]) + "\n"
