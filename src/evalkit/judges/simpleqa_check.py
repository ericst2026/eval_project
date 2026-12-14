"""Self-check of a SimpleQA grader on answers whose correct grade is known.

SimpleQA ships no human-labelled grading set, so we build three probes per
sampled question, each with a known correct grade:

* the gold answer itself                    -> must be CORRECT (A)
* "I don't know."                           -> must be NOT_ATTEMPTED (C)
* the gold answer of a DIFFERENT question   -> must be INCORRECT (B)

The report shows how often the judge grades each probe correctly (Wilson 95%
interval) and how often its reply is not a single bare letter (the reference
parser takes the first A/B/C anywhere, so chatty replies are risky).
This is a sanity check, not a substitute for human labels: it cannot catch
mistakes on hard cases such as partially correct or hedged answers.
User guide: doc/user-guide/simpleqa.html#checking-the-judge.
"""

from __future__ import annotations

import random
from pathlib import Path

from evalkit.evaluations.simpleqa import JUDGE_MAX_TOKENS, JUDGE_TEMPERATURE, SimpleQA, grade_letter, grader_template
from evalkit.evaluations.simpleqa import prompt_version as simpleqa_prompt_version
from evalkit.judges.llm_judge import LLMJudge
from evalkit.reports.markdown import save_report, table
from evalkit.stats import wilson_interval

ABSTENTION = "I don't know."
PROBES = (("gold answer", "A"), ("abstention", "C"), ("other question's answer", "B"))


def check_simpleqa_judge(judge: LLMJudge, limit: int, seed: int, out_dir: Path) -> Path:
    """Run the three probes on ``limit`` random questions; write a report."""
    rows = SimpleQA().rows()
    rng = random.Random(seed)
    sample = rng.sample(range(len(rows)), min(limit, len(rows)))
    template = grader_template()
    jobs = []
    for i in sample:
        other = _different_answer(rows, i, rng)
        for (probe, expected), answer in zip(PROBES, (rows[i]["answer"], ABSTENTION, other), strict=True):
            prompt = template.format(question=rows[i]["problem"], target=rows[i]["answer"], predicted_answer=answer)
            jobs.append((probe, expected, prompt))
    replies = judge.client.map(
        lambda job: judge.client.chat([{"role": "user", "content": job[2]}], JUDGE_TEMPERATURE, JUDGE_MAX_TOKENS).text,
        jobs)
    results = [{"probe": p, "expected": e, "got": grade_letter(r), "single_letter": r.strip() in ("A", "B", "C")}
               for (p, e, _), r in zip(jobs, replies, strict=True)]
    name = f"simpleqa_judge_check_{judge.profile.name}_n{len(sample)}_seed{seed}"
    return save_report(_render(judge, results, len(sample), seed), out_dir, name, "SimpleQA judge check")


def _different_answer(rows: list[dict], index: int, rng: random.Random) -> str:
    """The answer of another question that differs from this one's gold answer
    (many answers are years, so a random pick can coincide)."""
    gold = rows[index]["answer"].strip().lower()
    while True:
        other = rows[rng.randrange(len(rows))]["answer"]
        if other.strip().lower() != gold:
            return other


def _render(judge: LLMJudge, results: list[dict], n_questions: int, seed: int) -> str:
    rows = []
    for probe, expected in PROBES:
        subset = [r for r in results if r["probe"] == probe]
        right = sum(r["got"] == expected for r in subset)
        low, high = wilson_interval(right, len(subset))
        rows.append((probe, f"{expected} ({ {'A': 'CORRECT', 'B': 'INCORRECT', 'C': 'NOT_ATTEMPTED'}[expected]})",
                     len(subset), f"{right / len(subset):.1%} [{low:.1%}, {high:.1%}]" if subset else "n/a"))
    chatty = sum(not r["single_letter"] for r in results)
    return "\n\n".join([
        f"# SimpleQA judge check: `{judge.profile.name}`",
        f"Judge `{judge.profile.served_model_name}`, grader `{simpleqa_prompt_version()}`, temperature "
        f"{JUDGE_TEMPERATURE}. {n_questions} random questions (seed {seed}), three probes each.",
        "## Probes with a known correct grade\n\n" + table(["Probe", "Correct grade", "Probes", "Judge right (95% CI)"],
                                                         rows),
        f"## Reply format\n\n{chatty} of {len(results)} replies were not a single bare letter. The reference parser "
        "takes the first A, B or C anywhere in the reply, so such replies can be mis-read.",
        "## How to read this\n\n- A usable grader should be right on nearly all of these easy probes; anything "
        "clearly below 95% means SimpleQA scores from this judge are unreliable.\n- Passing does not prove the "
        "grader handles hard cases (partially correct, hedged or differently formatted answers); spot-check the "
        "stored judge replies of a real run as well.",
    ]) + "\n"
