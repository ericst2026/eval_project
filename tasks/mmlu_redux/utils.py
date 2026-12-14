"""Few-shot examples of evalkit_mmlu_redux: MMLU's dev questions of the same subject.

MMLU-Redux has no dev split. lm-eval's `mmlu` takes its examples from cais/mmlu's
dev split (5 per subject, in order); these functions return exactly those, so both
tasks see the same prompt. One function per subject (lm-eval calls them without
arguments): ``dev_<subject>``.
"""

from functools import lru_cache

SUBJECTS = (
    "abstract_algebra",
    "anatomy",
    "astronomy",
    "business_ethics",
    "clinical_knowledge",
    "college_biology",
    "college_chemistry",
    "college_computer_science",
    "college_mathematics",
    "college_medicine",
    "college_physics",
    "computer_security",
    "conceptual_physics",
    "econometrics",
    "electrical_engineering",
    "elementary_mathematics",
    "formal_logic",
    "global_facts",
    "high_school_biology",
    "high_school_chemistry",
    "high_school_computer_science",
    "high_school_european_history",
    "high_school_geography",
    "high_school_government_and_politics",
    "high_school_macroeconomics",
    "high_school_mathematics",
    "high_school_microeconomics",
    "high_school_physics",
    "high_school_psychology",
    "high_school_statistics",
    "high_school_us_history",
    "high_school_world_history",
    "human_aging",
    "human_sexuality",
    "international_law",
    "jurisprudence",
    "logical_fallacies",
    "machine_learning",
    "management",
    "marketing",
    "medical_genetics",
    "miscellaneous",
    "moral_disputes",
    "moral_scenarios",
    "nutrition",
    "philosophy",
    "prehistory",
    "professional_accounting",
    "professional_law",
    "professional_medicine",
    "professional_psychology",
    "public_relations",
    "security_studies",
    "sociology",
    "us_foreign_policy",
    "virology",
    "world_religions",
)


@lru_cache(maxsize=None)
def dev_examples(subject: str) -> list[dict]:
    """cais/mmlu dev questions of one subject (loaded from data/ by evalkit's offline loader)."""
    import datasets

    rows = datasets.load_dataset("cais/mmlu", subject, split="dev")
    return [{"question": r["question"], "choices": r["choices"], "answer": r["answer"]} for r in rows]


def _make(subject: str):
    def examples() -> list[dict]:
        return dev_examples(subject)

    examples.__name__ = f"dev_{subject}"
    return examples


for _subject in SUBJECTS:
    globals()[f"dev_{_subject}"] = _make(_subject)


def label_verified(dataset):
    """Only the questions whose MMLU label the MMLU-Redux annotators verified as correct."""
    return dataset.filter(lambda doc: doc["error_type"] == "ok")
