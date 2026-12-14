"""SimpleQA: data, the reference grading rules, metrics, a mock run and the judge check."""

import random
import socket

import pytest

from evalkit import paths
from evalkit.evaluations.simpleqa import SimpleQA, _ratios, derived_metrics, grade_letter, grader_template
from evalkit.judges.simpleqa_check import _different_answer

pytestmark = pytest.mark.skipif(not (paths.RAW_DATA_DIR / "simpleqa").is_dir(), reason="SimpleQA data missing")


def test_data_and_template():
    rows = SimpleQA().rows()
    assert len(rows) == 4326 and all(r["problem"] and r["answer"] for r in rows)
    assert {r["answer_type"] for r in rows} == {"Date", "Person", "Number", "Place", "Other"}
    text = grader_template().format(question="Q?", target="T", predicted_answer="P")
    assert "Question: Q?" in text and "Gold target: T" in text and "Predicted answer: P" in text


def test_reference_grade_rule():
    assert grade_letter("A") == "A" and grade_letter(" C\n") == "C"
    assert grade_letter("no letter here") == "C"  # reference: no match -> NOT_ATTEMPTED
    # The reference takes the FIRST A/B/C anywhere: a chatty reply is mis-read.
    # evalkit keeps the rule (comparability) and counts non-single-letter replies.
    assert grade_letter("Based on the gold target, the grade is A") == "B"


def test_ratios_match_simple_evals_definitions():
    letters = ["A"] * 3 + ["B"] * 1 + ["C"] * 4  # correct .375, attempted .5
    given, f_score = _ratios(letters)
    assert given == pytest.approx(0.75)
    assert f_score == pytest.approx(2 * 0.75 * 0.375 / (0.75 + 0.375))
    assert _ratios(["C", "C"]) == (0.0, 0.0)  # nothing attempted -> 0, as in the reference


def test_derived_metrics_have_bootstrap_stderr():
    grades = [{"letter": letter} for letter in ["A", "B", "C", "A", "A", "B", "C", "A"] * 5]
    rows = {d["metric"]: d for d in derived_metrics(grades)}
    assert rows["simpleqa_f_score"]["stderr"] > 0 and rows["simpleqa_accuracy_given_attempted"]["n_evaluated"] == 30


def test_other_answer_probe_never_equals_gold():
    rows = [{"answer": "1926"}, {"answer": "1926"}, {"answer": "Paris"}]
    rng = random.Random(0)
    assert all(_different_answer(rows, 0, rng) == "Paris" for _ in range(20))


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


@pytest.mark.skipif(not _port_free(8765), reason="port 8765 busy")
def test_simpleqa_run_and_judge_check(tmp_path, monkeypatch):
    from evalkit.judges import make_judge
    from evalkit.judges.simpleqa_check import check_simpleqa_judge
    from evalkit.mock_server import MockServer
    from evalkit.runner import RunRequest, SubsetSpec, run_job
    from evalkit.storage import STORAGE_BACKENDS, FileStorage

    storage = FileStorage(tmp_path / "jobs")
    monkeypatch.setitem(STORAGE_BACKENDS, "tmp", lambda: storage)
    server = MockServer(port=8765).start()
    try:
        job_id = run_job(RunRequest(model="mock", suite="simpleqa", judge="mock",
                                    subset=SubsetSpec("random", 12, seed=4), storage="tmp"))
        rows = {r["metric"]: r for r in storage.load_task_results(job_id)["simpleqa"]["rows"]}
        rates = [rows[m]["value"] for m in ("simpleqa_correct", "simpleqa_incorrect", "simpleqa_not_attempted")]
        assert sum(rates) == pytest.approx(1.0)
        assert {"simpleqa_accuracy_given_attempted", "simpleqa_f_score"} <= set(rows)
        records = list(storage.iter_samples(job_id, "simpleqa"))
        assert len(records) == 12 and records[0]["filters"]["none"]["judge"]["raw"]
        assert records[0]["doc_meta"]["topic"]

        report = check_simpleqa_judge(make_judge("mock"), 5, 1, tmp_path / "check")
        assert "Probes with a known correct grade" in report.read_text(encoding="utf-8")
    finally:
        server.stop()
