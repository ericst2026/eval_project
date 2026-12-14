"""MT-Bench: judge prompts, parsing, order swapping, the evaluation run and resume."""

import socket

import pytest

from evalkit import paths
from evalkit.evaluations.mt_bench import MTBench
from evalkit.judges.llm_judge import LLMJudge, _unswap, _values, parse_score, parse_verdict
from evalkit.judges.prompts import load_prompts
from evalkit.judges.validation import agreement

pytestmark = pytest.mark.skipif(not (paths.RAW_DATA_DIR / "mt_bench").is_dir(), reason="MT-Bench data missing")


def test_data_is_complete():
    questions = MTBench().questions()
    assert len(questions) == 80 and all(len(q["turns"]) == 2 for q in questions)
    with_refs = [q for q in questions if q["references"]]
    assert len(with_refs) == 30 and {q["category"] for q in with_refs} == {"math", "reasoning", "coding"}


@pytest.mark.parametrize("name", sorted(load_prompts()))
def test_every_fastchat_template_can_be_filled(name):
    prompt = load_prompts()[name]
    turn = 2 if "multi-turn" in name else 1
    answers = {"": ["a1", "a2"]} if prompt.kind == "single" else {"_a": ["a1", "a2"], "_b": ["b1", "b2"]}
    references = ["r1", "r2"] if "math" in name else None
    messages = prompt.render(**_values(prompt, ["q1", "q2"], answers, turn, references))
    assert messages[1]["content"] and "{" not in messages[1]["content"].replace("{{", "")


def test_prompt_selection_matches_fastchat_names():
    judge = LLMJudge.__new__(LLMJudge)
    judge.prompts = load_prompts()
    assert judge._prompt("single", 1, None).name == "single-v1"
    assert judge._prompt("single", 2, ["r"]).name == "single-math-v1-multi-turn"
    assert judge._prompt("pairwise", 1, None).name == "pair-v2"
    assert judge._prompt("pairwise", 2, ["r"]).name == "pair-math-v1-multi-turn"


def test_parsing():
    assert parse_score("Explanation... Rating: [[7]]") == 7.0
    assert parse_score("score [8.5] given") == 8.5
    assert parse_score("no rating here") is None
    assert parse_verdict("... [[B]]") == "B" and parse_verdict("[[C]]") == "tie"
    assert parse_verdict("[[A]] or [[B]]?") is None  # ambiguous
    assert _unswap("A") == "B" and _unswap("tie") == "tie"


def test_agreement_counts_ties_correctly():
    results = [{"human": "A", "judge": "A"}, {"human": "B", "judge": "A"}, {"human": "tie", "judge": "tie"},
               {"human": "A", "judge": "tie"}, {"human": "A", "judge": None}]
    assert agreement(results, with_ties=False)["agree"] == 1 and agreement(results, with_ties=False)["n"] == 2
    assert agreement(results, with_ties=True)["agree"] == 2 and agreement(results, with_ties=True)["n"] == 4


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


@pytest.mark.skipif(not _port_free(8765), reason="port 8765 busy")
def test_mt_bench_run_and_resume_without_new_requests(tmp_path, monkeypatch):
    from evalkit.mock_server import MockServer
    from evalkit.runner import RunRequest, SubsetSpec, run_job
    from evalkit.storage import STORAGE_BACKENDS, FileStorage

    storage = FileStorage(tmp_path / "jobs")
    monkeypatch.setitem(STORAGE_BACKENDS, "tmp", lambda: storage)
    server = MockServer(port=8765).start()
    try:
        request = RunRequest(model="mock", suite="chat", judge="mock", subset=SubsetSpec("random", 4, seed=2),
                             storage="tmp")
        job_id = run_job(request)
        rows = storage.load_task_results(job_id)["mt_bench"]["rows"]
        assert rows[0]["filter"] == "all" and 1 <= rows[0]["value"] <= 10
        assert {"turn1", "turn2"} <= {r["filter"] for r in rows}
        category_rows = [r for r in rows if r["filter"].startswith("category:")]
        assert all(r["n_total"] == 10 for r in category_rows)
        records = list(storage.iter_samples(job_id, "mt_bench"))
        assert len(records) == 4 and records[0]["filters"]["turn1"]["judge"]["prompt"].startswith("single")

        # Resume after deleting the task result: everything comes from the cache.
        cache = storage.work_dir(job_id) / "mt_bench_cache.jsonl"
        lines_before = cache.read_text(encoding="utf-8").count("\n")
        job = storage.load_job(job_id)
        job["tasks"]["mt_bench"]["status"] = "running"
        storage.save_job(job)
        request.resume = job_id
        run_job(request)
        assert cache.read_text(encoding="utf-8").count("\n") == lines_before  # no new answers or judgments
    finally:
        server.stop()
