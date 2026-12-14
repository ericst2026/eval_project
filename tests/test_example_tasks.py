"""The example benchmarks of tasks/examples/ (one per benchmark type) stay correct.

Guide: doc/development/guide/benchmark-types.html. Three kinds of checks, the same ones the
guide recommends for any new benchmark:

1. every task builds offline, with the expected request type and number of documents;
2. the dataset's own reference answers score as correct (catches a wrong extractor, a
   wrong gold field or broken tests): reference code solutions run in the real sandbox;
3. the whole suite runs end to end against the mock server and stores every metric.
"""

import importlib.util
import json
import socket
from pathlib import Path

import pytest

from evalkit import paths
from evalkit.sandbox.local_executor import run_programs
from evalkit.sandbox.settings import SandboxSettings

EXAMPLES = paths.CUSTOM_TASKS_DIR / "examples"
DATA = paths.DATA_DIR / "custom"

EXPECTED = {  # task -> (request type, documents, metrics stored for the task)
    "evalkit_example_arith": ("LL", 40, {"acc", "acc_norm"}),
    "evalkit_example_cloze": ("LL", 15, {"acc", "perplexity"}),
    "evalkit_example_ppl": ("PPL", 5, {"word_perplexity", "byte_perplexity", "bits_per_byte"}),
    "evalkit_example_arith_gen": ("GEN", 40, {"exact_match"}),
    "evalkit_example_qa": ("GEN", 20, {"exact_match", "contains"}),
    "evalkit_example_math": ("GEN", 20, {"exact_match", "answer_found"}),
    "evalkit_example_math_chat": ("GEN", 20, {"avg_at_n", "maj_at_n", "boxed_found"}),
    "evalkit_example_ifeval": ("GEN", 10, {"prompt_level_acc", "inst_level_acc"}),
    "evalkit_example_code": ("EXEC", 10, {"pass@1"}),
    "evalkit_example_code_chat": ("EXEC", 10, {"pass@1"}),
}


def _utils():
    spec = importlib.util.spec_from_file_location("examples_utils", EXAMPLES / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(name: str, split: str = "test") -> list[dict]:
    lines = (DATA / name / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_suites_plan_every_example_with_its_request_type():
    from evalkit.config import load_suite
    from evalkit.lm_eval_bridge import TaskManagers
    from evalkit.runner.plan import plan_tasks

    planned = {t.name: t for t in plan_tasks(load_suite("examples"), TaskManagers())}
    assert {n: (t.request_type, t.n_total) for n, t in planned.items()} == {
        n: e[:2] for n, e in EXPECTED.items()}
    assert planned["evalkit_example_math_chat"].repeats == 4
    assert planned["evalkit_example_code_chat"].chat_code

    chat = {t.name: t.request_type for t in plan_tasks(load_suite("examples_chat"), TaskManagers())}
    assert set(chat.values()) <= {"GEN", "EXEC"}  # a chat endpoint has no prompt logprobs


def test_reference_answers_score_as_correct():
    u = _utils()
    for doc in _rows("evalkit_example_math"):
        assert u.math_process_results(doc, [doc["solution"]]) == {"exact_match": 1, "answer_found": 1}
        boxed = f"Steps...\nSo the answer is \\boxed{{{doc['answer']}}}."
        assert u.math_chat_process_results(doc, [[boxed, boxed, "no idea", boxed]]) == {
            "avg_at_n": 0.75, "maj_at_n": 1, "boxed_found": 0.75}
    assert u.math_process_results({"answer": "16"}, ["So she pays $16.00.\n#### 16.00"])["exact_match"] == 1

    for doc in _rows("evalkit_example_qa"):
        for alias in doc["answers"]:
            assert u.qa_process_results(doc, [f"The {alias}."])["exact_match"] == 1
    assert u.qa_process_results({"answers": ["Paris"]}, ["It is Paris, of course."]) == {"exact_match": 0, "contains": 1}

    assert u.extract_code("Here:\n```python\ndef f():\n    return 1\n```\nDone.") == "def f():\n    return 1\n"


def test_instruction_checks_accept_compliant_and_reject_violating_answers():
    u = _utils()
    good = {
        0: "A warm, dark drink with a rich smell and a slightly bitter taste.",
        1: "hi sam, it is sunny and warm here today.",
        2: "A bicycle has two wheels and pedals that you push with your feet.",
        3: "The sea is wide, salty and restless under the sky.",
        4: "- Go to bed at the same time.\n- Avoid screens late.\n- Keep the room cool.",
        5: '{"city": "Paris", "country": "France"}',
        6: "Trees give shade. They clean the air. Is there anything else?",
        7: " ".join(["bread"] * 41),
        8: "- banana\n- pear\n- mango",
        9: "Rain falls when water droplets in clouds grow heavy. That is all.",
    }
    docs = {d["key"]: d for d in _rows("evalkit_example_ifeval")}
    for key, answer in good.items():
        assert u.ifeval_process_results(docs[key], [answer])["prompt_level_acc"] == 1, key
    bad = u.ifeval_process_results(docs[9], ["Rain comes from the sky."])  # 3 instructions, only the length one met
    assert bad == {"prompt_level_acc": 0, "inst_level_acc": [1, 0, 0]}
    assert u.ifeval_process_results(docs[1], [""])["prompt_level_acc"] == 0  # an empty answer follows nothing
    assert u.agg_inst_level_acc([[1, 0, 0], [1]]) == 0.5


def test_reference_code_solutions_pass_and_wrong_code_fails(tmp_path: Path):
    u = _utils()
    docs = _rows("evalkit_example_code")
    # exactly what evalkit runs: filtered answer + "\n" + doc_to_target (src/evalkit/sandbox/scoring.py)
    completion = u.build_completion_programs([[d["canonical_solution"]] for d in docs], docs)
    chat = u.build_chat_programs([[f"Sure:\n```python\n{d['prompt']}{d['canonical_solution']}```"] for d in docs], docs)
    programs = [{"id": f"{kind}:{i}", "program": f"{p[0]}\n{d['tests']}\n"}
                for kind, built in (("completion", completion), ("chat", chat))
                for i, (p, d) in enumerate(zip(built, docs))]
    programs += [{"id": f"wrong:{i}", "program": f"{d['prompt']}    return None\n\n{d['tests']}\n"}
                 for i, d in enumerate(docs)]
    results = run_programs(programs, SandboxSettings(workers=4), tmp_path)
    assert {k for k, r in results.items() if r["status"] != "passed"} == {f"wrong:{i}" for i in range(len(docs))}


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


@pytest.mark.skipif(not _port_free(8765), reason="port 8765 busy")
def test_examples_suite_runs_end_to_end_on_the_mock_server(tmp_path, monkeypatch):
    from evalkit.mock_server import MockServer
    from evalkit.runner import RunRequest, SubsetSpec, run_job
    from evalkit.storage import STORAGE_BACKENDS, FileStorage

    monkeypatch.setitem(STORAGE_BACKENDS, "tmp", lambda: FileStorage(tmp_path / "jobs"))
    storage = FileStorage(tmp_path / "jobs")
    server = MockServer(port=8765).start()
    try:
        job_id = run_job(RunRequest(model="mock", suite="examples", subset=SubsetSpec("first", 3),
                                    bootstrap_iters=0, storage="tmp"))
    finally:
        server.stop()
    job = storage.load_job(job_id)
    assert job["status"] == "finished"
    assert {n: t["status"] for n, t in job["tasks"].items()} == {n: "done" for n in EXPECTED}
    results = storage.load_task_results(job_id)
    for name, (_, _, metrics) in EXPECTED.items():
        assert {r["metric"] for r in results[name]["rows"]} == metrics, name
