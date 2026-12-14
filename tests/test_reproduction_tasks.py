"""Tasks fixed while reproducing published Qwen3 / Qwen2.5 scores (2026-11-24)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gsm8k_numbers_are_compared_as_numbers():
    pytest.importorskip("lm_eval")
    utils = _load(ROOT / "tasks" / "reference_reproduction" / "utils.py", "repro_utils")
    c = utils.canonical_number
    assert c("$16.00.") == "16" and c("16") == "16" and c("1,234.50") == "1234.5"
    assert c("-3") == "-3" and c("0.50") == "0.5" and c("12.") == "12"
    assert c("[invalid]") == "[invalid]" and c("47/3") == "47/3"       # not a plain number: unchanged
    assert utils.canonical_numbers([["$16.00."], ["7"]], None) == [["16"], ["7"]]


def test_mmlu_redux_v1_keeps_only_label_verified_questions():
    datasets = pytest.importorskip("datasets")
    utils = _load(ROOT / "tasks" / "mmlu_redux" / "utils.py", "redux_utils")
    rows = datasets.Dataset.from_list([{"error_type": "ok"}, {"error_type": "wrong_groundtruth"},
                                       {"error_type": "ok"}])
    assert len(utils.label_verified(rows)) == 2


def test_redux_task_files_are_consistent():
    folder = ROOT / "tasks" / "mmlu_redux"
    for variant, count in (("evalkit_mmlu_redux_v1_", 30), ("evalkit_mmlu_redux_all_", 57)):
        files = sorted(folder.glob(f"{variant}*.yaml"))
        assert len(files) == count
        for f in files:
            text = f.read_text(encoding="utf-8")
            assert "\\n\\n\"" in text                                     # escaped newlines in the header
            assert f"samples: !function utils.dev_{f.stem[len(variant):]}" in text
    template = (folder / "_template_yaml").read_text(encoding="utf-8")
    assert 'doc_to_text: "{{question.strip()}}\\nA. ' in template        # one option per line, as lm-eval mmlu


def test_save_to_disk_folder_wins_over_exported_copies(tmp_path):
    """edinburgh-dawg/mmlu-redux has test.csv next to the typed .arrow: the CSV turned lists into strings."""
    from evalkit import offline

    folder = tmp_path / "subject"
    folder.mkdir()
    for name in ("data-00000-of-00001.arrow", "dataset_info.json", "state.json", "test.csv"):
        (folder / name).write_text("x", encoding="utf-8")
    assert [p.name for p in offline._data_files_under(folder)] == ["data-00000-of-00001.arrow"]
    (folder / "dataset_info.json").unlink()       # a plain folder: every data file counts again
    assert {p.name for p in offline._data_files_under(folder)} == {"data-00000-of-00001.arrow", "test.csv"}


def test_evalplus_mbpp_tasks_use_the_right_tests():
    """lm-eval's mbpp_plus runs MBPP's base asserts only; EvalPlus MBPP+ needs the `test` field."""
    folder = ROOT / "tasks" / "reference_reproduction"
    plus = (folder / "mbpp_plus_plus_tests.yaml").read_text(encoding="utf-8")
    base = (folder / "mbpp_plus_base_tests.yaml").read_text(encoding="utf-8")
    assert "{{test}}{% endif %}" in plus and "test_list" not in plus.split("doc_to_target")[1].split("\n")[0]
    assert "{{test_list | join(" in base
    for text in (plus, base):
        assert "{% for line in test_imports %}" in text          # e.g. "import math" before the tests
        assert '- "[BEGIN]"' in text and '- "[END]"' in text     # the model's own 0-shot end markers
    for suite in ("qwen3_base_report", "qwen25_base_report"):
        text = (ROOT / "configs" / "suites" / f"{suite}.yaml").read_text(encoding="utf-8")
        assert "{name: mbpp_plus," not in text and "evalkit_mbpp_plus," in text


def test_cruxeval_output_scoring_keeps_string_literals():
    """lm-eval stripped the quotes of string answers ("xa" -> xa: NameError); the official check keeps them."""
    pytest.importorskip("lm_eval")
    m = _load(ROOT / "tasks" / "reference_reproduction" / "cruxeval" / "utils.py", "crux_utils")
    doc = {"code": "def f(s):\n    return s + 'a'", "input": '"x"', "output": "'xa'"}
    assert m.build_program(doc, '...\n[/THOUGHT]\n[ANSWER]\nassert f("x") == "xa"\n').endswith("assert 'xa' == \"xa\"")
    assert m.build_program(doc, '[ANSWER]\nassert f("x") == f("x")').startswith("assert False")   # calling f: rejected
    assert m.cot_output_prompt(doc).endswith('assert f("x") == ??\n[/PYTHON]\n[THOUGHT]\n')


def test_supergpqa_extraction_follows_the_official_harness():
    pytest.importorskip("yaml")
    m = _load(ROOT / "tasks" / "reference_reproduction" / "supergpqa" / "utils.py", "sgpqa_utils")
    options = ["10", "40", "6", "25"]
    assert m.extract_answer("The lenses add up, so 4.\nAnswer: H.\n\n", options) == "H"
    assert m.extract_answer("We compute it. The answer is (B).", options) == "B"
    assert m.extract_answer("Answer: C.\nQuestion: next one\nAnswer: A.", options) == "C"    # cut at the next question
    prompt = m.doc_to_text({"question": "Q?", "options": ["x", "y"]})
    assert prompt.count("Answer: Let's think step by step.") == 6
    assert prompt.endswith("Q?\nA) x\nB) y\n\nAnswer: Let's think step by step. \n")


def test_cruxeval_input_scoring_follows_the_official_harness():
    pytest.importorskip("lm_eval")
    m = _load(ROOT / "tasks" / "reference_reproduction" / "cruxeval" / "utils.py", "crux_utils_in")
    doc = {"code": "def f(x):\n    return x + 1", "output": "17"}
    assert m.extract_input_call("thinking\n[ANSWER]\nassert f(16) == 17\n") == "f(16)"
    assert m.build_input_program(doc, "[ANSWER]\nassert f(16) == 17").endswith("assert 17 == f(16)")
    assert m.build_input_program(doc, "[ANSWER]\n16").startswith("assert False")    # no f(...) call: wrong
    assert m.cot_input_prompt(doc).endswith("assert f(??) == 17\n[/PYTHON]\n[THOUGHT]\n")
