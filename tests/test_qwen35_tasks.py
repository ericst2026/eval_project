"""Qwen3.5 model-card tasks (tasks/qwen35): answer extraction and data decoding."""

import base64
import importlib.util
import json
import pickle
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def u():
    pytest.importorskip("lm_eval")
    from evalkit.compat import install_math_verify_fix

    install_math_verify_fix()  # as at run time (math_verify's process-based timeout fails on Windows)
    spec = importlib.util.spec_from_file_location("q35_utils", ROOT / "tasks" / "qwen35" / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mc_extraction_reads_the_cards_answer_field(u):
    assert u.extract_choice('Reasoning...\n\n`answer`: "E"', 10) == "E"            # the model's usual form
    assert u.extract_choice('```json\n{"answer": "H"}\n```', 10) == "H"
    assert u.extract_choice('**answer**: "C"', 4) == "C"
    assert u.extract_choice("The answer is (B).", 4) == "B"
    assert u.extract_choice("D", 4) == "D"
    assert u.extract_choice('"answer": "J"', 4) is None                            # not one of 4 options
    assert u.extract_choice("I think it is probably one of them.", 4) is None
    assert u.extract_choice('`answer`: "B"\n...\n`answer`: "C"', 4) == "C"         # last one wins


def test_mc_extraction_handles_forms_seen_in_run_1(u):
    # all from the 2026-11-26 run: clear final answers the first extractor missed
    assert u.extract_choice("matches.\n\n\x08oxed{H}", 10) == "H"                   # backspace for "\b"
    assert u.extract_choice('**Choice:** A\n\n\x08oxed{"A"}', 4) == "A"            # quoted letter
    assert u.extract_choice("Therefore ...\n\n**B**", 4) == "B"                    # lone bold letter
    assert u.extract_choice("“答案”: “B”", 4) == "B"                                # C-Eval, full-width
    options = ["Conditional programs, such as X", "Other", "More", "Last"]
    assert u.extract_choice("...\n\nA. Conditional programs, such as X", 4, options) == "A"
    assert u.extract_choice("...\n\n**B. Other**", 4, options) == "B"
    assert u.extract_choice("...\n\nA. Something else entirely", 4, options) is None  # not a restatement
    assert u.extract_choice('`answer`: "AC"', 4) is None                           # two letters: no choice
    assert u.extract_choice("The options are A. x and B. y", 4) is None


def test_mc_prompt_ends_with_the_cards_instruction(u):
    prompt = u.mc_prompt("Q?", ["x", "y"])
    assert prompt.startswith("Q?\n\nA. x\nB. y\n\n") and prompt.endswith(u.MC_INSTRUCTION)


def test_math_boxed_answer_and_equality(u):
    assert u.last_boxed("so \\boxed{\\frac{1}{2}} then \\boxed{\\dfrac{3}{4}}") == "\\dfrac{3}{4}"
    assert u.last_boxed("no box") is None
    assert u.last_boxed("so \x08oxed{\\frac{1}{576}}") == "\\frac{1}{576}"       # backspace for "\b"
    assert u.math_equal("\\dfrac{3}{4}", "\\frac{3}{4}") and u.math_equal("103", "103")
    assert not u.math_equal("104", "103") and not u.math_equal(None, "1")
    scores = u.math_process_results({"answer": "103"}, [["\\boxed{103}", "\\boxed{7}", "x", "\\boxed{103}"]])
    assert scores == {"avg_at_n": 0.5, "boxed_found": 0.75}                     # nested list from take_first_k


def test_longbench_extraction_is_the_official_one(u):
    assert u.longbench_extract("**The correct answer is (C)**") == "C"
    assert u.longbench_extract("The correct answer is B.") == "B"
    assert u.longbench_extract("I choose C") is None


def test_livecodebench_code_and_private_tests(u):
    assert u.lcb_extract_code("text\n```python\nx = 1\n```\nmore\n```python\nprint(2)\n```\n") == "print(2)"
    assert u.lcb_extract_code("no code") == ""
    tests = [{"input": "1\n", "output": "2\n", "testtype": "stdin"}]
    packed = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode()
    assert u._lcb_private_tests(packed) == tests


def test_livecodebench_refuses_pickled_objects(u):
    class Evil:
        def __reduce__(self):
            return (print, ("pwned",))

    packed = base64.b64encode(zlib.compress(pickle.dumps(Evil()))).decode()
    with pytest.raises(pickle.UnpicklingError):
        u._lcb_private_tests(packed)
