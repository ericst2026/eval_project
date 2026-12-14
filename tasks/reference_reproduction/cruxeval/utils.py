"""CRUX-O helpers: the official CRUXEval chain-of-thought output prompt and scoring.

Copied from github.com/facebookresearch/cruxeval (MIT): prompts.make_cot_output_prompt,
inference/tasks/output_prediction.postprocess_generation, evaluation/utils_general.evaluate_score.
"""

from pathlib import Path

from lm_eval.tasks.mbpp.utils import pass_at_1  # noqa: F401 - metric name only; evalkit executes the code

COT_OUTPUT_PROMPT = (
    "You are given a Python function and an assertion containing an input to the function. Complete the assertion "
    "with a literal (no unsimplified expressions, no function calls) containing the output when executing the "
    "provided code on the given input, even if the function is incorrect or incomplete. Do NOT output any extra "
    "information. Execute the program step by step before arriving at an answer, and provide the full assertion "
    "with the correct output in [ANSWER] and [/ANSWER] tags, following the examples.\n"
    "\n"
    "[PYTHON]\n"
    "def f(s):\n"
    "    s = s + s\n"
    '    return "b" + s + "a"\n'
    'assert f("hi") == ??\n'
    "[/PYTHON]\n"
    "[THOUGHT]\n"
    "Let's execute the code step by step:\n"
    "\n"
    "1. The function f is defined, which takes a single argument s.\n"
    '2. The function is called with the argument "hi", so within the function, s is initially "hi".\n'
    '3. Inside the function, s is concatenated with itself, so s becomes "hihi".\n'
    '4. The function then returns a new string that starts with "b", followed by the value of s (which is now '
    '"hihi"), and ends with "a".\n'
    '5. The return value of the function is therefore "bhihia".\n'
    "[/THOUGHT]\n"
    "[ANSWER]\n"
    'assert f("hi") == "bhihia"\n'
    "[/ANSWER]\n"
    "\n"
    "[PYTHON]\n"
    "{code}\n"
    "assert f({input}) == ??\n"
    "[/PYTHON]\n"
    "[THOUGHT]\n"
)


def cot_output_prompt(doc: dict) -> str:
    return COT_OUTPUT_PROMPT.format(code=doc["code"], input=doc["input"])


def extract_prediction(generation: str) -> str:
    """The predicted literal: text after [ANSWER], after the first "==" (official postprocessing)."""
    if "[ANSWER]" in generation:
        generation = generation.split("[ANSWER]")[1].strip()
    if "==" in generation:
        generation = generation.split("==")[1].strip()
    return generation.strip()


def build_program(doc: dict, generation: str) -> str:
    """Program that passes iff the prediction equals the true output (official evaluate_score)."""
    prediction = extract_prediction(generation)
    if f"f({doc['input']})" in prediction:  # calling f instead of predicting: rejected
        return "assert False, 'prediction calls f(input)'"
    return doc["code"] + "\nassert " + doc["output"] + " == " + prediction


def build_programs(resps, docs):
    """lm-eval `custom` filter: one program per answer."""
    return [[build_program(doc, r) for r in rs] for rs, doc in zip(resps, docs, strict=False)]


# --- CRUX-I (input prediction) ---------------------------------------------------------
# cot_input_prompt.txt = prompts.make_cot_input_prompt, byte for byte (some lines end in a space).
COT_INPUT_PROMPT = (Path(__file__).resolve().parent / "cot_input_prompt.txt").read_text(encoding="utf-8")


def cot_input_prompt(doc: dict) -> str:
    return COT_INPUT_PROMPT.replace("{code}", doc["code"]).replace("{output}", doc["output"])


def extract_input_call(generation: str) -> str:
    """The predicted call f(...): official input_prediction.postprocess_generation."""
    if "[ANSWER]" in generation:
        generation = generation.split("[ANSWER]")[1].strip()
    if "==" in generation:
        generation = generation.split("==")[0].strip()
    if "assert f" in generation:
        generation = "f" + generation.split("assert f")[1].strip()
    return generation.strip()


def build_input_program(doc: dict, generation: str) -> str:
    """Passes iff f(predicted input) gives the given output (official evaluate_score, mode input)."""
    call = extract_input_call(generation)
    if "f(" not in call:  # no call to f: counted wrong, as in the official harness
        return "assert False, 'no f(...) call in the answer'"
    return doc["code"] + "\nassert " + doc["output"] + " == " + call


def build_input_programs(resps, docs):
    """lm-eval `custom` filter: one program per answer."""
    return [[build_input_program(doc, r) for r in rs] for rs, doc in zip(resps, docs, strict=False)]
