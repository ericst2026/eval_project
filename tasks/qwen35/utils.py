"""Chat-model (thinking) versions of the knowledge benchmarks on the Qwen3.5 model card.

The card publishes no evaluation prompts. It does give its "Standardize Output Format"
advice, which these tasks follow (huggingface.co/Qwen/Qwen3.5-4B, Best Practices 3):

* Multiple-choice questions: "Add the following JSON structure to the prompt to standardize
  responses: 'Please show your choice in the `answer` field with only the choice letter,
  e.g., `"answer": "C"`.'"
* Math problems: "Include 'Please reason step by step, and put your final answer within
  \\boxed{}.' in the prompt."

Scoring reads only the final answer (evalkit removes the thinking block before scoring).
"""

from __future__ import annotations

import ast
import re

from lm_eval.tasks.mbpp.utils import pass_at_1  # noqa: F401 - metric name only; evalkit executes the code

MC_INSTRUCTION = 'Please show your choice in the `answer` field with only the choice letter, e.g., `"answer": "C"`.'
MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
LETTERS = "ABCDEFGHIJKLMNOP"


# --- multiple choice -------------------------------------------------------------------------
def mc_prompt(question: str, options: list[str]) -> str:
    lines = [question.strip(), ""]
    lines += [f"{LETTERS[i]}. {str(o).strip()}" for i, o in enumerate(options)]
    return "\n".join(lines) + "\n\n" + MC_INSTRUCTION


def unbackspace(text: str) -> str:
    """The model sometimes emits a backspace character (U+0008) for the two characters "\\b"
    (a JSON-escape slip): "\\x08oxed{C}" is meant as "\\boxed{C}" (seen in run 1, 2026-11-26)."""
    return (text or "").replace("\x08", "\\b")


def extract_choice(answer: str, n_options: int, options: list[str] | None = None) -> str | None:
    """The chosen letter: the JSON `answer` field first, then common phrasings and \\boxed{},
    then the last line when it is only a letter or restates one option ("B. Personal values")."""
    valid = LETTERS[:n_options]
    text = unbackspace(answer)
    patterns = [
        rf'"answer"\s*:\s*"\s*\(?([{valid}])\)?\s*"',                     # "answer": "C"
        rf"'answer'\s*:\s*'\s*\(?([{valid}])\)?\s*'",                     # 'answer': 'C'
        rf"answer\W{{0,4}}(?:is|:)\W{{0,6}}\(?([{valid}])\)?(?![A-Za-z])",  # The answer is (C) / Answer: C
        rf"答案\W{{0,4}}[:：]\W{{0,4}}\(?([{valid}])\)?(?![A-Za-z])",        # “答案”: “B” (C-Eval)
        rf"\\boxed\{{\s*[\"'(]?([{valid}])[\"')]?\s*\}}",                  # \boxed{C}, \boxed{"C"}
    ]
    for pattern in patterns:
        found = re.findall(pattern, text, flags=re.IGNORECASE if pattern.startswith("answer") else 0)
        if found:
            return found[-1].upper()
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return None
    last = lines[-1].strip("*_#` ")
    bare = re.fullmatch(rf"\W*([{valid}])\W*", last)
    if bare:
        return bare.group(1)
    restated = re.fullmatch(rf"\(?([{valid}])[.):]\s+(.+)", last)
    if restated and options:
        option = str(options[LETTERS.index(restated.group(1))]).strip()
        if option and restated.group(2).strip("*_ .").startswith(option[:40].rstrip(" .")):
            return restated.group(1)
    return None


def mc_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    predicted = extract_choice(results[0], len(doc["options"]), doc["options"])
    return {"acc": int(predicted == doc["answer_letter"]), "answer_found": int(predicted is not None)}


def mc_doc_to_text(doc: dict) -> str:
    return mc_prompt(doc["question"], doc["options"])


def _options(value) -> list[str]:
    return list(ast.literal_eval(value)) if isinstance(value, str) else list(value)


# MMLU-Pro (TIGER-Lab/MMLU-Pro): question, options (up to 10), answer (letter)
def process_mmlu_pro(dataset):
    return dataset.map(lambda d: {"options": [o for o in d["options"] if str(o).strip() not in ("", "N/A")],
                                  "answer_letter": d["answer"]})


# MMLU-Redux (edinburgh-dawg): question, choices, answer (index), error_type; label-verified only
def process_mmlu_redux(dataset):
    dataset = dataset.filter(lambda d: d["error_type"] == "ok")
    return dataset.map(lambda d: {"options": _options(d["choices"]), "answer_letter": LETTERS[int(d["answer"])]})


# C-Eval (ceval/ceval-exam, val split): question, A, B, C, D, answer (letter)
def process_ceval(dataset):
    return dataset.map(lambda d: {"options": [d["A"], d["B"], d["C"], d["D"]], "answer_letter": d["answer"]})


# --- math (HMMT) -------------------------------------------------------------------------
def math_doc_to_text(doc: dict) -> str:
    return doc["problem"].strip() + "\n\n" + MATH_INSTRUCTION


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (balanced braces)."""
    text = unbackspace(text)
    start = text.rfind("\\boxed")
    if start < 0:
        return None
    i = text.find("{", start)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j].strip()
    return None


def _normalise(s: str) -> str:
    s = re.sub(r"\\(?:text|mathrm|textbf)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\left", "").replace("\\right", "")
    s = s.replace("$", "").replace("\\!", "").replace("\\,", "").replace(" ", "").rstrip(".")
    return s


def math_equal(predicted: str | None, gold: str) -> bool:
    """Same answer: identical after normalisation, or equal for math_verify (symbolic)."""
    if not predicted:
        return False
    if _normalise(predicted) == _normalise(gold):
        return True
    from math_verify import parse, verify

    try:
        return bool(verify(parse("$" + gold + "$"), parse("$" + predicted + "$")))
    except Exception:  # noqa: BLE001 - unparsable answer counts as wrong
        return False


def math_process_results(doc: dict, results: list[str]) -> dict[str, float]:
    """Mean correctness over the sampled answers (avg@n, as MathArena reports HMMT)."""
    if results and isinstance(results[0], list):  # take_first_k passes the doc's answers as one list
        results = results[0]
    scores = [int(math_equal(last_boxed(r or ""), str(doc["answer"]))) for r in results]
    return {"avg_at_n": sum(scores) / len(scores), "boxed_found": sum(last_boxed(r or "") is not None
                                                                     for r in results) / len(results)}


# --- SuperGPQA, official 0-shot prompt and extraction (github.com/SuperGPQA/SuperGPQA) --------
def _supergpqa_official():
    """The official extraction helpers (tasks/reference_reproduction/supergpqa/utils.py)."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "reference_reproduction" / "supergpqa" / "utils.py"
    spec = importlib.util.spec_from_file_location("evalkit_supergpqa_official", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_SGPQA = None


def _sgpqa():
    global _SGPQA
    if _SGPQA is None:
        _SGPQA = _supergpqa_official()
    return _SGPQA


def supergpqa_doc_to_text(doc: dict) -> str:
    """config/prompt/zero-shot.yaml filled as infer/data_loader.py does."""
    from pathlib import Path

    import yaml

    template = yaml.safe_load((Path(__file__).resolve().parent / "supergpqa_zero_shot_prompt.yaml")
                              .read_text(encoding="utf-8"))["prompt_format"][0]
    question = doc["question"] + "\n" + "\n".join(f"{chr(65 + i)}) {o}" for i, o in enumerate(doc["options"]))
    return template.format(question)


def supergpqa_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    """Official zero-shot extraction (eval.py, mode 'zero-shot'): label, else option text."""
    m = _sgpqa()
    response = results[0] or ""
    predicted = m.extract_option_labels(response) or m._by_content(response, doc["options"])
    return {"acc": int(predicted is not None and predicted.upper() == doc["answer_letter"]),
            "answer_found": int(predicted is not None)}


# --- LongBench v2, official harness (github.com/THUDM/LongBench, pred.py + prompts/0shot.txt) --
LONGBENCH_MAX_LEN = 120000  # config/model2maxlen.json: 120,000 tokens for every 128K-context model


def _longbench_template() -> str:
    from pathlib import Path

    return (Path(__file__).resolve().parent / "longbench_v2_0shot.txt").read_text(encoding="utf-8")


def _qwen35_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        from pathlib import Path

        from transformers import AutoTokenizer

        folder = Path(__file__).resolve().parents[2] / "data" / "tokenizers" / "Qwen" / "Qwen3.5-4B"
        _TOKENIZER = AutoTokenizer.from_pretrained(str(folder))
    return _TOKENIZER


_TOKENIZER = None


def longbench_prompt(doc: dict) -> str:
    """Filled 0-shot template, truncated as pred.query_llm does: first + last max_len/2 tokens."""
    choices = list(doc["choices"])
    prompt = (_longbench_template().replace("$DOC$", doc["context"].strip()).replace("$Q$", doc["question"].strip())
              .replace("$C_A$", choices[0].strip()).replace("$C_B$", choices[1].strip())
              .replace("$C_C$", choices[2].strip()).replace("$C_D$", choices[3].strip()))
    tokenizer = _qwen35_tokenizer()
    # Speed only: the result keeps the first and last 60,000 tokens, which lie far inside the
    # first / last 1,000,000 characters (a token is never 16+ characters on average), so the
    # middle can be dropped before tokenising multi-megabyte contexts. Same kept tokens.
    keep = 1_000_000
    if len(prompt) > 2 * keep:
        prompt = prompt[:keep] + prompt[-keep:]
    ids = tokenizer.encode(prompt)
    if len(ids) > LONGBENCH_MAX_LEN:
        ids = ids[:LONGBENCH_MAX_LEN // 2] + ids[-LONGBENCH_MAX_LEN // 2:]
        prompt = tokenizer.decode(ids, skip_special_tokens=True)
    return prompt


def _build_longbench(dataset):
    return dataset.map(lambda d: {"prompt": longbench_prompt(d), "answer_letter": "ABCD"[int(d["answer"])]},
                       remove_columns=["context"])


def process_longbench(dataset):
    """Prompt built once per document (tokenising multi-megabyte contexts is slow); gold as a letter.
    evalkit builds a task several times per job, so the result is reused in memory within the
    process (evalkit.process_memo); the key covers the data, the template and the truncation."""
    import hashlib

    try:
        from evalkit.process_memo import memoized
    except ImportError:  # plain lm-eval without evalkit
        return _build_longbench(dataset)
    template = hashlib.sha256(_longbench_template().encode("utf-8")).hexdigest()
    return memoized(dataset, ("longbench_v2", LONGBENCH_MAX_LEN, template), _build_longbench)


def longbench_extract(response: str) -> str | None:
    """pred.extract_answer, verbatim."""
    response = (response or "").replace("*", "")
    match = re.search(r"The correct answer is \(([A-D])\)", response)
    if match:
        return match.group(1)
    match = re.search(r"The correct answer is ([A-D])", response)
    return match.group(1) if match else None


def longbench_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    predicted = longbench_extract(results[0])
    return {"acc": int(predicted == doc["answer_letter"]), "answer_found": int(predicted is not None)}


# --- all subjects as ONE task ------------------------------------------------------------------
# One task per subject would run the subjects one after another, each waiting for its slowest
# thinking answer; one task keeps every question in flight. Scores are the same (the subject
# scores were combined weighted by question count). `subject` stays in every record.
def _subjects(repo: str) -> list[str]:
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "data" / "hf" / repo
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


REDUX_COLUMNS = ("question", "choices", "answer", "error_type")
CEVAL_COLUMNS = ("question", "A", "B", "C", "D", "answer")


def _all_subjects(repo: str, split: str, columns: tuple[str, ...]):
    """Every subject's split in one dataset. Only the columns the task uses are kept: unused ones
    (MMLU-Redux `correct_answer`, `potential_reason`) have different types in different subjects."""
    import datasets

    parts = []
    for subject in _subjects(repo):
        part = datasets.load_dataset(repo, subject, split=split)
        part = part.select_columns(list(columns)).map(lambda d, s=subject: {"subject": s})
        parts.append(part.cast(parts[0].features) if parts else part)
    return datasets.DatasetDict({"test": datasets.concatenate_datasets(parts)})


def load_mmlu_redux_2(**kwargs):
    return _all_subjects("edinburgh-dawg/mmlu-redux-2.0", "test", REDUX_COLUMNS)


def load_mmlu_redux_1(**kwargs):
    return _all_subjects("edinburgh-dawg/mmlu-redux", "test", REDUX_COLUMNS)


def load_ceval_val(**kwargs):
    return _all_subjects("ceval/ceval-exam", "val", CEVAL_COLUMNS)


# --- IFBench (allenai/IFBench_test), official checkers vendored in tasks/qwen35/ifbench ----------
def _ifbench_lib():
    import sys
    from pathlib import Path

    folder = str(Path(__file__).resolve().parent)  # makes `import ifbench` find tasks/qwen35/ifbench
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from ifbench import evaluation_lib

    return evaluation_lib


def _as_list(value):
    return list(ast.literal_eval(value)) if isinstance(value, str) else list(value)


def ifbench_process_results(doc: dict, results: list[str]) -> dict:
    """run_eval.py's strict and loose checks; prompt- and instruction-level accuracy (as IFEval)."""
    lib = _ifbench_lib()
    response = results[0] or ""
    kwargs = [dict(k) for k in _as_list(doc["kwargs"])]
    inp = lib.InputExample(key=doc["key"], instruction_id_list=_as_list(doc["instruction_id_list"]),
                           prompt=doc["prompt"], kwargs=kwargs)
    strict = lib.test_instruction_following_strict(inp, {doc["prompt"]: response})
    loose = lib.test_instruction_following_loose(inp, {doc["prompt"]: response})
    return {"prompt_level_strict_acc": int(strict.follow_all_instructions),
            "inst_level_strict_acc": strict.follow_instruction_list,
            "prompt_level_loose_acc": int(loose.follow_all_instructions),
            "inst_level_loose_acc": loose.follow_instruction_list}


def agg_inst_level_acc(items) -> float:
    flat = [x for sub in items for x in sub]
    return sum(flat) / len(flat)


# --- LiveCodeBench v6 (livecodebench/code_generation_lite test6.jsonl) ----------------------
# Official prompt (lcb_runner/prompts/code_generation.py: SYSTEM_MESSAGE_GENERIC + generic
# template), code = last fenced block (lcb_runner/utils/extraction_utils.extract_code), tests run
# by tasks/qwen35/lcb_harness.py (port of the official testing_util). Window: contest dates
# 2025-02-01 .. 2025-05-01 (Qwen's "LiveCodeBench v6 (25.02-25.05)"); this release ends in April.
LCB_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and "
              "will generate a correct Python program that matches the specification and passes all tests.")
LCB_WITH_STARTER = ("You will use the following starter code to write the solution to the problem and enclose "
                    "your code within delimiters.")
LCB_WITHOUT_STARTER = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not "
                       "directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure "
                       "that when the python program runs, it reads the inputs, runs the algorithm and writes "
                       "output to STDOUT.")
LCB_START, LCB_END = "2025-02-01", "2025-05-01"


class _StringsOnlyUnpickler:
    """pickle.loads for the private tests, refusing every global: the payload is one JSON string,
    so nothing but str/bytes/list/dict/number opcodes is needed; anything else raises."""

    @staticmethod
    def loads(data: bytes):
        import io
        import pickle

        class Restricted(pickle.Unpickler):
            def find_class(self, module, name):  # noqa: ARG002 - always refused
                raise pickle.UnpicklingError(f"global {module}.{name} refused")

        return Restricted(io.BytesIO(data)).load()


def _lcb_private_tests(value: str) -> list:
    import base64
    import json
    import zlib

    try:
        return json.loads(value)
    except Exception:  # noqa: BLE001 - compressed form
        return json.loads(_StringsOnlyUnpickler.loads(zlib.decompress(base64.b64decode(value.encode("utf-8")))))


def load_livecodebench_v6(**kwargs):
    import json
    from pathlib import Path

    import datasets

    path = Path(__file__).resolve().parents[2] / "data" / "hf" / "livecodebench" / "code_generation_lite"
    path = path / "test6.jsonl"
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            if not (LCB_START <= p["contest_date"][:10] < LCB_END):
                continue
            tests = json.loads(p["public_test_cases"]) + _lcb_private_tests(p["private_test_cases"])
            fn_name = json.loads(p["metadata"] or "{}").get("func_name")
            rows.append({"question_id": p["question_id"], "question_title": p["question_title"],
                         "question_content": p["question_content"], "starter_code": p["starter_code"],
                         "platform": p["platform"], "difficulty": p["difficulty"], "contest_date": p["contest_date"],
                         "tests": json.dumps({"inputs": [t["input"] for t in tests],
                                              "outputs": [t["output"] for t in tests], "fn_name": fn_name})})
    return datasets.DatasetDict({"test": datasets.Dataset.from_list(rows)})


def lcb_doc_to_text(doc: dict) -> str:
    prompt = f"### Question:\n{doc['question_content']}\n\n"
    if doc["starter_code"]:
        prompt += f"### Format: {LCB_WITH_STARTER}\n```python\n{doc['starter_code']}\n```\n\n"
    else:
        prompt += f"### Format: {LCB_WITHOUT_STARTER}\n```python\n# YOUR CODE HERE\n```\n\n"
    return prompt + "### Answer: (use the provided format with backticks)\n\n"


def lcb_extract_code(output: str) -> str:
    lines = (output or "").split("\n")
    fence = [i for i, line in enumerate(lines) if "```" in line]
    return "" if len(fence) < 2 else "\n".join(lines[fence[-2] + 1:fence[-1]])


def _lcb_harness() -> str:
    from pathlib import Path

    return (Path(__file__).resolve().parent / "lcb_harness.py").read_text(encoding="utf-8")


def lcb_build_program(doc: dict, output: str) -> str:
    import json

    return (_lcb_harness() + "\n\nSOLUTION = " + json.dumps(lcb_extract_code(output)) + "\nTESTS = json.loads("
            + json.dumps(doc["tests"]) + ")\nmain(SOLUTION, TESTS)\n")


def lcb_build_programs(resps, docs):
    """lm-eval `custom` filter: one program per answer (evalkit runs it in its sandbox)."""
    return [[lcb_build_program(doc, r) for r in rs] for rs, doc in zip(resps, docs, strict=False)]
