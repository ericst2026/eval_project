"""Vision-language benchmarks of the Qwen3.5 model card (thinking mode, chat endpoint, images).

Data: downloaded with scripts/download_vision_benchmarks.py into data/hf/<org>/<repo>/ (pinned
revisions, evaluation splits only). Every task loads its files with the offline loader (in memory,
nothing cached) through a ``load_*`` function (``custom_dataset``), so the whole benchmark is one
task, and every image reaches lm-eval as a PIL image through ``doc_to_image``. lm-eval puts the
images before the question text in the user message (lm_eval.models.api_models.create_image_prompt).

Prompts. The card publishes only one vision prompt (MathVision: reason step by step and put the
final answer in \\boxed{}). Elsewhere these tasks use the card's "Standardize Output Format"
advice, as the text tasks in tasks/qwen35/ do:

* multiple choice: the choice letter in a JSON ``answer`` field (MC_INSTRUCTION);
* numbers / math: \\boxed{} (MATH_INSTRUCTION);
* short answers: the benchmark's own instruction where it has one (RealWorldQA, ERQA, V*),
  otherwise "Answer the question using a single word or phrase." (SHORT_INSTRUCTION, the usual
  VQA instruction).

Scoring reads only the final answer (evalkit removes the thinking block). Where the official
metric needs an LLM judge (SimpleVQA, CharXiv reasoning) the task reports a rule-based proxy
named ``*_proxy``: not comparable with the card.
"""

from __future__ import annotations

import ast
import base64
import importlib.util
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path


def hf_root() -> Path:
    """data/hf (read at call time, so tests can point evalkit.paths at a scratch folder)."""
    from evalkit import paths

    return paths.HF_DATA_DIR
SHORT_INSTRUCTION = "Answer the question using a single word or phrase."


def _qwen35():
    """Shared helpers of the text card tasks (tasks/qwen35/utils.py): MC prompt and extraction,
    \\boxed{} extraction, math equivalence. Loaded by path: both folders name their module utils."""
    spec = importlib.util.spec_from_file_location(
        "evalkit_q35_utils", Path(__file__).resolve().parents[1] / "qwen35" / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Q35 = _qwen35()
LETTERS = Q35.LETTERS
MC_INSTRUCTION = Q35.MC_INSTRUCTION
MATH_INSTRUCTION = Q35.MATH_INSTRUCTION
extract_choice = Q35.extract_choice
last_boxed = Q35.last_boxed
math_equal = Q35.math_equal
unbackspace = Q35.unbackspace


# --------------------------------------------------------------------------- loading helpers
def _parquet(repo: str, pattern: str | list[str], columns: list[str] | None = None):
    """The repo's parquet files matching ``pattern`` as one in-memory dataset (offline loader)."""
    import datasets

    data = datasets.load_dataset(repo, data_files={"test": pattern}, split="test")
    return data.select_columns(columns) if columns else data


def _dict(dataset):
    import datasets

    return datasets.DatasetDict({"test": dataset})


def _from_rows(rows: list[dict], image_columns: tuple[str, ...] = ("images",)):
    """Dataset from Python rows whose image columns hold lists of encoded image bytes."""
    import datasets

    features = {}
    for key, value in rows[0].items():
        if key in image_columns:
            features[key] = datasets.Sequence(datasets.Image())
        elif isinstance(value, bool):
            features[key] = datasets.Value("bool")
        elif isinstance(value, int):
            features[key] = datasets.Value("int64")
        elif isinstance(value, float):
            features[key] = datasets.Value("float64")
        else:
            features[key] = datasets.Value("string")
    for row in rows:
        for col in image_columns:
            row[col] = [{"bytes": b, "path": None} for b in row[col]]
    return datasets.Dataset.from_list(rows, features=datasets.Features(features))


def rgb(image):
    """lm-eval sends images as PNG: palette / CMYK / 16-bit images are converted first."""
    if image is None:
        return None
    if image.mode not in ("RGB", "RGBA", "L"):
        image = image.convert("RGBA" if "A" in image.mode or image.mode == "P" else "RGB")
    return image


def images_of(doc: dict) -> list:
    """doc_to_image for tasks whose loader put every image into ``images``."""
    return [rgb(im) for im in doc.get("images") or [] if im is not None]


def image_of(doc: dict) -> list:
    """doc_to_image for tasks with one image in ``image``."""
    return [rgb(doc["image"])] if doc.get("image") is not None else []


def _decode_b64(value: str) -> bytes:
    return base64.b64decode(value.split(",", 1)[1] if value.startswith("data:") else value)


# --------------------------------------------------------------------------- answer helpers
def final_line(text: str) -> str:
    lines = [line.strip() for line in unbackspace(text).strip().splitlines() if line.strip()]
    return lines[-1].strip("*_#` ") if lines else ""


def short_answer(text: str) -> str:
    """The final short answer: \\boxed{}, else "Answer: ...", else the last line."""
    text = unbackspace(text or "")
    boxed = last_boxed(text)
    if boxed:
        return re.sub(r"\\text\{([^}]*)\}", r"\1", boxed).strip()
    found = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*(.+)", text, flags=re.IGNORECASE)
    if found:
        return found[-1].strip().strip("*_ .")
    return final_line(text).strip(" .")


def normalise(text: str) -> str:
    text = str(text or "").lower().strip()
    text = re.sub(r"[\s]+", " ", text)
    text = re.sub(r"^(the|a|an)\s+", "", text)
    return text.strip(" .,:;!?\"'`*()[]")


NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}


def to_number(text: str) -> float | None:
    text = str(text or "").strip().lower().replace(",", "")
    if text in NUMBER_WORDS:
        return float(NUMBER_WORDS[text])
    match = re.fullmatch(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?\s*%?", text)
    if not match:
        return None
    try:
        return float(text.rstrip("%").strip())
    except ValueError:
        return None


def last_number(text: str) -> float | None:
    found = re.findall(r"[-+]?\d[\d,]*\.?\d*", str(text or ""))
    for candidate in reversed(found):
        value = to_number(candidate)
        if value is not None:
            return value
    return None


def mc_result(answer: str, n_options: int, gold_letter: str, options=None) -> dict[str, int]:
    predicted = extract_choice(answer, n_options, options)
    return {"acc": int(predicted == gold_letter), "answer_found": int(predicted is not None)}


def mc_prompt(question: str, options: list[str], hint: str | None = None) -> str:
    lines = []
    if hint and str(hint).strip() and str(hint).strip().lower() != "nan":
        lines += [f"Hint: {str(hint).strip()}", ""]
    lines += [question.strip(), ""]
    lines += [f"{LETTERS[i]}. {str(o).strip()}" for i, o in enumerate(options)]
    return "\n".join(lines) + "\n\n" + MC_INSTRUCTION


def first_result(results):
    return results[0] if results else ""


# =========================================================================== STEM and Puzzle
# --- MMMU (validation, 900 questions, 30 subjects) -------------------------------------------
MMMU_IMAGES = [f"image_{i}" for i in range(1, 8)]


def load_mmmu(**kwargs):
    data = _parquet("MMMU/MMMU", "*/validation-*.parquet")
    return _dict(data.map(_mmmu_fields, input_columns=["id", "options"]))


def _mmmu_fields(id_, options):
    return {"options_list": json.dumps(_literal_list(options)), "subject": id_.split("_", 1)[1].rsplit("_", 1)[0]}


def _literal_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    try:
        parsed = ast.literal_eval(value) if value else []
    except (ValueError, SyntaxError):
        return []
    return [str(v) for v in parsed] if isinstance(parsed, (list, tuple)) else []


def mmmu_images(doc: dict) -> list:
    return [rgb(doc[c]) for c in MMMU_IMAGES if doc.get(c) is not None]


def mmmu_doc_to_text(doc: dict) -> str:
    options = json.loads(doc["options_list"])
    if doc["question_type"] == "multiple-choice" and options:
        return mc_prompt(doc["question"], options)
    return doc["question"].strip() + "\n\n" + MATH_INSTRUCTION


def mmmu_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    answer = first_result(results)
    options = json.loads(doc["options_list"])
    if doc["question_type"] == "multiple-choice" and options:
        return mc_result(answer, len(options), str(doc["answer"]).strip(), options)
    gold = _literal_list(doc["answer"]) if str(doc["answer"]).startswith("[") else [str(doc["answer"])]
    predicted = short_answer(answer)
    return {"acc": int(any(open_answer_equal(predicted, g) for g in gold)), "answer_found": int(bool(predicted))}


def open_answer_equal(predicted: str, gold: str) -> bool:
    """MMMU open questions (after the official eval_open): numbers equal to 2 decimals, otherwise
    the normalised gold string contained in the normalised prediction, or math_verify equality."""
    p_num, g_num = last_number(predicted), to_number(gold)
    if g_num is not None:
        return p_num is not None and round(p_num, 2) == round(g_num, 2)
    if normalise(gold) and normalise(gold) in normalise(predicted):
        return True
    return math_equal(predicted, gold)


# --- MMMU-Pro (standard with 10 options; vision: the question is inside the image) -----------
def load_mmmu_pro_standard(**kwargs):
    data = _parquet("MMMU/MMMU_Pro", "standard (10 options)/*.parquet")
    return _dict(data.map(lambda o: {"options_list": json.dumps(_literal_list(o))}, input_columns=["options"]))


def load_mmmu_pro_vision(**kwargs):
    data = _parquet("MMMU/MMMU_Pro", "vision/*.parquet")
    return _dict(data.map(lambda o: {"options_list": json.dumps(_literal_list(o))}, input_columns=["options"]))


def mmmu_pro_doc_to_text(doc: dict) -> str:
    return mc_prompt(doc["question"], json.loads(doc["options_list"]))


VISION_MC = ("The image shows a multiple-choice question with its options. Read the question and the options "
             "in the image and answer the question.\n\n" + MC_INSTRUCTION)


def mmmu_pro_vision_doc_to_text(doc: dict) -> str:
    return VISION_MC


def mmmu_pro_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    options = json.loads(doc["options_list"])
    return mc_result(first_result(results), max(len(options), 1), str(doc["answer"]).strip(), options)


# --- MathVision (test, 3,040) ----------------------------------------------------------------
def load_mathvision(**kwargs):
    return _dict(_parquet("MathLLMs/MathVision", "data/test-*.parquet"))


def mathvision_images(doc: dict) -> list:
    return [rgb(doc["decoded_image"])] if doc.get("decoded_image") is not None else []


def mathvision_doc_to_text(doc: dict) -> str:
    """The card's MathVision prompt: reason step by step, final answer in \\boxed{}."""
    question = re.sub(r"<image\d*>", "", doc["question"]).strip()
    options = list(doc.get("options") or [])
    if options:
        question += "\n\nChoices: " + " ".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(options))
    return question + "\n\n" + MATH_INSTRUCTION


def mathvision_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    answer = first_result(results)
    boxed = last_boxed(unbackspace(answer))
    gold = str(doc["answer"]).strip()
    if doc.get("options") and gold in LETTERS:
        predicted = extract_choice(answer, len(doc["options"]), list(doc["options"]))
        return {"acc": int(predicted == gold), "answer_found": int(predicted is not None)}
    return {"acc": int(math_equal(boxed, gold)), "answer_found": int(boxed is not None)}


# --- MathVista (testmini, 1,000) -------------------------------------------------------------
def load_mathvista(**kwargs):
    return _dict(_parquet("AI4Math/MathVista", "data/testmini-*.parquet"))


def mathvista_images(doc: dict) -> list:
    return [rgb(doc["decoded_image"])] if doc.get("decoded_image") is not None else []


def mathvista_doc_to_text(doc: dict) -> str:
    """The official query (hint + question + choices), with the final answer in \\boxed{}."""
    return doc["query"].strip() + "\n\n" + MATH_INSTRUCTION


def mathvista_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    answer = first_result(results)
    predicted = short_answer(answer)
    gold = str(doc["answer"]).strip()
    if doc["question_type"] == "multi_choice":
        choices = list(doc.get("choices") or [])
        letter = extract_choice(answer, len(choices), choices) if choices else None
        if letter is None and re.fullmatch(r"\(?([A-Z])\)?", predicted or ""):
            letter = predicted.strip("()")
        chosen = choices[LETTERS.index(letter)] if letter and LETTERS.index(letter) < len(choices) else predicted
        return {"acc": int(normalise(chosen) == normalise(gold)), "answer_found": int(bool(predicted or letter))}
    if doc["answer_type"] in ("integer", "float"):
        value = last_number(predicted)
        target = to_number(gold)
        if value is None or target is None:
            return {"acc": 0, "answer_found": int(value is not None)}
        precision = int(doc["precision"]) if doc["answer_type"] == "float" and doc.get("precision") else 0
        return {"acc": int(round(value, precision) == round(target, precision)), "answer_found": 1}
    return {"acc": int(normalise(predicted) == normalise(gold)), "answer_found": int(bool(predicted))}


# =========================================================================== General VQA
# --- MMBench (EN dev) with circular evaluation -----------------------------------------------
def load_mmbench(**kwargs):
    """MMBench-EN dev (lmms-lab/MMBench). Circular evaluation (MMBench's official protocol): every
    question is asked once per rotation of its options and counts only if all rotations are right."""
    data = _parquet("lmms-lab/MMBench", "en/dev-*.parquet")
    rows = []
    for i, d in enumerate(data.select_columns(["index", "question", "hint", "answer", "A", "B", "C", "D",
                                               "category", "L2-category"])):
        options = [d[k] for k in "ABCD" if d[k] is not None and str(d[k]).strip() and str(d[k]) != "nan"]
        gold = "ABCD".index(d["answer"])
        for shift in range(len(options)):
            order = options[shift:] + options[:shift]
            rows.append({"row": i, "question_index": int(d["index"]), "shift": shift, "question": d["question"],
                         "hint": d["hint"] or "", "options_list": json.dumps(order),
                         "answer_letter": LETTERS[order.index(options[gold])], "category": d["category"],
                         "l2_category": d["L2-category"]})
    import datasets

    questions = datasets.Dataset.from_list(rows)
    images = data.select_columns(["image"])
    return _dict(questions.add_column("image", [None] * len(questions)).cast_column("image", images.features["image"])
                 .map(lambda r, _img=images: {"image": _img[r]["image"]}, input_columns=["row"]))


def mmbench_doc_to_text(doc: dict) -> str:
    return mc_prompt(doc["question"], json.loads(doc["options_list"]), doc.get("hint"))


def mmbench_process_results(doc: dict, results: list[str]) -> dict:
    options = json.loads(doc["options_list"])
    single = mc_result(first_result(results), len(options), doc["answer_letter"], options)
    return {"circular_acc": (doc["question_index"], single["acc"]), "acc": single["acc"],
            "answer_found": single["answer_found"]}


def circular_mean(items) -> float:
    """A question counts as right only if every rotation of its options was answered right."""
    by_question: dict[int, list[int]] = defaultdict(list)
    for question, correct in items:
        by_question[question].append(correct)
    return sum(all(v) for v in by_question.values()) / max(len(by_question), 1)


# --- MMStar (1,500) --------------------------------------------------------------------------
def load_mmstar(**kwargs):
    return _dict(_parquet("Lin-Chen/MMStar", "mmstar.parquet"))


def mmstar_doc_to_text(doc: dict) -> str:
    return doc["question"].strip() + "\n\n" + MC_INSTRUCTION


def mmstar_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    n = len(re.findall(r"(?:^|\s)[A-F][:.]", doc["question"])) or 4
    return mc_result(first_result(results), max(n, 4), str(doc["answer"]).strip())


# --- RealWorldQA (765) -----------------------------------------------------------------------
def load_realworldqa(**kwargs):
    return _dict(_parquet("xai-org/RealworldQA", "data/*.parquet"))


def realworldqa_doc_to_text(doc: dict) -> str:
    return doc["question"].strip()  # carries its own instruction ("Please answer directly with ...")


def realworldqa_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    gold = str(doc["answer"]).strip()
    answer = first_result(results)
    if re.fullmatch(r"[A-F]", gold):
        predicted = extract_choice(answer, 6) or (final_line(answer)[:1].upper() if re.fullmatch(
            r"\W*[A-F]\W*", final_line(answer)) else None)
        return {"acc": int(predicted == gold), "answer_found": int(predicted is not None)}
    predicted = short_answer(answer)
    if to_number(gold) is not None:
        return {"acc": int(last_number(predicted) == to_number(gold)), "answer_found": int(bool(predicted))}
    return {"acc": int(normalise(predicted) == normalise(gold)), "answer_found": int(bool(predicted))}


# --- HallusionBench (951 questions with an image + 178 without) ------------------------------
def load_hallusionbench(**kwargs):
    import datasets

    with_image = _parquet("lmms-lab/HallusionBench", "data/image-*.parquet")
    without = _parquet("lmms-lab/HallusionBench", "data/non_image-*.parquet")
    if "image" not in without.column_names:
        without = without.add_column("image", [None] * len(without)).cast_column("image", with_image.features["image"])
    without = without.cast(with_image.features)
    return _dict(datasets.concatenate_datasets([with_image, without]))


def hallusion_doc_to_text(doc: dict) -> str:
    return doc["question"].strip() + "\nAnswer with yes or no."


def _yes_no(text: str) -> int | None:
    answer = normalise(short_answer(text))
    words = re.findall(r"\b(yes|no)\b", answer) or re.findall(r"\b(yes|no)\b", normalise(final_line(text)))
    return None if not words else int(words[-1] == "yes")


def hallusion_process_results(doc: dict, results: list[str]) -> dict:
    predicted = _yes_no(first_result(results))
    correct = int(predicted is not None and predicted == int(doc["gt_answer"]))
    question_key = f"{doc['category']}|{doc['subcategory']}|{doc['set_id']}|{doc['question_id']}"
    figure_key = f"{doc['category']}|{doc['subcategory']}|{doc['set_id']}|{doc['figure_id']}"
    return {"aAcc": correct, "qAcc": (question_key, correct), "fAcc": (figure_key, correct),
            "answer_found": int(predicted is not None)}


def all_correct_mean(items) -> float:
    """Pairs (group, correct): the share of groups whose questions are all right (qAcc / fAcc)."""
    groups: dict[str, list[int]] = defaultdict(list)
    for key, correct in items:
        groups[key].append(correct)
    return sum(all(v) for v in groups.values()) / max(len(groups), 1)


# --- SimpleVQA (2,025; Chinese + English) ----------------------------------------------------
def load_simplevqa(**kwargs):
    data = _parquet("m-a-p/SimpleVQA", "test.parquet")
    rows = []
    for d in data:
        row = {k: ("" if v is None else v) for k, v in d.items() if k != "image"}
        row["data_id"] = int(d["data_id"])
        row["images"] = [_decode_b64(d["image"])] if d.get("image") else []
        rows.append(row)
    return _dict(_from_rows(rows))


def simplevqa_doc_to_text(doc: dict) -> str:
    instruction = "请用一个词或短语回答。" if doc.get("language") == "CN" else SHORT_INSTRUCTION
    return doc["question"].strip() + "\n" + instruction


def simplevqa_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    """PROXY only: SimpleVQA is officially graded by an LLM judge (correct / incorrect / not
    attempted). Here: the normalised gold answer appears in the normalised final answer."""
    predicted = normalise(short_answer(first_result(results)))
    gold = normalise(doc["answer"])
    return {"match_proxy": int(bool(gold) and gold in predicted), "answer_found": int(bool(predicted))}


# =========================================================================== Text recognition and documents
# --- OCRBench (1,000), official scoring -------------------------------------------------------
def load_ocrbench(**kwargs):
    return _dict(_parquet("echo840/OCRBench", "data/*.parquet"))


def ocrbench_doc_to_text(doc: dict) -> str:
    return doc["question"].strip()


def ocrbench_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    """Official OCRBench rule: a gold answer is contained in the final answer, case-insensitive;
    for handwritten math (HME100k) with all spaces removed."""
    predicted = short_answer(first_result(results)) or ""
    hits = 0
    for gold in _literal_list(doc["answer"]) if isinstance(doc["answer"], str) else list(doc["answer"]):
        if doc["dataset"] == "HME100k":
            hit = re.sub(r"\s+", "", str(gold)) in re.sub(r"\s+", "", predicted)
        else:
            hit = str(gold).lower().strip().replace("\n", " ") in predicted.lower().replace("\n", " ")
        hits = hits or int(hit)
    return {"acc": hits, "answer_found": int(bool(predicted))}


# --- CharXiv reasoning questions (validation, 1,000) ------------------------------------------
def load_charxiv(**kwargs):
    return _dict(_parquet("princeton-nlp/CharXiv", "val.parquet"))


def charxiv_doc_to_text(doc: dict) -> str:
    return doc["reasoning_q"].strip() + "\n\nPut your final answer within \\boxed{}."


def charxiv_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    """PROXY only: CharXiv reasoning answers are officially graded by an LLM judge. Here: equal
    as numbers, or equal / contained after normalisation."""
    predicted = short_answer(first_result(results))
    gold = str(doc["reasoning_a"])
    if to_number(gold) is not None:
        match = last_number(predicted) is not None and abs(last_number(predicted) - to_number(gold)) < 1e-6
    else:
        match = normalise(predicted) == normalise(gold) or (len(normalise(gold)) > 2
                                                           and normalise(gold) in normalise(predicted))
    return {"match_proxy": int(match), "answer_found": int(bool(predicted))}


# --- AI2D (test, 3,088) ----------------------------------------------------------------------
def load_ai2d(**kwargs):
    return _dict(_parquet("lmms-lab/ai2d", "data/test-*.parquet"))


def ai2d_doc_to_text(doc: dict) -> str:
    return mc_prompt(doc["question"], list(doc["options"]))


def ai2d_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    return mc_result(first_result(results), len(doc["options"]), LETTERS[int(doc["answer"])], list(doc["options"]))


# =========================================================================== Spatial intelligence
# --- CountBench (540) ------------------------------------------------------------------------
def load_countbench(**kwargs):
    return _dict(_parquet("nielsr/countbench", "data/*.parquet"))


def countbench_doc_to_text(doc: dict) -> str:
    return (f'The image is described by the caption: "{doc["text"].strip()}"\n'
            "How many of the objects that the caption counts are in the image? "
            "Put the number within \\boxed{}.")


def countbench_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    predicted = short_answer(first_result(results))
    value = to_number(predicted) if to_number(predicted) is not None else last_number(predicted)
    return {"acc": int(value is not None and int(value) == int(doc["number"])), "answer_found": int(value is not None)}


# --- EmbSpatial-Bench (3,640) ----------------------------------------------------------------
def load_embspatial(**kwargs):
    data = _parquet("FlagEval/EmbSpatial-Bench", "data/*.parquet")
    return _dict(data.remove_columns([c for c in ("image_base64", "objects") if c in data.column_names]))


def embspatial_doc_to_text(doc: dict) -> str:
    return mc_prompt(doc["question"], list(doc["answer_options"]))


def embspatial_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    options = list(doc["answer_options"])
    return mc_result(first_result(results), len(options), LETTERS[int(doc["answer"])], options)


# --- RefSpatial-Bench (location 100, placement 100, unseen 77) --------------------------------
def load_refspatial(**kwargs):
    import datasets

    parts = []
    for split in ("location", "placement", "unseen"):
        part = _parquet("BAAI/RefSpatial-Bench", f"data/{split}-*.parquet")
        parts.append(part.map(lambda _, s=split: {"subset": s}, input_columns=["id"]))
    return _dict(datasets.concatenate_datasets(parts))


def refspatial_doc_to_text(doc: dict) -> str:
    return f"{doc['prompt'].strip()} {doc['suffix'].strip()}"  # the benchmark's own answer format


def parse_points(text: str) -> list[tuple[float, float]]:
    """(x, y) pairs from the final answer; [x1, y1, x2, y2] boxes count as their centre."""
    text = unbackspace(text or "")
    boxes = re.findall(r"\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]", text)
    if boxes:
        x1, y1, x2, y2 = (float(v) for v in boxes[-1])
        return [((x1 + x2) / 2, (y1 + y2) / 2)]
    return [(float(x), float(y)) for x, y in re.findall(r"\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)", text)]


def relative(points, scale_hint: float = 1.0):
    """Points as fractions of width / height. The prompt asks for 0..1; a model trained on Qwen-VL's
    0..1000 grid may answer on that grid instead: values above 1 are read as /1000."""
    if points and max(max(abs(x), abs(y)) for x, y in points) > 1.0:
        return [(x / 1000.0, y / 1000.0) for x, y in points]
    return [(x * scale_hint, y * scale_hint) for x, y in points]


def refspatial_process_results(doc: dict, results: list[str]) -> dict[str, float]:
    """Official metric: the share of predicted points that fall inside the target mask."""
    points = relative(parse_points(final_answer_region(first_result(results))))
    mask = doc["mask"].convert("L")
    width, height = mask.size
    inside = [mask.getpixel((min(int(x * width), width - 1), min(int(y * height), height - 1))) > 0
              for x, y in points if 0 <= x <= 1 and 0 <= y <= 1]
    score = sum(inside) / len(points) if points else 0.0
    return {"acc": score, "answer_found": int(bool(points))}


def final_answer_region(text: str) -> str:
    """The part of the answer to parse coordinates from: the last line holding any, else all."""
    lines = [line for line in unbackspace(text or "").splitlines() if re.search(r"\(\s*[-\d.]+\s*,", line)
             or re.search(r"\[\s*[-\d.]+\s*,", line)]
    return lines[-1] if lines else (text or "")


# --- ERQA (400) ------------------------------------------------------------------------------
def load_erqa(**kwargs):
    return _dict(_parquet("FlagEval/ERQA", "data/*.parquet"))


def erqa_doc_to_text(doc: dict) -> str:
    return doc["question"].strip()  # choices and instruction ("answer directly with only the letter") included


def erqa_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    answer = first_result(results)
    predicted = extract_choice(answer, 6)
    return {"acc": int(predicted == str(doc["answer"]).strip()), "answer_found": int(predicted is not None)}


# =========================================================================== Visual agent
# --- ScreenSpot (1,272): GUI grounding --------------------------------------------------------
def load_screenspot(**kwargs):
    return _dict(_parquet("rootsautomation/ScreenSpot", "data/*.parquet"))


def screenspot_doc_to_text(doc: dict) -> str:
    return (f'This is a screenshot. Where should I click to: "{doc["instruction"].strip()}"?\n'
            "Answer with the click point as (x, y), where x and y are relative coordinates from 0 to 1000 "
            "(0, 0 is the top-left corner and 1000, 1000 the bottom-right corner).")


def screenspot_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    """The click point lies inside the target element's box (bbox: x1, y1, x2, y2 as fractions)."""
    points = parse_points(final_answer_region(first_result(results)))
    if not points:
        return {"acc": 0, "answer_found": 0}
    x, y = points[-1]
    if max(abs(x), abs(y)) > 1.0:  # the requested 0..1000 grid
        x, y = x / 1000.0, y / 1000.0
    x1, y1, x2, y2 = doc["bbox"]
    return {"acc": int(x1 <= x <= x2 and y1 <= y <= y2), "answer_found": 1}


# =========================================================================== Tool calling (without tools)
# --- V* Bench (191) --------------------------------------------------------------------------
def load_vstar(**kwargs):
    root = hf_root() / "craigwu" / "vstar_bench"
    rows = []
    with open(root / "test_questions.jsonl", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            rows.append({"question_id": str(q["question_id"]), "category": q["category"], "text": q["text"],
                         "label": q["label"], "images": [(root / q["image"]).read_bytes()]})
    return _dict(_from_rows(rows))


def vstar_doc_to_text(doc: dict) -> str:
    return doc["text"].strip()  # options and "Answer with the option's letter" included


def vstar_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    n = len(re.findall(r"^\([A-F]\)", doc["text"], flags=re.MULTILINE)) or 4
    return mc_result(first_result(results), n, str(doc["label"]).strip())


# =========================================================================== Medical VQA
# --- SLAKE (English test questions, 1,061) ----------------------------------------------------
def load_slake(**kwargs):
    root = hf_root() / "BoKelvin" / "SLAKE"
    questions = [q for q in json.loads((root / "test.json").read_text(encoding="utf-8")) if q["q_lang"] == "en"]
    rows = []
    with zipfile.ZipFile(root / "imgs.zip") as archive:
        names = {n.split("imgs/", 1)[-1]: n for n in archive.namelist()
                 if not n.endswith("/") and not n.startswith("__MACOSX")}  # imgs/xmlab102/source.jpg
        for q in questions:
            rows.append({"qid": int(q["qid"]), "question": q["question"], "answer": str(q["answer"]),
                         "answer_type": q["answer_type"], "modality": q.get("modality", ""),
                         "location": q.get("location", ""), "content_type": q.get("content_type", ""),
                         "images": [archive.read(names[q["img_name"]])]})
    return _dict(_from_rows(rows))


def slake_doc_to_text(doc: dict) -> str:
    return doc["question"].strip() + "\n" + SHORT_INSTRUCTION


def slake_process_results(doc: dict, results: list[str]) -> dict[str, float]:
    predicted = normalise(short_answer(first_result(results)))
    gold = normalise(doc["answer"])
    exact = int(predicted == gold)
    tokens = set(gold.split())
    recall = len(tokens & set(predicted.split())) / len(tokens) if tokens else 0.0
    return {"acc": exact, "open_recall": recall if doc["answer_type"] == "OPEN" else float(exact),
            "answer_found": int(bool(predicted))}


# --- MedXpertQA, multimodal subset (test, 2,000) ----------------------------------------------
def load_medxpertqa_mm(**kwargs):
    root = hf_root() / "TsinghuaC3I" / "MedXpertQA"
    rows = []
    with zipfile.ZipFile(root / "images.zip") as archive:
        names = {Path(n).name: n for n in archive.namelist()
                 if not n.endswith("/") and not n.startswith("__MACOSX")}  # images/MM-0-a.jpeg
        with open(root / "MM" / "test.jsonl", encoding="utf-8") as f:
            for line in f:
                q = json.loads(line)
                rows.append({"id": q["id"], "question": q["question"], "label": q["label"],
                             "options_list": json.dumps([q["options"][k] for k in sorted(q["options"])]),
                             "medical_task": q.get("medical_task", ""), "body_system": q.get("body_system", ""),
                             "question_type": q.get("question_type", ""),
                             "images": [archive.read(names[Path(name).name]) for name in q.get("images", [])]})
    return _dict(_from_rows(rows))


def medxpertqa_doc_to_text(doc: dict) -> str:
    return doc["question"].strip() + "\n\n" + MC_INSTRUCTION  # the question lists its answer choices


def medxpertqa_process_results(doc: dict, results: list[str]) -> dict[str, int]:
    options = json.loads(doc["options_list"])
    return mc_result(first_result(results), len(options), doc["label"], options)
