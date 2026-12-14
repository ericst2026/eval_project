"""Vision-language tasks (tasks/vision): loaders, prompts, images and scoring on small fake copies
of every benchmark (same file layout and columns as the real downloads), plus one job end to end
against the mock server with images in the chat messages."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import socket
import zipfile
from pathlib import Path

import pytest

from evalkit import offline, paths

TASKS_DIR = Path(__file__).resolve().parents[1] / "tasks" / "vision"
ALL_TASKS = sorted(p.stem for p in TASKS_DIR.glob("*.yaml"))


def _png(colour="red", size=(8, 8), mode="RGB") -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new(mode, size, colour).save(buf, "PNG")
    return buf.getvalue()


def _mask() -> bytes:
    """8x8 mask: the right half is the target."""
    from PIL import Image

    image = Image.new("L", (8, 8), 0)
    for x in range(4, 8):
        for y in range(8):
            image.putpixel((x, y), 255)
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def _write(root: Path, rel: str, rows: list[dict], images: tuple[str, ...] = (), image_lists: tuple[str, ...] = ()):
    import datasets

    features = {}
    for key, value in rows[0].items():
        if key in images:
            features[key] = datasets.Image()
        elif key in image_lists:
            features[key] = datasets.Sequence(datasets.Image())
        elif isinstance(value, list):
            features[key] = datasets.Sequence(datasets.Value("float64" if value and isinstance(value[0], float)
                                                              else "string"))
        elif isinstance(value, int):
            features[key] = datasets.Value("int64")
        elif isinstance(value, float):
            features[key] = datasets.Value("float64")
        else:
            features[key] = datasets.Value("string")
    for row in rows:
        for key in images:
            row[key] = None if row[key] is None else {"bytes": row[key], "path": None}
        for key in image_lists:
            row[key] = [{"bytes": b, "path": None} for b in row[key]]
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    datasets.Dataset.from_list(rows, features=datasets.Features(features)).to_parquet(str(path))


def build_fake_hf(root: Path) -> None:
    img = _png()
    mmmu_cols = {f"image_{i}": None for i in range(2, 8)}
    _write(root, "MMMU/MMMU/Accounting/validation-00000-of-00001.parquet", [
        {"id": "validation_Accounting_1", "question": "<image 1> Cost?", "options": "['$6', '$7', '$8', '$9']",
         "explanation": "", "image_1": img, **mmmu_cols, "img_type": "['Tables']", "answer": "B",
         "topic_difficulty": "Medium", "question_type": "multiple-choice", "subfield": "Managerial"},
        {"id": "validation_Accounting_2", "question": "<image 1> Value?", "options": "[]", "explanation": "",
         "image_1": img, **mmmu_cols, "img_type": "['Tables']", "answer": "3.5", "topic_difficulty": "Hard",
         "question_type": "open", "subfield": "Financial"}], images=tuple(f"image_{i}" for i in range(1, 8)))
    ten = str([f"opt{i}" for i in range(10)])
    _write(root, "MMMU/MMMU_Pro/standard (10 options)/test-00000-of-00001.parquet", [
        {"id": "test_History_1", "question": "Trend in <image 1>?", "options": ten, "explanation": "?",
         "image_1": img, **mmmu_cols, "img_type": "['Diagrams']", "answer": "B", "topic_difficulty": "Medium",
         "subject": "History"}], images=tuple(f"image_{i}" for i in range(1, 8)))
    _write(root, "MMMU/MMMU_Pro/vision/test-00000-of-00001.parquet", [
        {"id": "test_History_1", "image": img, "options": ten, "answer": "J", "subject": "History"}], images=("image",))
    _write(root, "MathLLMs/MathVision/data/test-00000-of-00001-abc.parquet", [
        {"id": "1", "question": "Which number?\n<image1>", "options": [], "image": "images/1.jpg",
         "decoded_image": img, "answer": "60", "solution": "", "level": 2, "subject": "arithmetic"},
        {"id": "2", "question": "Which bike?\n<image1>", "options": ["A", "B", "C", "D", "E"], "image": "images/2.jpg",
         "decoded_image": img, "answer": "A", "solution": "", "level": 2, "subject": "arithmetic"}],
        images=("decoded_image",))
    _write(root, "AI4Math/MathVista/data/testmini-00000-of-00001-abc.parquet", [
        {"pid": "1", "question": "q", "image": "images/1.jpg", "decoded_image": img, "choices": [], "unit": "",
         "precision": 1.0, "answer": "1.2", "question_type": "free_form", "answer_type": "float",
         "query": "Hint: one decimal.\nQuestion: q"},
        {"pid": "2", "question": "q2", "image": "images/2.jpg", "decoded_image": img, "choices": ["red", "blue"],
         "unit": "", "precision": 0.0, "answer": "blue", "question_type": "multi_choice", "answer_type": "text",
         "query": "Hint: choose.\nQuestion: q2\nChoices:\n(A) red\n(B) blue"}], images=("decoded_image",))
    _write(root, "lmms-lab/MMBench/en/dev-00000-of-00001.parquet", [
        {"index": 241, "question": "Which?", "hint": "A passage.", "answer": "B", "A": "x", "B": "y", "C": "z",
         "D": "nan", "category": "c", "image": img, "source": "s", "L2-category": "l2", "comment": "",
         "split": "dev"}], images=("image",))
    _write(root, "Lin-Chen/MMStar/mmstar.parquet", [
        {"index": 0, "question": "Which?\nOptions: A: a, B: b, C: c, D: d", "image": img, "answer": "A",
         "category": "coarse perception", "l2_category": "scene"}], images=("image",))
    _write(root, "xai-org/RealworldQA/data/test-00000-of-00001.parquet", [
        {"image": img, "question": "Smallest?\nA. right\nB. left\nC. middle\nPlease answer directly with a single "
         "letter.", "answer": "C"},
        {"image": img, "question": "Closer?\nPlease answer directly with a single word or number.", "answer": "Yes"}],
        images=("image",))
    hb = {"category": "VS", "subcategory": "chart", "visual_input": "1", "set_id": "0", "figure_id": "1",
          "sample_note": "n", "gt_answer_details": "d", "filename": "f.png"}
    _write(root, "lmms-lab/HallusionBench/data/image-00000-of-00001.parquet", [
        {**hb, "question_id": "0", "question": "Is China first?", "gt_answer": "0", "image": img},
        {**hb, "question_id": "1", "question": "Is Switzerland first?", "gt_answer": "1", "image": img}],
        images=("image",))
    _write(root, "lmms-lab/HallusionBench/data/non_image-00000-of-00001.parquet", [
        {**hb, "visual_input": "0", "figure_id": "0", "question_id": "0", "question": "Is it?", "gt_answer": "1",
         "image": None}], images=("image",))
    _write(root, "m-a-p/SimpleVQA/test.parquet", [
        {"data_id": 0, "image": base64.b64encode(img).decode(), "image_description": "", "language": "EN",
         "question": "What is this?", "answer": "Eiffel Tower", "original_category": "c", "source": "s",
         "atomic_question": "a", "atomic_fact": "f", "vqa_category": "{}"}])
    _write(root, "echo840/OCRBench/data/test-00000-of-00001.parquet", [
        {"dataset": "IIIT5K", "question": "what is written in the image?", "question_type": "Regular",
         "answer": ["CENTRE"], "image": img},
        {"dataset": "HME100k", "question": "formula?", "question_type": "HME", "answer": ["a + b"], "image": img}],
        images=("image",))
    _write(root, "princeton-nlp/CharXiv/val.parquet", [
        {"image": img, "category": "cs", "year": "20", "reasoning_q": "Which model?", "reasoning_a": "Joint-CNN",
         "reasoning_a_type": 1},
        {"image": img, "category": "cs", "year": "20", "reasoning_q": "How many?", "reasoning_a": "7",
         "reasoning_a_type": 2}], images=("image",))
    _write(root, "lmms-lab/ai2d/data/test-00000-of-00001.parquet", [
        {"question": "which is dairy", "options": ["c", "D", "b", "a"], "answer": "1", "image": img}],
        images=("image",))
    _write(root, "nielsr/countbench/data/train-00000-of-00001-abc.parquet", [
        {"image_url": "http://x", "text": "three light bulbs", "number": 3, "image": img}], images=("image",))
    _write(root, "FlagEval/EmbSpatial-Bench/data/test-00000-of-00001.parquet", [
        {"data_source": "mp3d", "scene_id": "s", "question_id": "mp3d_0", "question": "Closest?", "relation": "close",
         "image": img, "answer_options": ["table", "towel", "door", "basket"], "answer": 3,
         "image_base64": "xx"}], images=("image",))
    for split in ("location", "placement", "unseen"):
        _write(root, f"BAAI/RefSpatial-Bench/data/{split}-00000-of-00001.parquet", [
            {"id": 0, "image": img, "mask": _mask(), "object": "the box", "prompt": "Please point out the box.",
             "suffix": "Your answer should be formatted as a list of tuples, i.e. [(x1, y1)]. The coordinates should "
             "be between 0 and 1.", "step": 1}], images=("image", "mask"))
    _write(root, "FlagEval/ERQA/data/test-00000-of-00001.parquet", [
        {"question_id": "ERQA_1", "question": "What happens? Choices: A. x. B. y. C. z. D. w. Please answer directly "
         "with only the letter of the correct option and nothing else.", "question_type": "Trajectory",
         "answer": "A", "visual_indices": ["0"], "images": [img, _png("blue")]}], image_lists=("images",))
    _write(root, "rootsautomation/ScreenSpot/data/test-00000-of-00001.parquet", [
        {"file_name": "pc_1.png", "bbox": [0.9, 0.1, 1.0, 0.2], "instruction": "close", "data_type": "icon",
         "data_source": "windows", "image": img}], images=("image",))
    vstar = root / "craigwu" / "vstar_bench"
    (vstar / "direct_attributes").mkdir(parents=True)
    (vstar / "direct_attributes" / "sa_1.jpg").write_bytes(img)
    (vstar / "test_questions.jsonl").write_text(json.dumps(
        {"image": "direct_attributes/sa_1.jpg", "text": "Material?\n(A) rubber\n(B) cotton\n(C) kevlar\n(D) leather\n"
         "Answer with the option's letter from the given choices directly.", "category": "direct_attributes",
         "question_id": "0", "label": "A"}) + "\n", encoding="utf-8")
    slake = root / "BoKelvin" / "SLAKE"
    slake.mkdir(parents=True)
    (slake / "test.json").write_text(json.dumps([
        {"img_id": 102, "img_name": "xmlab102/source.jpg", "question": "Which modality?", "answer": "CT",
         "q_lang": "en", "location": "Lung", "modality": "CT", "answer_type": "OPEN", "qid": 1,
         "content_type": "Modality"},
        {"img_id": 102, "img_name": "xmlab102/source.jpg", "question": "Is it normal?", "answer": "No",
         "q_lang": "en", "location": "Lung", "modality": "CT", "answer_type": "CLOSED", "qid": 2,
         "content_type": "Abnormal"},
        {"img_id": 102, "img_name": "xmlab102/source.jpg", "question": "哪种?", "answer": "CT", "q_lang": "zh",
         "location": "Lung", "modality": "CT", "answer_type": "OPEN", "qid": 3, "content_type": "Modality"}]),
        encoding="utf-8")
    with zipfile.ZipFile(slake / "imgs.zip", "w") as z:
        z.writestr("imgs/xmlab102/source.jpg", img)
        z.writestr("__MACOSX/imgs/xmlab102/._source.jpg", b"junk")
    med = root / "TsinghuaC3I" / "MedXpertQA"
    (med / "MM").mkdir(parents=True)
    (med / "MM" / "test.jsonl").write_text(json.dumps(
        {"id": "MM-0", "question": "Which step?\nAnswer Choices: (A) a (B) b (C) c (D) d (E) e",
         "options": {"A": "a", "B": "b", "C": "c", "D": "d", "E": "e"}, "label": "A",
         "images": ["MM-0-a.jpeg", "MM-0-b.jpeg"], "medical_task": "Treatment", "body_system": "Skeletal",
         "question_type": "Reasoning"}) + "\n", encoding="utf-8")
    with zipfile.ZipFile(med / "images.zip", "w") as z:
        z.writestr("images/MM-0-a.jpeg", img)
        z.writestr("images/MM-0-b.jpeg", _png("green"))


@pytest.fixture(scope="module")
def fake_hf(tmp_path_factory):
    root = tmp_path_factory.mktemp("hf")
    build_fake_hf(root)
    mp = pytest.MonkeyPatch()
    mp.setattr(paths, "HF_DATA_DIR", root)
    mp.setattr(paths, "CONVERTED_DATA_DIR", root / "_none")
    offline.install()
    yield root
    mp.undo()


@pytest.fixture(scope="module")
def u():
    spec = importlib.util.spec_from_file_location("vision_utils", TASKS_DIR / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built(fake_hf):
    """Every vision task built by lm-eval from its YAML, on the fake data."""
    from lm_eval.tasks import TaskManager, get_task_dict

    manager = TaskManager(include_path=[str(TASKS_DIR)])
    return get_task_dict([f"evalkit_vl_{name}" for name in ALL_TASKS], manager)


def test_every_task_builds_with_images_and_a_prompt(built):
    assert len(built) == len(ALL_TASKS) == 21
    for name, task in built.items():
        docs = list(task.eval_docs)
        assert docs, name
        for doc in docs:
            text = task.doc_to_text(doc)
            assert isinstance(text, str) and text.strip(), name
            images = task.doc_to_image(doc)
            assert isinstance(images, list), name
            assert all(hasattr(im, "save") for im in images), name
        assert task.MULTIMODAL, name


def test_image_counts_and_filters(built):
    docs = {n: list(t.eval_docs) for n, t in built.items()}
    t = built["evalkit_vl_erqa"]
    assert len(t.doc_to_image(docs["evalkit_vl_erqa"][0])) == 2
    assert len(built["evalkit_vl_medxpertqa_mm"].doc_to_image(docs["evalkit_vl_medxpertqa_mm"][0])) == 2
    assert len(docs["evalkit_vl_slake"]) == 2                      # English questions only
    assert len(docs["evalkit_vl_hallusionbench"]) == 3             # with + without image
    no_image = [d for d in docs["evalkit_vl_hallusionbench"] if d["visual_input"] == "0"][0]
    assert built["evalkit_vl_hallusionbench"].doc_to_image(no_image) == []
    assert len(docs["evalkit_vl_mmbench_en_dev"]) == 3             # 3 options -> 3 rotations
    assert len(docs["evalkit_vl_refspatial"]) == 3


def _score(built, task_name, doc_index, answer):
    task = built[task_name]
    doc = list(task.eval_docs)[doc_index]
    return task.process_results(doc, [answer])


def test_scoring_right_and_wrong_answers(built):
    s = lambda *a: _score(built, *a)  # noqa: E731
    assert s("evalkit_vl_mmmu", 0, '"answer": "B"')["acc"] == 1
    assert s("evalkit_vl_mmmu", 0, '"answer": "C"')["acc"] == 0
    assert s("evalkit_vl_mmmu", 1, "so \\boxed{3.50}")["acc"] == 1
    assert s("evalkit_vl_mmmu_pro_standard", 0, '"answer": "B"')["acc"] == 1
    assert s("evalkit_vl_mmmu_pro_vision", 0, '"answer": "J"')["acc"] == 1
    assert s("evalkit_vl_mathvision", 0, "\\boxed{60}")["acc"] == 1
    assert s("evalkit_vl_mathvision", 1, "\\boxed{A}")["acc"] == 1
    assert s("evalkit_vl_mathvista", 0, "\\boxed{1.2}")["acc"] == 1
    assert s("evalkit_vl_mathvista", 0, "\\boxed{1.3}")["acc"] == 0
    assert s("evalkit_vl_mathvista", 1, "\\boxed{B}")["acc"] == 1
    assert s("evalkit_vl_mmstar", 0, '"answer": "A"')["acc"] == 1
    assert s("evalkit_vl_realworldqa", 0, "C")["acc"] == 1
    assert s("evalkit_vl_realworldqa", 1, "Yes")["acc"] == 1
    assert s("evalkit_vl_realworldqa", 1, "No")["acc"] == 0
    assert s("evalkit_vl_hallusionbench", 0, "No")["aAcc"] == 1
    assert s("evalkit_vl_simplevqa", 0, "It is the Eiffel Tower.")["match_proxy"] == 1
    assert s("evalkit_vl_ocrbench", 0, "The text reads centre")["acc"] == 1
    assert s("evalkit_vl_ocrbench", 1, "a+b")["acc"] == 1
    assert s("evalkit_vl_charxiv_reasoning", 1, "\\boxed{7}")["match_proxy"] == 1
    assert s("evalkit_vl_ai2d", 0, '"answer": "B"')["acc"] == 1
    assert s("evalkit_vl_countbench", 0, "\\boxed{3}")["acc"] == 1
    assert s("evalkit_vl_countbench", 0, "\\boxed{three}")["acc"] == 1
    assert s("evalkit_vl_embspatial", 0, '"answer": "D"')["acc"] == 1
    assert s("evalkit_vl_refspatial", 0, "[(0.75, 0.5)]")["acc"] == 1.0
    assert s("evalkit_vl_refspatial", 0, "[(0.25, 0.5)]")["acc"] == 0.0
    assert s("evalkit_vl_refspatial", 0, "[(750, 500)]")["acc"] == 1.0   # Qwen-VL 0..1000 grid
    assert s("evalkit_vl_erqa", 0, "A")["acc"] == 1
    assert s("evalkit_vl_screenspot", 0, "(950, 150)")["acc"] == 1
    assert s("evalkit_vl_screenspot", 0, "(500, 500)")["acc"] == 0
    assert s("evalkit_vl_vstar", 0, "(A)")["acc"] == 1
    assert s("evalkit_vl_slake", 0, "CT")["acc"] == 1
    assert s("evalkit_vl_medxpertqa_mm", 0, '"answer": "A"')["acc"] == 1


def test_mmbench_circular_counts_a_question_only_if_all_rotations_are_right(built, u):
    task = built["evalkit_vl_mmbench_en_dev"]
    docs = list(task.eval_docs)
    right = [task.process_results(d, [f'"answer": "{d["answer_letter"]}"'])["circular_acc"] for d in docs]
    assert u.circular_mean(right) == 1.0
    one_wrong = right[:-1] + [(right[-1][0], 0)]
    assert u.circular_mean(one_wrong) == 0.0


def test_hallusion_question_and_figure_accuracy(u):
    items = [("q1", 1), ("q1", 0), ("q2", 1)]
    assert u.all_correct_mean(items) == 0.5


def test_coordinate_parsing(u):
    assert u.parse_points("click (12.5, 40)") == [(12.5, 40.0)]
    assert u.parse_points("[100, 200, 300, 400]") == [(200.0, 300.0)]
    assert u.relative([(500, 250)]) == [(0.5, 0.25)]


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


@pytest.mark.skipif(not _port_free(8766), reason="port 8766 busy")
def test_image_job_end_to_end_against_the_mock_server(fake_hf, tmp_path, monkeypatch):
    """A text-only profile is refused; a vision profile sends the images inside the chat messages
    and stores records (prompt without images, latency joined from the request log)."""
    from evalkit.errors import ConfigError
    from evalkit.mock_server import MockServer
    from evalkit.runner import RunRequest, run_job
    from evalkit.storage import STORAGE_BACKENDS, FileStorage

    monkeypatch.setitem(STORAGE_BACKENDS, "tmp", lambda: FileStorage(tmp_path / "jobs"))
    profile = tmp_path / "mock-vl.yaml"
    profile.write_text("name: mock-vl\nbackend: vllm\nendpoint: chat\nserved_model_name: mock\n"
                       "base_urls: [http://127.0.0.1:8766/v1]\nmax_concurrent_per_replica: 2\n"
                       "max_length: 4096\nmax_gen_toks: 16\napply_chat_template: true\nmax_images: 4\n",
                       encoding="utf-8")
    text_only = tmp_path / "mock-text.yaml"
    text_only.write_text(profile.read_text(encoding="utf-8").replace("max_images: 4\n", "")
                         .replace("name: mock-vl", "name: mock-text"), encoding="utf-8")
    from evalkit import mock_server

    server = MockServer(port=8766).start()
    images_before = mock_server.IMAGES_RECEIVED[0]
    try:
        with pytest.raises(ConfigError, match="sends no images"):
            run_job(RunRequest(model=str(text_only), suite="vision_card", tasks=["evalkit_vl_erqa"],
                               bootstrap_iters=0, storage="tmp"))
        job_id = run_job(RunRequest(model=str(profile), suite="vision_card",
                                    tasks=["evalkit_vl_erqa", "evalkit_vl_mmstar"], bootstrap_iters=0,
                                    storage="tmp"))
        storage = FileStorage(tmp_path / "jobs")
        assert storage.load_job(job_id)["status"] == "finished"
        records = list(storage.iter_samples(job_id, "evalkit_vl_erqa"))
        assert len(records) == 1
        prompt = records[0]["prompt"]
        assert "Choices" in prompt and "base64" not in prompt
        assert records[0]["latency_s"] is not None
        sent = [json.loads(line) for line in (storage.root / job_id / "work" / "requests.jsonl")
                .read_text(encoding="utf-8").splitlines()]
        assert sent and all(r["key"] for r in sent)
        assert mock_server.IMAGES_RECEIVED[0] - images_before == 3  # ERQA: 2 images, MMStar: 1
    finally:
        server.stop()
