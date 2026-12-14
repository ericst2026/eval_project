"""Backend hf: local .safetensors models loaded in-process (tiny random Qwen3, CPU)."""

import json
import shutil

import pytest

from evalkit import paths
from evalkit.config import load_model_profile
from evalkit.errors import CapabilityError, ConfigError

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
QWEN3 = paths.TOKENIZERS_DIR / "Qwen" / "Qwen3-0.6B"
pytestmark = pytest.mark.skipif(not QWEN3.is_dir(), reason="Qwen3 tokenizer not downloaded")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """A 10M-parameter random Qwen3 saved twice: a save_pretrained folder and a lone weights file."""
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM

    root = tmp_path_factory.mktemp("hf")
    folder = root / "tiny"
    folder.mkdir()
    config = json.loads((QWEN3 / "config.json").read_text(encoding="utf-8"))
    config.update(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=32, max_position_embeddings=4096)
    for key in ("layer_types", "max_window_layers"):
        config.pop(key, None)
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(folder), dtype=torch.float32)
    model.save_pretrained(folder)
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy(QWEN3 / name, folder / name)
    lone = root / "lone"
    lone.mkdir()
    state = {k: v.contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(state, str(lone / "finetune.safetensors"))
    return root


def _profile(tmp_path, body):
    path = tmp_path / "p.yaml"
    path.write_text("name: tiny\nbackend: hf\ndevice: cpu\ndtype: float32\nmax_length: 512\n" + body, encoding="utf-8")
    return load_model_profile(str(path))


def test_lone_weights_file_loads_the_same_model(tiny_model, tmp_path):
    from evalkit.backends.hf import load_from_weights, model_files

    folder = _profile(tmp_path, f"model_path: {(tiny_model / 'tiny').as_posix()}\n")
    lone = _profile(tmp_path, f"model_path: {(tiny_model / 'lone/finetune.safetensors').as_posix()}\n"
                              f"tokenizer: {(tiny_model / 'tiny').as_posix()}\n")
    assert model_files(folder).standard_folder and not model_files(lone).standard_folder
    assert folder.tokenizer.endswith("tiny")  # tokenizer found next to the weights
    from transformers import AutoModelForCausalLM

    reference = AutoModelForCausalLM.from_pretrained(tiny_model / "tiny", dtype=torch.float32).eval()
    loaded = load_from_weights(model_files(lone), "float32", "cpu")
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        assert torch.allclose(reference(ids).logits, loaded(ids).logits)


def test_wrong_config_or_format_is_refused(tiny_model, tmp_path):
    from evalkit.backends.hf import load_from_weights, model_files

    wrong = _profile(tmp_path, f"model_path: {(tiny_model / 'lone/finetune.safetensors').as_posix()}\n"
                               "tokenizer: Qwen/Qwen3-0.6B\n")  # real 0.6B config, tiny weights
    with pytest.raises(ConfigError, match="do not match"):
        load_from_weights(model_files(wrong), "float32", "cpu")
    (tmp_path / "w.bin").write_bytes(b"x")
    with pytest.raises(ConfigError, match="only .safetensors"):
        model_files(_profile(tmp_path, f"model_path: {(tmp_path / 'w.bin').as_posix()}\ntokenizer: Qwen/Qwen3-0.6B\n"))
    with pytest.raises(ConfigError, match="needs `model_path`"):
        _profile(tmp_path, "")


def test_hf_run_and_chat_only_evaluations(tiny_model, tmp_path, monkeypatch):
    from evalkit.runner import RunRequest, SubsetSpec, run_job
    from evalkit.storage import STORAGE_BACKENDS, FileStorage

    storage = FileStorage(tmp_path / "jobs")
    monkeypatch.setitem(STORAGE_BACKENDS, "tmp", lambda: storage)
    profile = tmp_path / "tiny.yaml"
    profile.write_text(f"name: tiny\nbackend: hf\nmodel_path: {(tiny_model / 'tiny').as_posix()}\ndevice: cpu\n"
                       "dtype: float32\nmax_length: 512\nmax_gen_toks: 8\n", encoding="utf-8")
    job_id = run_job(RunRequest(model=str(profile), suite="smoke", tasks="arc_easy,wikitext",
                                subset=SubsetSpec("first", 2), storage="tmp"))
    results = storage.load_task_results(job_id)
    assert {"arc_easy", "wikitext"} <= set(results)  # LL and PPL work in-process
    with pytest.raises(CapabilityError, match="chat API"):
        run_job(RunRequest(model=str(profile), suite="simpleqa", judge="mock",
                           subset=SubsetSpec("first", 2), storage="tmp"))
