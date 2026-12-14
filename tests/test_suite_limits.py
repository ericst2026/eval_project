"""Per-entry suite limits and neutral generation defaults of the hf backend."""

import pytest

from evalkit.errors import ConfigError
from evalkit.reports.job_data import describe_subset
from evalkit.runner.subset import SubsetSpec, choose_indices, task_subset_spec


def test_entry_limit_combines_with_cli_limit():
    full = SubsetSpec()
    assert task_subset_spec(full, None, 1000) is full
    spec = task_subset_spec(full, 4, 1000)                 # suite limit on a full run: seeded random sample
    assert (spec.mode, spec.size, spec.seed) == ("random", 4, full.seed)
    assert len(choose_indices(spec, 1000, "mmlu_anatomy")) == 4
    cli = SubsetSpec("first", 100, 7)
    assert task_subset_spec(cli, 4, 1000).size == 4         # the smaller number of documents wins
    assert task_subset_spec(SubsetSpec("first", 2), 4, 1000).size == 2
    assert task_subset_spec(cli, 0.5, 1000).size == 100     # 500 documents > 100


def test_entry_limit_validation(tmp_path):
    from evalkit.config.suites import load_suite

    path = tmp_path / "s.yaml"
    path.write_text("name: s\ntasks:\n  - {name: mmlu, limit: 4}\n", encoding="utf-8")
    assert load_suite(str(path)).entries[0].limit == 4
    path.write_text("name: s\ntasks:\n  - {name: mmlu, limit: -1}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="limit"):
        load_suite(str(path))


def test_describe_subset_with_entry_limits():
    text = describe_subset({"mode": "full", "size": None, "seed": 1, "entry_limits": {"mmlu": 4, "gsm8k": 64}})
    assert "mmlu 4" in text and "gsm8k 64" in text and "seed 1" in text
    assert describe_subset({"mode": "full", "size": None, "seed": 1}) == "full"


def test_model_generation_config_is_neutralised():
    pytest.importorskip("transformers")
    pytest.importorskip("torch")  # the hf backend needs torch, which the offline bundle does not ship
    from transformers import GenerationConfig

    from evalkit.backends.hf_model import neutral_generation_config

    class Model:
        generation_config = GenerationConfig(bos_token_id=1, eos_token_id=[2, 3], pad_token_id=1, do_sample=True,
                                             temperature=0.7, top_k=20, repetition_penalty=1.1, max_new_tokens=2048)

    model = Model()
    dropped = neutral_generation_config(model)
    assert {"temperature", "top_k", "repetition_penalty", "max_new_tokens", "do_sample"} <= set(dropped)
    config = model.generation_config
    assert (config.bos_token_id, config.eos_token_id, config.pad_token_id) == (1, [2, 3], 1)
    assert config.max_new_tokens is None and not config.do_sample
    assert config.repetition_penalty in (None, 1.0) and config.top_k in (None, 50) and config.temperature in (None, 1.0)
