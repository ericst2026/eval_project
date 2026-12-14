"""Resolver tests against the real local data folder (fast: no dataset loading)."""

import pytest

from evalkit import offline, paths

pytestmark = pytest.mark.skipif(not paths.HF_DATA_DIR.is_dir(), reason="data/hf not present")


@pytest.mark.parametrize(
    "repo, name, split",
    [
        ("cais/mmlu", "anatomy", "test"),  # config sub-folder
        ("TIGER-Lab/MMLU-Pro", None, "test"),  # data/ folder, default config
        ("EleutherAI/lambada_openai", "default", "test"),  # default/test/default.parquet
        ("baber/piqa", None, "validation"),  # piqa_validation.parquet
        ("oskarvanderwal/winogender", "gotcha", "test"),  # explicit override, tsv
        ("EleutherAI/hendrycks_ethics", "commonsense", "test"),  # data/converted
        ("baber/logiqa2", "logieval", "test"),  # converted from LogiEval jsonl
        ("EleutherAI/lambada_openai", "de", "test"),  # de/test/de.parquet
        ("Maxwell-Jia/AIME_2024", None, "train"),  # single root file, renamed split
    ],
)
def test_resolve(repo, name, split):
    res = offline.resolve(repo, name)
    assert split in res.data_files, res.data_files
    assert res.data_files[split]


@pytest.mark.parametrize("metric", ["code_eval", "f1"])
def test_local_metric_loads_offline(metric):
    offline.install()
    import evaluate

    assert offline.local_metric_dir(metric) is not None
    assert evaluate.load(metric) is not None


def test_registry_name_resolves_to_its_folder():
    # configs/datasets.yaml maps `evalkit_example_arith` -> data/custom/evalkit_example_arith
    res = offline.resolve("evalkit_example_arith", None)
    assert set(res.data_files) == {"test", "train"} and res.builder == "json"


def test_not_downloaded():
    with pytest.raises(offline.LocalDatasetError):
        offline.resolve("Idavidrein/gpqa", "gpqa_main")


def test_unknown_config():
    with pytest.raises(offline.LocalDatasetError):
        offline.resolve("aps/super_glue", "no_such_config")
