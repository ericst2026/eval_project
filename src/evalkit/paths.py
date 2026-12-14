"""Project locations and offline environment setup.

Every path is derived from the project root so the whole folder can be moved
(e.g. copied to the offline machine) without editing code.
"""

from __future__ import annotations

import atexit
import functools
import os
import shutil
from pathlib import Path

# src/evalkit/paths.py -> project root is two levels above src/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"
HARNESS_DIR = PROJECT_ROOT / "lm-evaluation-harness"
TASKS_DIR = HARNESS_DIR / "lm_eval" / "tasks"

DATA_DIR = PROJECT_ROOT / "data"
HF_DATA_DIR = DATA_DIR / "hf"  # raw HF repo snapshots: data/hf/<org>/<repo>/...
CONVERTED_DATA_DIR = DATA_DIR / "converted"  # script-based datasets converted to parquet
RAW_DATA_DIR = DATA_DIR / "raw"  # non-HF downloads (tarballs, json, metrics)
EVALUATE_METRICS_DIR = RAW_DATA_DIR / "evaluate_metrics"  # <name>/<name>.py metric scripts
NLTK_DATA_DIR = DATA_DIR / "nltk_data"
TOKENIZERS_DIR = DATA_DIR / "tokenizers"
MODELS_DIR = DATA_DIR / "models"  # local .safetensors models for backend hf: data/models/<org>/<repo>/

CONFIGS_DIR = PROJECT_ROOT / "configs"  # models/*.yaml, suites/*.yaml, datasets.yaml
CUSTOM_TASKS_DIR = PROJECT_ROOT / "tasks"  # our own lm-eval task YAMLs (include_path)
DOC_DIR = PROJECT_ROOT / "doc"  # the documentation: static HTML (open doc/index.html); no Markdown sources

OUTPUT_DIR = PROJECT_ROOT / "outputs"
CATALOG_DIR = OUTPUT_DIR / "catalog"  # generated catalogs: catalog.json, BENCHMARK_CATALOG.md, parameters, cli.md
# No persistent cache: datasets are read from data/ into memory (evalkit.offline).
# Scratch space the HF libraries still want (dataset conversion, metric module
# copies) lives in a per-process folder under outputs/.tmp/ that is deleted when
# the process exits; folders left by killed processes are removed at the next start.
SCRATCH_ROOT = OUTPUT_DIR / ".tmp"
RUNS_DIR = OUTPUT_DIR / "runs"  # one folder per evaluation job

LM_EVAL_PIN_FILE = SRC_DIR / "lm_eval_pin.json"


@functools.lru_cache(maxsize=1)
def process_scratch_dir() -> Path:
    """This process's temporary folder (``outputs/.tmp/<pid>``), removed at exit."""
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    _remove_stale_scratch()
    folder = SCRATCH_ROOT / str(os.getpid())
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    atexit.register(shutil.rmtree, folder, True)
    return folder


def _remove_stale_scratch() -> None:
    """Delete scratch folders of processes that no longer run (killed jobs)."""
    import psutil

    for folder in SCRATCH_ROOT.iterdir():
        if folder.is_dir() and not (folder.name.isdigit() and psutil.pid_exists(int(folder.name))):
            shutil.rmtree(folder, ignore_errors=True)


def apply_offline_env(*, force: bool = False) -> None:
    """Switch the HF stack offline and point its scratch space to a temporary folder.

    Must run before `datasets` / `huggingface_hub` / `transformers` are imported,
    because they read these variables at import time.
    """
    env = {
        "HF_HOME": str(process_scratch_dir() / "hf"),
        "HF_DATASETS_CACHE": str(process_scratch_dir() / "hf" / "datasets"),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "NLTK_DATA": str(NLTK_DATA_DIR),
        # lm-eval's bootstrap stderr opens Pool(cpu_count()); on Windows each
        # spawned worker re-imports everything and 28 of them exhaust memory.
        "DISABLE_MULTIPROC": "1",
        # Read by our patch in lm_eval/tasks/ruler/qa_utils.py (SQuAD/HotpotQA JSON).
        "LM_EVAL_LOCAL_FILES_DIR": str(RAW_DATA_DIR / "ruler"),
    }
    # The offline switches are always set: a machine-wide HF_HUB_OFFLINE=0 must not turn
    # evalkit online. HF_EVALUATE_OFFLINE: `evaluate` treats its default "AUTO" as online.
    offline = {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "HF_EVALUATE_OFFLINE": "1"}
    for key, value in env.items():
        if force or key not in os.environ:
            os.environ[key] = value
    os.environ.update(offline)
