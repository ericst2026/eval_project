"""evalkit: offline LLM evaluation built on top of lm-evaluation-harness.

The project vendors lm-evaluation-harness in ``<project>/lm-evaluation-harness``. Importing
evalkit puts that folder FIRST on ``sys.path``, so ``import lm_eval`` always loads the local copy:
it needs no ``pip install`` of lm_eval, and a different lm_eval installed in the environment is
never used by mistake. Every entry point (``python main.py``, the tests, ``python -m evalkit``)
imports evalkit before lm_eval. Guide: doc/development/guide/lm-eval-harness.html.
"""

import sys
import warnings
from pathlib import Path

__version__ = "0.1.0"

HARNESS_DIR = Path(__file__).resolve().parents[2] / "lm-evaluation-harness"


def _use_local_harness() -> None:
    if not (HARNESS_DIR / "lm_eval" / "__init__.py").is_file():
        return  # e.g. evalkit copied without the harness: fall back to an installed lm_eval
    path = str(HARNESS_DIR)
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)
    loaded = sys.modules.get("lm_eval")
    if loaded is not None and Path(loaded.__file__).resolve().parent.parent != HARNESS_DIR:
        warnings.warn(f"lm_eval was imported from {loaded.__file__} before evalkit; import evalkit first so the "
                      f"project's copy in {HARNESS_DIR} is used", stacklevel=2)


_use_local_harness()
