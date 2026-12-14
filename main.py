"""Project entry point: ``python main.py <command>``.

Same as ``python -m evalkit`` or the ``evalkit`` command. Run
``python main.py --help`` to see every command.
"""

import sys
from pathlib import Path

# Let `python main.py` work even if evalkit was not pip-installed.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from evalkit.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
