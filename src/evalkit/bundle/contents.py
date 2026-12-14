"""What goes into the offline bundle (and what does not).

Included: everything needed to install, run, test, develop and read the
documentation of evalkit on a machine without internet:

* project code and configuration: src/, main.py, pyproject.toml, configs/, tasks/, tests/
* documentation: doc/ (static HTML; the Markdown sources were removed on 2026-11-27)
* the vendored lm-eval source (lm-evaluation-harness/, without .git)
* Python dependencies: requirements/, wheels/ (Windows + Ubuntu; wheels/torch/ = torch 2.10.0 CPU
  for Windows and Linux, for the hf backend and the Docker hf image)
* Docker: Dockerfile, Dockerfile.hf, .dockerignore, compose.yaml, .env, scripts/docker/
* all data: data/ (datasets, tokenizers, NLTK data, metric code, RULER files)

Excluded: things that are machine-specific or recreated automatically
(.venv, outputs/, __pycache__, build metadata) and git history
(the project owner chose to ship without git).
"""

from __future__ import annotations

from pathlib import Path

INCLUDE = [
    "main.py", "pyproject.toml", "mkdocs.yml",
    "src", "configs", "tasks", "tests", "doc",
    "requirements", "wheels", "data", "lm-evaluation-harness",
    # Docker (doc/user-guide/docker.html): build files, compose settings, helper scripts.
    # The images themselves are a separate file (scripts/docker/save-images.*).
    "Dockerfile", "Dockerfile.hf", ".dockerignore", "compose.yaml", ".env", "scripts/docker",
]

# Any path containing one of these folder names is skipped. (Top-level cache/
# and outputs/ are never copied because they are not in INCLUDE; they are not
# listed here so that nested folders with those names are not lost.)
EXCLUDED_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache",
                 ".ipynb_checkpoints"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".tmp"}


def is_excluded(relative: Path) -> bool:
    """True if a project-relative path must not go into the bundle."""
    parts = relative.parts
    if any(p in EXCLUDED_DIRS or p.endswith(".egg-info") for p in parts[:-1]):
        return True
    name = parts[-1]
    return name.endswith(".egg-info") or Path(name).suffix in EXCLUDED_SUFFIXES


def bundle_files(project_root: Path) -> list[Path]:
    """All project-relative file paths that go into the bundle, sorted.

    Raises:
        FileNotFoundError: If an INCLUDE entry is missing (e.g. doc/ missing).
    """
    files: list[Path] = []
    for entry in INCLUDE:
        path = project_root / entry
        if not path.exists():
            raise FileNotFoundError(entry)
        if path.is_file():
            files.append(Path(entry))
            continue
        for file in path.rglob("*"):
            relative = file.relative_to(project_root)
            if file.is_file() and not is_excluded(relative):
                files.append(relative)
    return sorted(files, key=lambda p: p.as_posix())
