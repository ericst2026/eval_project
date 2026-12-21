"""``check-env``: compare this Python environment with the one evalkit is tested with.

A new machine usually gets its packages from somewhere else than ``wheels/``
(Anaconda, a Python with packages already installed, ``pip install`` from the
internet without the pins). Then errors appear far from their cause, e.g.:

* ``TypeError ... extra_items`` in lm_eval/result_schema.py: typing_extensions older
  than 4.13 (PEP 728 support; since 2026-12-21 lm_eval tolerates it, see LM_EVAL_CHANGES);
* "A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x" when
  datasets load: a compiled package (pandas, pyarrow, numexpr, bottleneck, ...) was
  built for another numpy;
* task-building or scoring errors from library versions that were never tested.

This check lists every difference from ``requirements/base.txt`` (the tested pins),
imports the numeric stack in a fresh process to catch numpy-ABI warnings, checks
which lm_eval is used, and how the code sandbox starts programs.
User guide: doc/user-guide/installation.html#checking-the-environment.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from evalkit import paths

REQUIREMENTS = paths.PROJECT_ROOT / "requirements" / "base.txt"
HF_REQUIREMENTS = paths.PROJECT_ROOT / "requirements" / "hf-local.txt"
PYTHON_TESTED = (3, 12)
# Imported in a fresh process: every compiled package datasets/pandas pull in.
IMPORT_PROBE = ("numpy", "pyarrow", "pandas", "datasets", "scipy", "sklearn", "transformers", "tokenizers")
# Compiled numpy users that pandas imports when present, but evalkit does not install.
BUILD_TOOLS = {"pip", "setuptools", "wheel"}
OPTIONAL_NUMPY_EXTENSIONS = ("numexpr", "bottleneck", "numba", "tables", "h5py")


@dataclass
class Finding:
    level: str  # "ok" | "warn" | "error"
    topic: str
    message: str


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def pinned_requirements(path: Path) -> dict[str, str]:
    """``{normalized name: version}`` of the ``name==version`` lines that apply to this platform."""
    try:
        from packaging.requirements import Requirement
    except ImportError:  # pragma: no cover - packaging is in base.txt
        Requirement = None  # type: ignore[assignment]  # noqa: N806
    pins: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split(" #")[0].strip()
        if not line or line.startswith(("#", "-")):
            continue
        if Requirement is not None:
            req = Requirement(line)
            if req.marker is not None and not req.marker.evaluate():
                continue
            versions = [s.version for s in req.specifier if s.operator == "=="]
            if versions:
                pins[_normalize(req.name)] = versions[0]
        elif "==" in line:
            name, version = line.split(";")[0].split("==", 1)
            pins[_normalize(name)] = version.strip()
    return pins


def _installed(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_python() -> list[Finding]:
    found = []
    version = sys.version_info[:2]
    level = "ok" if version == PYTHON_TESTED else "error"
    found.append(Finding(level, "python", f"Python {sys.version.split()[0]} at {sys.executable}"
                         + ("" if level == "ok" else f": evalkit and the wheels/ bundle are built for Python "
                            f"{PYTHON_TESTED[0]}.{PYTHON_TESTED[1]}")))
    prefix = Path(sys.prefix)
    if (prefix / "conda-meta").is_dir():
        found.append(Finding("warn", "python", "this is a conda environment: conda's own numpy/pandas/MKL builds "
                             "can clash with the pip wheels. Prefer a plain venv from python.org Python "
                             "(doc/user-guide/installation.html)."))
    elif "windowsapps" in sys.executable.lower() or "windowsapps" in str(getattr(sys, "_base_executable", "")).lower():
        found.append(Finding("warn", "python", "this is the Microsoft Store Python: it redirects some file writes "
                             "and starts processes through an alias, which the code sandbox does not support. "
                             "Install Python from python.org instead."))
    elif sys.prefix != sys.base_prefix:
        found.append(Finding("ok", "python", f"virtual environment {sys.prefix} (base {sys.base_prefix})"))
    return found


def _compare(pins: dict[str, str], source: str, level: str) -> list[Finding]:
    found = []
    missing = sorted(n for n in pins if _installed(n) is None)
    different = sorted((n, pins[n], v) for n in pins if (v := _installed(n)) is not None
                       and v.split("+")[0] != pins[n].split("+")[0])
    tools = [d for d in different if d[0] in BUILD_TOOLS]  # pip & co. do not change results
    different = [d for d in different if d[0] not in BUILD_TOOLS]
    if tools:
        found.append(Finding("warn", "packages", "build tools differ from the pins: "
                             + ", ".join(f"{n} {have} (tested {want})" for n, want, have in tools)))
    if missing:
        found.append(Finding(level, "packages", f"{len(missing)} package(s) of {source} are not installed: "
                             + ", ".join(missing[:15]) + (" ..." if len(missing) > 15 else "")))
    if different:
        listing = ", ".join(f"{n} {have} (tested {want})" for n, want, have in different[:20])
        found.append(Finding(level, "packages", f"{len(different)} package(s) differ from {source}: "
                             + listing + (" ..." if len(different) > 20 else "")))
    if not missing and not different:
        found.append(Finding("ok", "packages", f"all {len(pins)} pinned packages match {source}"))
    return found


def check_packages() -> list[Finding]:
    found = _compare(pinned_requirements(REQUIREMENTS), "requirements/base.txt", "error")
    if _installed("torch") and HF_REQUIREMENTS.is_file():
        # only the in-process `hf` backend uses these
        found += _compare(pinned_requirements(HF_REQUIREMENTS), "requirements/hf-local.txt", "warn")
    extras = [f"{n} {v}" for n in OPTIONAL_NUMPY_EXTENSIONS if (v := _installed(n))]
    if extras:
        found.append(Finding("warn", "packages", "compiled packages that evalkit does not install but pandas "
                             f"loads when present: {', '.join(extras)}. Built for another numpy they print "
                             "warnings when datasets load; uninstall them if the import check below warns."))
    return found


def check_typing_extensions() -> list[Finding]:
    try:
        from typing_extensions import TypedDict

        class _Probe(TypedDict, extra_items=int):  # type: ignore[call-arg]  # PEP 728, used by lm_eval
            pass
    except TypeError:
        return [Finding("warn", "typing_extensions", f"typing_extensions {_installed('typing_extensions')} has no "
                        "PEP 728 `extra_items` (>= 4.13): lm_eval still imports (local change 4 in "
                        "doc/development/LM_EVAL_CHANGES.html), but this is not the tested version")]
    return [Finding("ok", "typing_extensions", f"typing_extensions {_installed('typing_extensions')} supports "
                    "extra_items")]


def check_imports() -> list[Finding]:
    """Import the numeric stack in a fresh process and report what it prints (numpy-ABI warnings)."""
    code = "import warnings; warnings.simplefilter('default')\n" + "".join(
        f"try:\n    import {m}\nexcept ImportError as e:\n    print('IMPORT-FAILED {m}:', e)\n" for m in IMPORT_PROBE)
    env = {**os.environ, "PYTHONWARNINGS": "default", "TRANSFORMERS_VERBOSITY": "error"}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300,
                          encoding="utf-8", errors="replace", check=False)
    output = (proc.stdout + proc.stderr).strip()
    lines = [line for line in output.splitlines() if line.strip()]
    if proc.returncode != 0 or any("IMPORT-FAILED" in line for line in lines):
        return [Finding("error", "imports", "importing the numeric stack failed:\n    "
                        + "\n    ".join(lines[-15:]))]
    numpy_abi = [line for line in lines if "NumPy 1.x" in line or "_ARRAY_API" in line or "numpy.dtype size" in line]
    if numpy_abi:
        culprits = sorted(set(re.findall(r"site-packages[\\/]+([A-Za-z0-9_]+)", output)) - {"numpy"})
        return [Finding("error", "imports", "a compiled package was built for another numpy version"
                        + (f" (involved: {', '.join(culprits)})" if culprits else "") + ": " + numpy_abi[0].strip()
                        + " Reinstall the pinned versions (see below) or uninstall the extra package.")]
    if lines:
        return [Finding("warn", "imports", "importing the numeric stack printed:\n    " + "\n    ".join(lines[-10:]))]
    return [Finding("ok", "imports", f"{', '.join(IMPORT_PROBE)} import without warnings")]


def check_lm_eval() -> list[Finding]:
    import lm_eval

    from evalkit import HARNESS_DIR

    where = Path(lm_eval.__file__).resolve().parent.parent
    if where != HARNESS_DIR:
        return [Finding("error", "lm_eval", f"lm_eval is imported from {where}, not the vendored {HARNESS_DIR}: "
                        "uninstall that copy (pip uninstall lm_eval)")]
    return [Finding("ok", "lm_eval", f"vendored lm_eval {lm_eval.__version__} from {where}")]


def check_sandbox() -> list[Finding]:
    from evalkit.sandbox.local_executor import PYTHON, venv_site_dirs

    probe = subprocess.run([PYTHON, "-I", "-c", "import sys; sys.path[:0] = sys.argv[1:]; import numpy",
                            *venv_site_dirs()], capture_output=True, text=True, timeout=120, check=False)
    if probe.returncode != 0:
        return [Finding("warn", "sandbox", f"the sandbox interpreter {PYTHON} cannot import numpy: HumanEval+ / "
                        "MBPP+ test code needs it. Install requirements/base.txt into that interpreter's "
                        "environment.")]
    return [Finding("ok", "sandbox", f"sandbox programs run with {PYTHON}"
                    + (" plus the venv's packages" if venv_site_dirs() else "")
                    + "; run `python main.py sandbox check` for the full self-test")]


def in_container() -> bool:
    """True inside a Docker container (Docker creates /.dockerenv)."""
    return Path("/.dockerenv").exists()


def check_folders() -> list[Finding]:
    found = []
    for name, why in (("data", "datasets, tokenizers and models (not in git: copy it from the old machine)"),
                      ("wheels", "the offline package bundle (not in git: copy it to install offline)")):
        if name == "wheels" and in_container():
            found.append(Finding("ok", "folders", "wheels/ not needed in the container (the packages are in the image)"))
            continue
        folder = paths.PROJECT_ROOT / name
        has_content = folder.is_dir() and any(folder.iterdir())
        found.append(Finding("ok" if has_content else "warn", "folders",
                             f"{name}/ {'present' if has_content else 'MISSING or empty'}: {why}"))
    return found


def run_checks() -> list[Finding]:
    findings: list[Finding] = []
    for check in (check_python, check_packages, check_typing_extensions, check_imports, check_lm_eval,
                  check_sandbox, check_folders):
        try:
            findings += check()
        except Exception as exc:  # noqa: BLE001 - one broken check must not hide the others
            findings.append(Finding("error", check.__name__.removeprefix("check_"), f"{type(exc).__name__}: {exc}"))
    return findings


def fix_command() -> str:
    """The documented offline install of the pinned packages for this platform."""
    platform = "win_amd64" if os.name == "nt" else "manylinux_x86_64"
    return (f"python -m pip install --no-index --find-links wheels/{platform} --find-links wheels/common "
            "-r requirements/base.txt")
