"""Problems seen when moving evalkit to a new machine / new Python environment (2026-12-21).

* lm_eval must import with a typing_extensions older than 4.13 (no PEP 728 extra_items);
* an answer budget larger than the context window is shortened to fit, not an error;
* the sandbox: venv packages visible to programs, retried deletes, clear self-test failures;
* ``check-env`` compares the environment with requirements/base.txt.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from evalkit import env_check
from evalkit.backends.lm_models import AnswerBudgetTooLarge, _ReplicaMixin
from evalkit.errors import RunError
from evalkit.sandbox import scoring
from evalkit.sandbox.local_executor import CHILD_HARNESS, remove_tree
from evalkit.sandbox.settings import SandboxSettings


# --- answer budget -----------------------------------------------------------------------

class _Model(_ReplicaMixin):
    """Just what _check_answer_budget needs; one 'token' per character for easy numbers."""

    def __init__(self, max_length: int, max_gen_toks: int = 256) -> None:
        self.max_length, self._max_gen_toks = max_length, max_gen_toks

    def _prompt_tokens(self, context):
        return len(context)


def _request(prompt: str, **gen_kwargs):
    return SimpleNamespace(args=(prompt, gen_kwargs), task_name="aime24")


def test_answer_budget_larger_than_the_window_is_reported_with_the_budget_that_fits():
    model = _Model(max_length=32767)
    with pytest.raises(AnswerBudgetTooLarge) as info:
        model._check_answer_budget([_request("x" * 150, max_gen_toks=32768), _request("x" * 200, max_gen_toks=32768)])
    assert (info.value.requested, info.value.longest_prompt, info.value.fitting) == (32768, 200, 32567)
    assert info.value.key == "max_gen_toks" and info.value.task == "aime24"


def test_budgets_that_fit_and_long_prompts_with_small_budgets_pass_unchanged():
    model = _Model(max_length=4096)
    model._check_answer_budget([_request("x" * 100, max_gen_toks=1024)])  # fits
    # the prompt is the long part: lm-eval's own left-truncation applies, no budget change
    model._check_answer_budget([_request("x" * 4000, max_gen_toks=512)])


def test_a_prompt_longer_than_the_window_is_an_error():
    with pytest.raises(ValueError, match="more than the profile's max_length"):
        _Model(max_length=1000)._check_answer_budget([_request("x" * 1200, max_gen_toks=2000)])


def test_max_tokens_key_is_kept():
    with pytest.raises(AnswerBudgetTooLarge) as info:
        _Model(max_length=1000)._check_answer_budget([_request("x" * 10, max_tokens=5000)])
    assert info.value.key == "max_tokens" and info.value.fitting == 990


# --- typing_extensions without PEP 728 ---------------------------------------------------

SHIM = '''import importlib.util as _u
_spec = _u.spec_from_file_location("_te_real", {real!r})
_m = _u.module_from_spec(_spec); _spec.loader.exec_module(_m)
globals().update({{k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")}})
from typing import TypedDict  # no extra_items, like typing_extensions < 4.13
'''


def test_lm_eval_imports_with_typing_extensions_older_than_4_13(tmp_path: Path):
    import typing_extensions

    (tmp_path / "typing_extensions.py").write_text(SHIM.format(real=typing_extensions.__file__), encoding="utf-8")
    harness = Path(__file__).resolve().parents[1] / "lm-evaluation-harness"
    code = ("import sys; sys.path[:0] = sys.argv[1:]\n"
            "import lm_eval.result_schema as r\n"
            "assert not r._EXTRA_ITEMS_SUPPORTED\n")
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path), str(harness)], capture_output=True,
                            text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr[-2000:]


# --- sandbox -------------------------------------------------------------------------------

def test_harness_uses_the_given_site_folders_instead_of_the_base_ones(tmp_path: Path):
    site_dir = tmp_path / "venv_site"
    site_dir.mkdir()
    (site_dir / "evalkit_probe_mod.py").write_text("VALUE = 42\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    (work / "program.py").write_text(
        "import evalkit_probe_mod\nassert evalkit_probe_mod.VALUE == 42\n"
        "try:\n    import yaml\nexcept ImportError:\n    pass\nelse:\n    raise AssertionError('base site-packages visible')\n",
        encoding="utf-8")
    result = subprocess.run([sys.executable, "-I", str(CHILD_HARNESS), "program.py", str(site_dir)], cwd=work,
                            input=b"G", capture_output=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr.decode(errors="replace")[-2000:]


def test_remove_tree_deletes_and_reports(tmp_path: Path):
    folder = tmp_path / "prog_x"
    (folder / "sub").mkdir(parents=True)
    (folder / "sub" / "program.py").write_text("pass\n", encoding="utf-8")
    assert remove_tree(folder) and not folder.exists()
    assert remove_tree(tmp_path / "never_existed")


def test_self_test_failure_says_what_happened(tmp_path: Path, monkeypatch):
    def fake_run(programs, settings, scratch):
        return {p["id"]: {"id": p["id"], "status": "timeout", "seconds": 10.0, "stderr_tail": ""} for p in programs}

    monkeypatch.setattr(scoring, "run_programs", fake_run)
    with pytest.raises(RunError, match=r"a program that does nothing got timeout after 10.0 s.*programs run with"):
        scoring.run_self_test(SandboxSettings(), tmp_path)


# --- check-env -----------------------------------------------------------------------------

def test_pinned_requirements_are_read(tmp_path: Path):
    req = tmp_path / "req.txt"
    req.write_text("# comment\nnumpy==2.4.6\nTyping_Extensions==4.16.0  # x\n"
                   "pywin32==311; sys_platform == 'nonexistent'\n-e .\n", encoding="utf-8")
    assert env_check.pinned_requirements(req) == {"numpy": "2.4.6", "typing-extensions": "4.16.0"}


def test_quick_checks_run():
    findings = env_check.check_python() + env_check.check_typing_extensions() + env_check.check_lm_eval()
    assert {f.topic for f in findings} >= {"python", "typing_extensions", "lm_eval"}
    assert all(f.level != "error" for f in findings if f.topic == "lm_eval")


def test_wheels_folder_is_not_needed_inside_a_container(monkeypatch):
    monkeypatch.setattr(env_check, "in_container", lambda: True)
    wheels = [f for f in env_check.check_folders() if "wheels/" in f.message]
    assert len(wheels) == 1 and wheels[0].level == "ok" and "not needed" in wheels[0].message
