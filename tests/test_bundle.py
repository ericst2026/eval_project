"""Offline bundle: contents rules, build, and verification of a damaged copy."""

from pathlib import Path

import pytest

from evalkit import paths
from evalkit.bundle import build, contents
from evalkit.bundle.verify import verify_bundle
from evalkit.errors import EvalkitError


def test_exclusions():
    assert contents.is_excluded(Path("lm-evaluation-harness/.git/HEAD"))
    assert contents.is_excluded(Path("src/evalkit/__pycache__/cli.cpython-312.pyc"))
    assert contents.is_excluded(Path("lm-evaluation-harness/lm_eval.egg-info/PKG-INFO"))
    assert not contents.is_excluded(Path("data/hf/openai/gsm8k/main/test-00000-of-00001.parquet"))
    # a nested folder that happens to be called "cache" must NOT be dropped
    assert not contents.is_excluded(Path("lm-evaluation-harness/lm_eval/cache/x.py"))


@pytest.fixture()
def fake_project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    for rel, text in {"main.py": "print(1)", "src/a.py": "x = 1", "src/__pycache__/a.pyc": "junk",
                      "data/d.jsonl": "{}", "doc/user-guide/installation.html": "<h1>Install</h1>"}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    monkeypatch.setattr(contents, "INCLUDE", ["main.py", "src", "data", "doc"])
    monkeypatch.setattr(paths, "PROJECT_ROOT", root)
    monkeypatch.setattr(paths, "DOC_DIR", root / "doc")
    return root


def test_build_and_verify(fake_project, tmp_path):
    out = tmp_path / "bundle"
    build.build_bundle(out)
    assert (out / "src/a.py").is_file() and not (out / "src/__pycache__").exists()
    assert (out / build.README).is_file() and (out / build.CHECKSUMS).is_file()
    assert verify_bundle(out).ok

    (out / "data/d.jsonl").write_text("{changed}", encoding="utf-8")
    (out / "main.py").unlink()
    result = verify_bundle(out)
    assert result.changed == ["data/d.jsonl"] and result.missing == ["main.py"] and not result.ok


def test_refuses_target_inside_project_or_not_empty(fake_project, tmp_path):
    with pytest.raises(EvalkitError, match="OUTSIDE"):
        build.build_bundle(fake_project / "bundle")
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "x").write_text("x", encoding="utf-8")
    with pytest.raises(EvalkitError, match="not empty"):
        build.build_bundle(busy)
