"""Thinking / non-thinking mode: profile switch, template verification, answer handling, guards."""

import tempfile
from pathlib import Path

import pytest

from evalkit import paths
from evalkit.config import load_model_profile
from evalkit.errors import ConfigError
from evalkit.thinking import split_answer, thinking_open, verify_template

QWEN35 = paths.TOKENIZERS_DIR / "Qwen" / "Qwen3.5-4B"


def _profile(tmp_path, body):
    path = tmp_path / "p.yaml"
    path.write_text("name: p\nbackend: vllm\nserved_model_name: x\nbase_urls: [http://127.0.0.1:8765/v1]\n" + body,
                    encoding="utf-8")
    return load_model_profile(str(path))


def test_thinking_switch_sets_and_guards_the_template_argument(tmp_path):
    p = _profile(tmp_path, "apply_chat_template: true\nthinking: true\n")
    assert p.chat_template_args == {"enable_thinking": True}
    with pytest.raises(ConfigError, match="needs apply_chat_template"):
        _profile(tmp_path, "thinking: false\n")
    with pytest.raises(ConfigError, match="contradicts"):
        _profile(tmp_path, "apply_chat_template: true\nthinking: true\nchat_template_args: {enable_thinking: false}\n")


@pytest.mark.skipif(not QWEN35.is_dir(), reason="Qwen3.5 tokenizer not downloaded")
def test_template_really_produces_each_mode(tmp_path):
    on = _profile(tmp_path, f"apply_chat_template: true\nthinking: true\ntokenizer: {QWEN35.as_posix()}\n")
    off = _profile(tmp_path, f"apply_chat_template: true\nthinking: false\ntokenizer: {QWEN35.as_posix()}\n")
    assert verify_template(on).endswith("<think>\n") and verify_template(off).endswith("<think>\n\n</think>\n\n")
    qwen25 = (paths.TOKENIZERS_DIR / "qwen2.5-0.5b-instruct").as_posix()
    no_thinking_model = _profile(tmp_path, f"apply_chat_template: true\nthinking: true\ntokenizer: {qwen25}\n")
    with pytest.raises(ConfigError, match="does not open a thinking block"):
        verify_template(no_thinking_model)  # Qwen2.5 has no thinking mode


def test_answer_is_the_text_after_thinking():
    assert split_answer("let me think... </think>\n\n42", "</think>", False) == ("42", True)
    assert split_answer("a </think> b </think> final", "</think>", False) == ("final", True)  # last one counts
    assert split_answer("still thinking when the limit hit", "</think>", False) == ("", False)
    assert split_answer("42", "</think>", True) == ("42", True)  # chat endpoint, reasoning separated by server
    assert thinking_open("...assistant\n<think>\n", "</think>")
    assert not thinking_open("...assistant\n<think>\n\n</think>\n\n", "</think>")


def test_thinking_request_sends_no_stop_and_scores_only_the_answer(monkeypatch):
    from lm_eval.api.instance import Instance

    from evalkit.backends import lm_models, register_lm_eval_models
    from evalkit.runner.lm_factory import build_lm

    register_lm_eval_models()
    profile = load_model_profile("mock")
    lm = build_lm(profile, Path(tempfile.mkdtemp()))
    lm._thinking = True
    sent = []

    async def fake_post(self, session, url, payload):
        sent.append(payload)
        # "Question:" inside the reasoning must NOT cut it; in the answer it must
        return {"choices": [{"index": 0, "text": "Question: what? Let me think.</think>\n\n42\nQuestion: next"}]}

    monkeypatch.setattr(lm_models._ReplicaMixin, "_post", fake_post)
    request = Instance("generate_until", {}, ("Q: 6*7?<|im_start|>assistant\n<think>\n",
                                              {"until": ["Question:"], "max_gen_toks": 64}), 0)
    assert lm.generate_until([request]) == ["42\n"]
    assert "stop" not in sent[0]
    closed = Instance("generate_until", {}, ("Q: 6*7?<|im_start|>assistant\n<think>\n\n</think>\n\n",
                                             {"until": ["\n"], "max_gen_toks": 64}), 0)
    with pytest.raises(ValueError, match="open thinking block"):
        lm.generate_until([closed])
