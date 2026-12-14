"""Thinking mode (reasoning models such as Qwen3 / Qwen3.5): make sure a run is in the mode its profile says.

A profile states ``thinking: true`` or ``thinking: false`` (omit it for models without
a thinking mode). evalkit then

* passes ``enable_thinking`` to the chat template wherever it is rendered;
* checks at job start, by rendering a probe prompt, that the template really opens
  a thinking block (``true``) or does not (``false``) -- refusing to run otherwise;
* in thinking mode: sends no stop sequences to the server (they could match inside
  the reasoning), takes the answer = text after the LAST ``</think>``, applies the
  task's stop sequences to that answer, and counts answers whose thinking never
  finished (empty answer -> scored as wrong);
* refuses log-likelihood / perplexity tasks in thinking mode (scoring answer options
  after an open ``<think>`` measures nothing meaningful).

``python main.py check-thinking --model <profile>`` verifies the server side.
User guide: doc/user-guide/model-profiles.html#thinking-models-qwen3-qwen35.
"""

from __future__ import annotations

from typing import Any

from evalkit.errors import ConfigError

PROBE = [{"role": "user", "content": "What is 2 + 3?"}]


def think_start(think_end_token: str) -> str:
    """``</think>`` -> ``<think>``."""
    return think_end_token.replace("</", "<", 1)


def thinking_open(rendered: str, think_end_token: str) -> bool:
    """True if the rendered prompt leaves a thinking block open for the model to fill."""
    start = rendered.rfind(think_start(think_end_token))
    return start >= 0 and rendered.rfind(think_end_token) < start


def verify_template(profile: Any, tokenizer: Any = None) -> str:
    """Render a probe prompt the way evaluation prompts are rendered; raise if the mode is wrong.

    Returns the rendered probe (for logs).
    """
    if profile.thinking is None:
        return ""
    if not profile.tokenizer:
        raise ConfigError(f"model profile '{profile.name}': thinking: {str(profile.thinking).lower()} needs the "
                          "model's tokenizer (its chat template decides the mode)")
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(profile.tokenizer)
    rendered = tokenizer.apply_chat_template(PROBE, tokenize=False, add_generation_prompt=True,
                                             **profile.chat_template_args)
    is_open = thinking_open(rendered, profile.think_end_token)
    if profile.thinking and not is_open:
        raise ConfigError(f"model profile '{profile.name}' asks for thinking mode, but the chat template does not open "
                          f"a thinking block ({think_start(profile.think_end_token)!r}); prompt ends with "
                          f"{rendered[-60:]!r}. This model has no thinking mode or uses other tokens "
                          "(set think_end_token).")
    if profile.thinking is False and is_open:
        raise ConfigError(f"model profile '{profile.name}' asks for non-thinking mode, but the chat template still "
                          f"opens a thinking block; prompt ends with {rendered[-60:]!r}. The template ignores "
                          f"chat_template_args {profile.chat_template_args}.")
    return rendered


def split_answer(text: str, think_end_token: str, reasoning_separated: bool) -> tuple[str, bool]:
    """``(answer, thinking_finished)`` of one thinking-mode generation.

    * text contains ``</think>``: the answer is what follows the last one;
    * no ``</think>`` and the server already separated the reasoning (chat endpoint
      with a reasoning parser): the text IS the answer;
    * otherwise the model never finished thinking (token limit): empty answer.
    """
    if think_end_token in text:
        return text.rsplit(think_end_token, 1)[1].lstrip(), True
    if reasoning_separated:
        return text, True
    return "", False
