"""Check that a model server samples the way pass@k and other multi-sample metrics need.

``python main.py check-sampling --model <profile>`` sends one short coding prompt
(rendered exactly as the profile renders prompts) several times and checks:

1. greedy (temperature 0) with different seeds  -> identical answers   (deterministic)
2. top_k 1 with temperature > 0                 -> identical answers   (top_k 1 is greedy)
3. sampling (T 0.2, top_p 0.95), SAME seed      -> identical answers   (seed is honoured)
4. sampling (T 0.2, top_p 0.95), different seeds -> different answers  (what pass@k needs)

evalkit gives every repeat of a prompt its own seed (1234, 1235, ...), so check 4
must pass before sampled results (code_sampled) mean anything. 12 short requests;
no evaluation is run. User guide: doc/user-guide/generation-parameters.html.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests

from evalkit.config import ModelProfile, load_model_profile
from evalkit.errors import BackendError

PROMPT = ("Write a Python function `is_palindrome(s: str) -> bool` that ignores case and non-alphanumeric "
          "characters. Reply with code only.")


@dataclass
class CheckResult:
    name: str
    expected: str  # "identical" | "different"
    distinct: int
    total: int

    @property
    def ok(self) -> bool:
        return (self.distinct == 1) if self.expected == "identical" else (self.distinct > 1)


def check_sampling(model: str, max_tokens: int = 120) -> list[CheckResult]:
    """Run the four checks against the profile's first server."""
    profile = load_model_profile(model)
    if profile.backend != "vllm" or not profile.base_urls:
        raise BackendError(f"check-sampling needs a vllm profile with base_urls "
                           f"('{profile.name}' is {profile.backend})")
    prompt = _render(profile)

    def ask(temperature: float, top_p: float, top_k: int, seed: int) -> str:
        body: dict[str, Any] = {"model": profile.served_model_name, "max_tokens": max_tokens,
                                "temperature": temperature, "top_p": top_p, "top_k": top_k, "seed": seed,
                                "prompt": prompt}
        url = profile.base_urls[0].rstrip("/") + "/completions"
        try:
            response = requests.post(url, json=body, timeout=profile.timeout_s)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise BackendError(f"cannot reach {url}: {exc}") from exc
        return response.json()["choices"][0]["text"]

    seeds = (1234, 1235, 1236, 1237)
    cases = [
        ("greedy (T 0, top_p 1), different seeds", "identical", [ask(0.0, 1.0, -1, s) for s in seeds]),
        ("top_k 1 (T 0.2), different seeds", "identical", [ask(0.2, 0.95, 1, s) for s in seeds[:2]]),
        ("sampling (T 0.2, top_p 0.95), same seed", "identical", [ask(0.2, 0.95, -1, 1234) for _ in range(2)]),
        ("sampling (T 0.2, top_p 0.95), different seeds", "different", [ask(0.2, 0.95, -1, s) for s in seeds]),
    ]
    return [CheckResult(name, expected, len(set(outs)), len(outs)) for name, expected, outs in cases]


def _render(profile: ModelProfile, text: str = PROMPT) -> Any:
    """The prompt as evalkit sends it: chat template (with chat_template_args) and token ids."""
    if not (profile.apply_chat_template and profile.tokenizer):
        return text
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(profile.tokenizer)
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                             add_generation_prompt=True, **profile.chat_template_args)
    return tokenizer(rendered, add_special_tokens=False)["input_ids"]


THINKING_PROBE = "What is 17 * 23? Give the final answer as a number."


def check_thinking(model: str) -> list[CheckResult]:
    """Does the server answer in the profile's mode? (thinking: reasoning ending in </think>, then the answer)."""
    from evalkit.thinking import split_answer

    profile = load_model_profile(model)
    if profile.thinking is None:
        raise BackendError(f"profile '{profile.name}' sets no thinking mode (thinking: true/false)")
    base = profile.base_urls[0].rstrip("/")
    budget = 8192 if profile.thinking else 512
    decoding = {k: v for k, v in profile.gen_kwargs.items() if k != "do_sample"}

    def post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            response = requests.post(base + path, json={"model": profile.served_model_name, "max_tokens": budget,
                                                        "seed": 1234, **decoding, **body}, timeout=profile.timeout_s)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise BackendError(f"cannot reach {base}{path}: {exc}") from exc
        return response.json()["choices"][0]

    # 1) completions: the prompt as evalkit renders it
    prompt = _render(profile, THINKING_PROBE)
    text = post("/completions", {"prompt": prompt})["text"]
    answer, finished = split_answer(text, profile.think_end_token, reasoning_separated=False)
    has_reasoning = profile.think_end_token in text
    results = [CheckResult("completions: reasoning before </think> " + ("present" if profile.thinking else "absent"),
                           "identical", 1 if has_reasoning == bool(profile.thinking) else 2, 1),
               CheckResult("completions: final answer contains 391", "identical",
                           1 if "391" in (answer if profile.thinking else text) and (finished or not profile.thinking)
                           else 2, 1)]
    # 2) chat: the server renders the template (MT-Bench, SimpleQA, judges)
    choice = post("/chat/completions", {"messages": [{"role": "user", "content": THINKING_PROBE}],
                                        "chat_template_kwargs": dict(profile.chat_template_args)})
    message = choice.get("message", {})
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    content = message.get("content") or ""
    chat_thinks = bool(reasoning) or profile.think_end_token in content
    results.append(CheckResult("chat: reasoning " + ("present" if profile.thinking else "absent"), "identical",
                               1 if chat_thinks == bool(profile.thinking) else 2, 1))
    return results
