"""A tiny fake vLLM server for tests and demos (scores are meaningless).

It implements the parts of vLLM's OpenAI-compatible API that lm-eval uses:

* ``GET  /v1/models``
* ``POST /v1/completions``  - with ``echo`` + ``logprobs`` it returns one
  logprob per prompt token (what log-likelihood tasks need) plus one
  generated token; otherwise it returns a short deterministic text.
* ``POST /v1/chat/completions`` - message content may be a string or a list of parts
  (text and ``image_url``, as vision-language requests send it); images are counted in
  ``IMAGES_RECEIVED`` (tests check that images arrive) and otherwise ignored.

Logprobs are derived from a hash of the tokens, so the same request always
gets the same answer (useful for testing resume and caching).

Start it with ``python main.py mock-server --port 8765``.
"""

from __future__ import annotations

import threading
import time
import zlib
from typing import Any

from fastapi import FastAPI, Request

MODEL_NAME = "mock-model"
IMAGES_RECEIVED = [0]  # image parts seen in chat messages since the process started


def _text_of(content: Any) -> str:
    """Text of a chat message; image parts are counted, not echoed (they are long base64)."""
    if isinstance(content, list):
        IMAGES_RECEIVED[0] += sum(1 for part in content if isinstance(part, dict) and part.get("type") == "image_url")
        return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content or "")


def _logprob(previous: str, token: str) -> float:
    return -((zlib.crc32(f"{previous}|{token}".encode()) % 400) / 100.0 + 0.05)


def _as_prompts(prompt: Any) -> list[list[str]]:
    """Normalise the many shapes of ``prompt`` into lists of token strings."""
    if isinstance(prompt, str):
        return [prompt.split()]
    if prompt and isinstance(prompt[0], int):
        return [[str(t) for t in prompt]]
    return [p.split() if isinstance(p, str) else [str(t) for t in p] for p in prompt]


def _echo_choice(index: int, tokens: list[str]) -> dict:
    token_logprobs: list[float | None] = [None]
    top: list[dict | None] = [None]
    for prev, tok in zip(tokens, tokens[1:], strict=False):
        lp = _logprob(prev, tok)
        token_logprobs.append(lp)
        top.append({tok: lp})  # the given token is always "greedy" here
    generated = _logprob(tokens[-1] if tokens else "", "<gen>")
    return {
        "index": index,
        "text": "",
        "logprobs": {"tokens": tokens + ["x"], "token_logprobs": token_logprobs + [generated],
                     "top_logprobs": top + [{"x": generated}]},
        "finish_reason": "length",
    }


def _generated_text(tokens: list[str], sample_seed: int | None = None) -> str:
    """Deterministic fake answer. Like vLLM, a SAMPLED request (temperature > 0)
    depends on its seed, so repeats with different seeds give different answers."""
    seed = zlib.crc32(" ".join(tokens[-50:]).encode() + (b"|%d" % sample_seed if sample_seed is not None else b""))
    letter = "ABCD"[seed % 4]
    number = seed % 100
    return f" The answer is {letter}. #### {number}"


def _judge_reply(prompt: str) -> str | None:
    """Deterministic verdicts when the request is an MT-Bench judge prompt."""
    seed = zlib.crc32(prompt.encode())
    if "NOT_ATTEMPTED" in prompt and "Gold target:" in prompt:  # SimpleQA grader
        return "ABC"[seed % 3]
    if "[[rating]]" in prompt:
        return f"The response is reasonable. Rating: [[{seed % 10 + 1}]]"
    if "[[A]]" in prompt and "[[B]]" in prompt:
        return f"After comparing both answers: {['[[A]]', '[[B]]', '[[C]]'][seed % 3]}"
    return None


def create_app() -> FastAPI:
    """Build the FastAPI application."""
    app = FastAPI(title="evalkit mock vLLM")

    @app.get("/v1/models")
    def models() -> dict:
        return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]}

    @app.post("/v1/completions")
    async def completions(request: Request) -> dict:
        body = await request.json()
        prompts = _as_prompts(body.get("prompt", ""))
        if body.get("echo") and body.get("logprobs") is not None:
            choices = [_echo_choice(i, toks) for i, toks in enumerate(prompts)]
        else:
            sampling = float(body.get("temperature") or 0) > 0 and body.get("top_k") != 1  # top_k 1 = greedy
            sample_seed = body.get("seed") if sampling else None
            choices = [{"index": i, "text": _generated_text(t, sample_seed), "finish_reason": "stop"}
                       for i, t in enumerate(prompts)]
        return {"id": "cmpl-mock", "object": "text_completion", "created": int(time.time()),
                "model": body.get("model", MODEL_NAME), "choices": choices}

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> dict:
        body = await request.json()
        messages = body.get("messages") or [{"content": ""}]
        texts = [_text_of(m.get("content", "")) for m in messages]
        everything = "\n".join(texts)
        last = texts[-1]
        text = _judge_reply(everything) or _generated_text(last.split())
        return {"id": "chat-mock", "object": "chat.completion", "created": int(time.time()),
                "model": body.get("model", MODEL_NAME),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "stop"}]}

    return app


class MockServer:
    """Run the mock server in a background thread (for tests and `run --start-mock`)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        import uvicorn

        config = uvicorn.Config(create_app(), host=host, port=port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self.base_url = f"http://{host}:{port}/v1"

    def start(self, timeout_s: float = 10.0) -> MockServer:
        """Start serving and wait until the server accepts requests."""
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("mock server did not start")
            time.sleep(0.05)
        return self

    def stop(self) -> None:
        """Ask the server to exit and wait for the thread."""
        self._server.should_exit = True
        self._thread.join(timeout=10)


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the mock server in the foreground until Ctrl+C."""
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, log_level="info")
