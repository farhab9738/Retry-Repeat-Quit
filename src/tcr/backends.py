"""Model backends.

* OllamaBackend - talks to a local Ollama server (http://localhost:11434) using
  the documented /api/chat endpoint (non-streaming).
* MockBackend   - a scripted fake model used by the test-suite and the
  `--dry-run` mode so the whole pipeline can be checked without any model.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import requests


@dataclass
class ChatResult:
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    thinking: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None  # transport / server error (not a model mistake)

    def message(self) -> dict:
        m: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            m["tool_calls"] = self.tool_calls
        return m


class Backend:
    name: str = "backend"
    context: Any = None  # set by the runner; only mock backends use it

    def chat(self, messages: list[dict], fmt: Any = None, tools: list[dict] | None = None) -> ChatResult:
        raise NotImplementedError


class OllamaBackend(Backend):
    def __init__(
        self,
        model: str,
        host: str | None = None,
        num_ctx: int = 8192,
        num_predict: int = 512,
        temperature: float = 0.0,
        seed: int = 42,
        think: bool | None = None,
        timeout_s: int = 600,
        keep_alive: str = "30m",
        max_transport_retries: int = 3,
    ):
        self.model = model
        self.name = model
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.options = {
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "temperature": temperature,
            "seed": seed,
        }
        self.think = think
        self.timeout_s = timeout_s
        self.keep_alive = keep_alive
        self.max_transport_retries = max_transport_retries

    def chat(self, messages, fmt=None, tools=None) -> ChatResult:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": self.options,
            "keep_alive": self.keep_alive,
        }
        if fmt is not None:
            body["format"] = fmt
        if tools:
            body["tools"] = tools
        if self.think is not None:
            body["think"] = self.think
        last_err = None
        for attempt in range(self.max_transport_retries):
            t0 = time.time()
            try:
                r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout_s)
            except requests.RequestException as e:  # server down, timeout ...
                last_err = f"transport_error: {e}"
                time.sleep(2 * (attempt + 1))
                continue
            dt = time.time() - t0
            if r.status_code != 200:
                txt = r.text[:500]
                last_err = f"http_{r.status_code}: {txt}"
                # 4xx are not transient (e.g. "model does not support tools")
                if 400 <= r.status_code < 500:
                    break
                time.sleep(2 * (attempt + 1))
                continue
            data = r.json()
            msg = data.get("message", {}) or {}
            return ChatResult(
                content=msg.get("content", "") or "",
                tool_calls=msg.get("tool_calls") or [],
                thinking=msg.get("thinking"),
                prompt_tokens=int(data.get("prompt_eval_count") or 0),
                completion_tokens=int(data.get("eval_count") or 0),
                latency_s=dt,
            )
        return ChatResult(error=last_err or "unknown_error")

    # --- convenience helpers used by scripts/00_check_setup.py ---------------
    def server_ok(self) -> bool:
        try:
            return requests.get(f"{self.host}/api/version", timeout=5).status_code == 200
        except requests.RequestException:
            return False

    def installed_models(self) -> list[str]:
        r = requests.get(f"{self.host}/api/tags", timeout=10)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]


class MockBackend(Backend):
    """Scripted fake model. `policy(messages, fmt, tools, context) -> str | ChatResult`.

    The runner sets `backend.context` to the current case/task so that test policies
    can produce gold (or deliberately wrong) answers. Real backends ignore it.
    """

    def __init__(self, policy: Callable[..., Any], name: str = "mock"):
        self.policy = policy
        self.name = name
        self.calls = 0
        self.context = None

    def chat(self, messages, fmt=None, tools=None) -> ChatResult:
        self.calls += 1
        out = self.policy(messages, fmt, tools, self.context)
        if isinstance(out, ChatResult):
            return out
        return ChatResult(content=out, prompt_tokens=sum(len(m.get("content", "")) // 4 for m in messages),
                          completion_tokens=len(out) // 4, latency_s=0.001)


def backend_name(model_cfg: dict) -> str:
    """Name under which results are stored. A model run with thinking ON gets its own name
    ("qwen3:8b+think") so that it never mixes with the same tag run with thinking off."""
    if model_cfg.get("name"):
        return str(model_cfg["name"])
    return model_cfg["tag"] + ("+think" if model_cfg.get("think") is True else "")


def make_backend(model_cfg: dict, gen_cfg: dict) -> Backend:
    """Create a backend from config dicts (see configs/*.yaml). A model entry may override
    `num_predict` (thinking models need room for their reasoning before the answer)."""
    b = OllamaBackend(
        model=model_cfg["tag"],
        host=gen_cfg.get("host"),
        num_ctx=int(model_cfg.get("num_ctx", gen_cfg.get("num_ctx", 8192))),
        num_predict=int(model_cfg.get("num_predict", gen_cfg.get("num_predict", 512))),
        temperature=float(gen_cfg.get("temperature", 0.0)),
        seed=int(gen_cfg.get("seed", 42)),
        think=model_cfg.get("think"),
        timeout_s=int(gen_cfg.get("timeout_s", 600)),
    )
    b.name = backend_name(model_cfg)
    return b


def dumps_compact(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))
