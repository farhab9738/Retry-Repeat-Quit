"""Parse a model's raw text into a list of tool calls.

Protocol (prompt-based): the model must answer with
    {"tool_calls": [{"name": "...", "arguments": {...}}, ...]}
(optionally with "final_answer": "..." in the multi-step agent setting).

The parser is deliberately *moderately lenient*: it strips markdown code fences
and <think> blocks, finds the first balanced JSON value, and accepts a few
near-miss shapes (a bare call object, a bare list of calls, "parameters" instead
of "arguments", arguments encoded as a JSON string). Every such repair is
recorded in `ParseResult.repairs` so that the paper can report how often it
happened. Anything else is a *malformed output*.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


@dataclass
class ParseResult:
    ok: bool
    calls: list[dict] = field(default_factory=list)  # [{"name": str, "arguments": dict}]
    final_answer: str | None = None
    repairs: list[str] = field(default_factory=list)
    error: str | None = None


def _first_json_value(text: str) -> tuple[Any, str] | None:
    """Return (value, kind) for the first decodable JSON object/array in text."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                val, _end = dec.raw_decode(text[i:])
                return val, ("object" if ch == "{" else "array")
            except json.JSONDecodeError:
                continue
    return None


def _normalize_call(c: Any, repairs: list[str]) -> dict | None:
    if not isinstance(c, dict):
        return None
    # OpenAI-style {"type": "function", "function": {...}}
    if "function" in c and isinstance(c["function"], dict) and "name" in c["function"]:
        repairs.append("unwrapped_function_key")
        c = c["function"]
    name = c.get("name")
    if not isinstance(name, str):
        return None
    if "arguments" in c:
        args = c["arguments"]
    elif "parameters" in c:
        repairs.append("parameters_key")
        args = c["parameters"]
    elif "args" in c:
        repairs.append("args_key")
        args = c["args"]
    else:
        repairs.append("missing_arguments_key")
        args = {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
            repairs.append("arguments_as_string")
        except json.JSONDecodeError:
            return {"name": name, "arguments": args}  # keep; classifier will flag
    return {"name": name, "arguments": args}


def parse_model_output(text: str | None) -> ParseResult:
    if text is None:
        return ParseResult(ok=False, error="empty_output")
    text = _THINK_RE.sub("", text).strip()
    repairs: list[str] = []
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
        repairs.append("code_fence")
    if not text:
        return ParseResult(ok=False, error="empty_output")
    found = _first_json_value(text)
    if found is None:
        # "{" present but nothing decodes -> a broken JSON attempt;
        # no braces at all -> the model answered in prose instead of calling.
        err = "broken_json" if ("{" in text or "[" in text) else "prose_answer"
        return ParseResult(ok=False, error=err, repairs=repairs)
    val, kind = found
    if kind == "object" and text.lstrip()[:1] != "{":
        repairs.append("text_around_json")
    final_answer = None
    calls_raw: Any
    if isinstance(val, dict) and "tool_calls" in val:
        calls_raw = val["tool_calls"]
        fa = val.get("final_answer")
        if isinstance(fa, str):
            final_answer = fa
        if calls_raw is None:
            calls_raw = []
        if isinstance(calls_raw, dict):
            repairs.append("tool_calls_not_list")
            calls_raw = [calls_raw]
    elif isinstance(val, dict) and "final_answer" in val:
        calls_raw = []
        fa = val.get("final_answer")
        final_answer = fa if isinstance(fa, str) else json.dumps(fa)
    elif isinstance(val, dict) and ("name" in val or "function" in val):
        repairs.append("bare_call_object")
        calls_raw = [val]
    elif isinstance(val, list):
        repairs.append("bare_call_list")
        calls_raw = val
    else:
        return ParseResult(ok=False, error="unrecognized_json_shape", repairs=repairs)
    if not isinstance(calls_raw, list):
        return ParseResult(ok=False, error="tool_calls_not_list", repairs=repairs)
    calls = []
    for c in calls_raw:
        nc = _normalize_call(c, repairs)
        if nc is None:
            return ParseResult(ok=False, error="bad_call_item", repairs=repairs)
        calls.append(nc)
    return ParseResult(ok=True, calls=calls, final_answer=final_answer, repairs=repairs)


def parse_native_tool_calls(message: dict) -> ParseResult:
    """Parse Ollama native `message.tool_calls` (used by the `native` strategy)."""
    tcs = message.get("tool_calls") or []
    repairs: list[str] = []
    calls = []
    for tc in tcs:
        nc = _normalize_call(tc, repairs)
        if nc is None:
            return ParseResult(ok=False, error="bad_native_tool_call")
        calls.append(nc)
    if not calls:
        # model answered in text instead of calling a tool; maybe it wrote JSON in content
        content = (message.get("content") or "").strip()
        if content:
            pr = parse_model_output(content)
            if pr.ok and pr.calls:
                pr.repairs.append("native_calls_in_content")
                return pr
        return ParseResult(ok=True, calls=[], final_answer=content or None)
    return ParseResult(ok=True, calls=calls, repairs=repairs)
