"""Single-turn strategies (the 'cheap fixes').

baseline             prompt-only JSON protocol, free decoding
json_mode            Ollama JSON mode (format="json"): output must be *some* JSON
constrained_envelope JSON-schema constrained decoding: valid envelope + tool name enum
constrained_strict   JSON-schema constrained decoding with each tool's full argument schema
retry                baseline + up to N rounds of ground-truth-free validator feedback
self_check           baseline + one self-verification pass by the same model
envelope_retry       constrained_envelope + retry (combination)
native               Ollama native tool calling (`tools` field), no JSON instructions

Every strategy returns a record dict that is written as one JSONL line.
"""

from __future__ import annotations

import json
from typing import Any

from .backends import Backend, ChatResult
from .parsing import ParseResult, parse_model_output, parse_native_tool_calls
from .prompts import retry_feedback, self_check_prompt, system_prompt
from .schema_utils import envelope_schema, strict_schema, tool_for_ollama_native, validate_call
from .taxonomy import evaluate_single

STRATEGIES = [
    "baseline",
    "json_mode",
    "constrained_envelope",
    "constrained_strict",
    "retry",
    "self_check",
    "envelope_retry",
    "native",
]


def build_messages(case: dict, template: int) -> list[dict]:
    sys_txt = system_prompt(case["functions"], template)
    extra_sys = [m["content"] for m in case["messages"] if m["role"] == "system"]
    if extra_sys:
        sys_txt += "\n\nAdditional instructions from the application:\n" + "\n".join(extra_sys)
    msgs = [{"role": "system", "content": sys_txt}]
    msgs += [{"role": m["role"], "content": m["content"]} for m in case["messages"] if m["role"] != "system"]
    return msgs


def user_text(case: dict) -> str:
    return "\n".join(m["content"] for m in case["messages"] if m["role"] == "user")


def _format_for(strategy: str, case: dict) -> Any:
    if strategy == "json_mode":
        return "json"
    if strategy in ("constrained_envelope", "envelope_retry"):
        return envelope_schema([f["name"] for f in case["functions"]])
    if strategy == "constrained_strict":
        return strict_schema(case["functions"])
    return None


def _validator_problems(pr: ParseResult, case: dict) -> list[str]:
    """Ground-truth-free problems: parse failures and schema violations only."""
    if not pr.ok:
        if pr.error == "prose_answer":
            # For a prose answer we cannot know whether a call was needed, so we do not
            # push the model to call a tool; we only ask for the required format.
            return ["Your answer was not in the required JSON format."]
        return [f"Your answer was not valid JSON in the required format ({pr.error})."]
    probs = []
    for c in pr.calls:
        probs.extend(validate_call(c, case["functions"]))
    return probs


class _Acc:
    """Accumulates cost over several model calls."""

    def __init__(self):
        self.n_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.latency_s = 0.0
        self.outputs: list[str] = []
        self.transport_error: str | None = None

    def add(self, r: ChatResult, shown: str):
        self.n_calls += 1
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        self.latency_s += r.latency_s
        self.outputs.append(shown)
        if r.error:
            self.transport_error = r.error


def run_case(backend: Backend, case: dict, strategy: str, template: int = 0, max_retries: int = 2) -> dict:
    acc = _Acc()
    first_eval = None
    retries_used = 0
    self_check_changed = None

    if strategy == "native":
        msgs = [{"role": m["role"], "content": m["content"]} for m in case["messages"]]
        tools = [tool_for_ollama_native(f) for f in case["functions"]]
        r = backend.chat(msgs, tools=tools)
        acc.add(r, json.dumps({"content": r.content, "tool_calls": r.tool_calls}, ensure_ascii=False))
        pr = parse_native_tool_calls({"content": r.content, "tool_calls": r.tool_calls})
    else:
        msgs = build_messages(case, template)
        fmt = _format_for(strategy, case)
        r = backend.chat(msgs, fmt=fmt)
        acc.add(r, r.content)
        pr = parse_model_output(r.content)

        if strategy in ("retry", "envelope_retry") and not acc.transport_error:
            first_eval = evaluate_single(case, pr)
            convo = list(msgs) + [{"role": "assistant", "content": r.content}]
            while retries_used < max_retries:
                probs = _validator_problems(pr, case)
                if not probs:
                    break
                # a prose answer to an irrelevance-style request is acceptable: don't force JSON twice
                if not pr.ok and pr.error == "prose_answer" and retries_used >= 1:
                    break
                retries_used += 1
                convo.append({"role": "user", "content": retry_feedback(probs)})
                r = backend.chat(convo, fmt=fmt)
                acc.add(r, r.content)
                if r.error:
                    break
                convo.append({"role": "assistant", "content": r.content})
                pr = parse_model_output(r.content)

        elif strategy == "self_check" and not acc.transport_error:
            first_eval = evaluate_single(case, pr)
            prev = r.content
            sc_msgs = [
                {"role": "system", "content": "You are a careful reviewer of tool calls. Answer with JSON only."},
                {"role": "user", "content": self_check_prompt(case["functions"], user_text(case), prev)},
            ]
            r2 = backend.chat(sc_msgs)
            acc.add(r2, r2.content)
            if not r2.error:
                pr2 = parse_model_output(r2.content)
                # if the reviewer output is unusable, keep the original answer
                if pr2.ok:
                    self_check_changed = _canon(pr2.calls) != _canon(pr.calls) if pr.ok else True
                    pr = pr2
                else:
                    self_check_changed = False

    ev = evaluate_single(case, pr) if not acc.transport_error else {"correct": None, "failure": None, "checker_error_type": None}
    return {
        "id": case["id"],
        "base_id": case["base_id"],
        "category": case["category"],
        "variant": case["variant"],
        "n_tools": case["n_tools"],
        "model": backend.name,
        "strategy": strategy,
        "template": template if strategy != "native" else -1,
        "correct": ev["correct"],
        "failure": ev["failure"],
        "checker_error_type": ev["checker_error_type"],
        "first_attempt_correct": (first_eval or ev)["correct"],
        "first_attempt_failure": (first_eval or ev)["failure"],
        "retries_used": retries_used,
        "self_check_changed": self_check_changed,
        "parse_ok": pr.ok,
        "parse_error": pr.error,
        "repairs": sorted(set(pr.repairs)),
        "pred_calls": pr.calls,
        "n_model_calls": acc.n_calls,
        "prompt_tokens": acc.prompt_tokens,
        "completion_tokens": acc.completion_tokens,
        "latency_s": round(acc.latency_s, 3),
        "raw_outputs": acc.outputs,
        "transport_error": acc.transport_error,
    }


def _canon(calls: list[dict]) -> str:
    return json.dumps(sorted(json.dumps(c, sort_keys=True) for c in calls))
