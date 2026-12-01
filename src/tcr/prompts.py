"""Prompt templates.

Three paraphrased single-turn templates (T0, T1, T2) let us measure prompt
sensitivity: recent work found conclusions about small/quantized agents can flip
across prompts, so results should be reported over several templates.
"""

from __future__ import annotations

import json

from .schema_utils import tool_for_prompt

OUTPUT_SPEC = (
    '{"tool_calls": [{"name": "<tool name>", "arguments": {"<arg>": <value>, ...}}]}'
)


def _tools_json(functions: list[dict]) -> str:
    return json.dumps([tool_for_prompt(f) for f in functions], indent=1, ensure_ascii=False)


def _tools_signatures(functions: list[dict]) -> str:
    lines = []
    for f in functions:
        t = tool_for_prompt(f)
        props = t["parameters"].get("properties", {})
        req = set(t["parameters"].get("required", []))
        args = []
        for k, v in props.items():
            typ = v.get("type", "any")
            extra = ""
            if "enum" in v:
                extra = f", one of {v['enum']}"
            desc = v.get("description", "")
            args.append(f"    - {k} ({typ}{', required' if k in req else ', optional'}{extra}): {desc}")
        lines.append(f"* {t['name']}: {t['description']}")
        lines.extend(args if args else ["    (no arguments)"])
    return "\n".join(lines)


def system_prompt(functions: list[dict], template: int = 0) -> str:
    if template == 0:
        return (
            "You are a function-calling assistant. You have access to the following tools, "
            "described in JSON Schema:\n"
            f"{_tools_json(functions)}\n\n"
            "Given the user's request, decide which tool call(s) are needed and fill in the arguments "
            "using values from the request. If several independent calls are needed, list all of them.\n"
            "Respond ONLY with a JSON object of this exact form and nothing else:\n"
            f"{OUTPUT_SPEC}\n"
            'If none of the tools can be used to satisfy the request, respond with {"tool_calls": []}.'
        )
    if template == 1:
        return (
            "You can call the tools listed below.\n\n"
            "TOOLS\n"
            f"{_tools_signatures(functions)}\n\n"
            "INSTRUCTIONS\n"
            "1. Read the user message.\n"
            "2. Choose the tool(s) that do what the user asks. Use only the tools above and only the "
            "argument names listed for each tool.\n"
            "3. Output a single JSON object, with no explanation and no markdown:\n"
            f"   {OUTPUT_SPEC}\n"
            '4. If no listed tool fits the request, output {"tool_calls": []}.'
        )
    if template == 2:
        return (
            "Available functions (JSON):\n"
            f"{_tools_json(functions)}\n\n"
            "Task: convert the user's message into function calls. "
            "Reply with JSON only, formatted as "
            f"{OUTPUT_SPEC}. "
            'Use an empty list ({"tool_calls": []}) when no function applies. '
            "Never invent functions or arguments that are not defined above."
        )
    raise ValueError(f"unknown template {template}")


def retry_feedback(problems: list[str]) -> str:
    """Message sent back to the model by the ground-truth-free validator."""
    bullet = "\n".join(f"- {p}" for p in problems)
    return (
        "Your previous answer could not be executed:\n"
        f"{bullet}\n"
        "Please fix these problems and answer again with ONLY the JSON object "
        f"{OUTPUT_SPEC}."
    )


def self_check_prompt(functions: list[dict], user_text: str, previous_output: str) -> str:
    """One-pass self-verification: the model reviews its own call(s)."""
    return (
        "You are reviewing a proposed set of tool calls before they are executed.\n\n"
        f"Available tools (JSON Schema):\n{_tools_json(functions)}\n\n"
        f"User request:\n{user_text}\n\n"
        f"Proposed answer:\n{previous_output}\n\n"
        "Check carefully: (1) is each chosen tool the right one for the request, or should no tool be "
        "called? (2) are all required arguments present? (3) are there arguments that the tool does not "
        "define? (4) are argument values and types taken correctly from the request? (5) is the number "
        "of calls right?\n"
        "Then output the corrected final answer (or the same answer if it is already correct) as ONLY "
        f"the JSON object {OUTPUT_SPEC}. "
        'Use {"tool_calls": []} if no tool should be called.'
    )


# ---------------------------------------------------------------------------
# Multi-step agent prompts
# ---------------------------------------------------------------------------

AGENT_OUTPUT_SPEC = (
    '{"tool_calls": [{"name": "<tool name>", "arguments": {...}}], "final_answer": ""}'
)


def agent_system_prompt(functions: list[dict]) -> str:
    return (
        "You are an agent that solves the user's task by calling tools step by step.\n"
        "Available tools (JSON Schema):\n"
        f"{_tools_json(functions)}\n\n"
        "At every step respond with ONLY one JSON object:\n"
        f"- to call tools: {AGENT_OUTPUT_SPEC}\n"
        '- to finish: {"tool_calls": [], "final_answer": "<your answer to the user>"}\n'
        "After each call you will receive the tool result. Use the results to continue. "
        "Give a short final answer that contains the requested value. "
        "If the task cannot be completed (for example the requested item does not exist), "
        "finish and say so in the final answer instead of repeating calls."
    )


def agent_native_system_prompt() -> str:
    """System prompt for the `native` condition: the tools are passed through the runtime's tools API,
    so the prompt does not describe them or prescribe a JSON format."""
    return (
        "You are an agent that solves the user's task by calling the available tools step by step. "
        "After each call you will receive the tool result. Use the results to continue. "
        "When you are done, reply with a short final answer that contains the requested value. "
        "If the task cannot be completed (for example the requested item does not exist), "
        "finish and say so in the final answer instead of repeating calls."
    )


def agent_tool_result_message(results: list[dict]) -> str:
    return "Tool results:\n" + json.dumps(results, ensure_ascii=False)


def agent_loop_guard_message(call: dict, previous_result: object) -> str:
    return (
        f"Note: you already called {call.get('name')} with exactly these arguments "
        f"({json.dumps(call.get('arguments'), ensure_ascii=False)}) and received: "
        f"{json.dumps(previous_result, ensure_ascii=False)}. Repeating the same call will not "
        "change the result. Use that result to continue, try a different step, or finish with a "
        "final_answer."
    )
