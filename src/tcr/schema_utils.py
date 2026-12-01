"""Helpers for BFCL-style function schemas.

BFCL uses a few non-standard JSON-Schema type names ("dict", "float", "tuple",
"any"). This module converts them to standard JSON Schema (for prompts and for
Ollama's constrained decoding) and provides a *ground-truth-free* validator that
the "retry" fix uses. The validator only looks at the tool schemas, never at the
correct answer, so using its feedback is not cheating.
"""

from __future__ import annotations

import copy
import json
from typing import Any

BFCL_TO_JSON_TYPE = {
    "dict": "object",
    "object": "object",
    "float": "number",
    "number": "number",
    "integer": "integer",
    "string": "string",
    "boolean": "boolean",
    "array": "array",
    "tuple": "array",
    "any": None,  # no type constraint
}

# Keys we keep when showing a schema to a model / compiling it to a grammar.
_KEEP_KEYS = {"type", "description", "properties", "required", "items", "enum", "default"}


def convert_param_schema(p: Any, for_grammar: bool = False) -> Any:
    """Recursively convert one BFCL parameter schema to standard JSON Schema.

    for_grammar=True produces a stricter, leaner schema for constrained decoding:
    no descriptions/defaults, and `additionalProperties: false` on objects that
    list their properties.
    """
    if not isinstance(p, dict):
        return p
    out: dict[str, Any] = {}
    t = p.get("type")
    if isinstance(t, str):
        jt = BFCL_TO_JSON_TYPE.get(t, t)
        if jt is not None:
            out["type"] = jt
    for k, v in p.items():
        if k == "type" or k not in _KEEP_KEYS:
            continue
        if for_grammar and k in ("description", "default"):
            continue
        if k == "properties" and isinstance(v, dict):
            out["properties"] = {name: convert_param_schema(sub, for_grammar) for name, sub in v.items()}
        elif k == "items":
            out["items"] = convert_param_schema(v, for_grammar)
        elif k == "required" and isinstance(v, list):
            out["required"] = list(v)
        else:
            out[k] = copy.deepcopy(v)
    if for_grammar:
        # BFCL gold answers do not always respect `enum`, so the grammar does not enforce it
        # (enums are still shown in the prompt and still checked by the BFCL checker).
        out.pop("enum", None)
    if for_grammar and out.get("type") == "object" and "properties" in out:
        out["additionalProperties"] = False
        # only keep `required` entries that actually exist as properties
        req = [r for r in out.get("required", []) if r in out["properties"]]
        out["required"] = req
        # optional arguments may be null (BFCL gold answers use null for "not set")
        for name, sub in out["properties"].items():
            if name not in req and isinstance(sub, dict) and isinstance(sub.get("type"), str):
                sub["type"] = [sub["type"], "null"]
    return out


def tool_for_prompt(fn: dict) -> dict:
    """A clean, standard-JSON-Schema version of a BFCL function for prompting."""
    params = fn.get("parameters", {"type": "dict", "properties": {}})
    return {
        "name": fn["name"],
        "description": fn.get("description", ""),
        "parameters": convert_param_schema(params),
    }


def tool_for_ollama_native(fn: dict) -> dict:
    """Ollama/OpenAI-style tool definition for the native `tools` API field."""
    t = tool_for_prompt(fn)
    return {"type": "function", "function": t}


# ---------------------------------------------------------------------------
# Output-format schemas used for constrained decoding (Ollama `format`)
# ---------------------------------------------------------------------------

def envelope_schema(tool_names: list[str], with_final_answer: bool = False) -> dict:
    """Loose constraint: valid JSON envelope + tool name must be one of the tools.

    Arguments are only constrained to be *some* JSON object.
    """
    call = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "enum": list(tool_names)},
            "arguments": {"type": "object"},
        },
        "required": ["name", "arguments"],
    }
    schema = {
        "type": "object",
        "properties": {"tool_calls": {"type": "array", "items": call}},
        "required": ["tool_calls"],
    }
    if with_final_answer:
        schema["properties"]["final_answer"] = {"type": "string"}
        schema["required"].append("final_answer")
    return schema


def strict_schema(functions: list[dict], with_final_answer: bool = False) -> dict:
    """Strict constraint: each call must match one tool's full argument schema
    (required args present, no unknown args, JSON types respected)."""
    variants = []
    for fn in functions:
        params = convert_param_schema(fn.get("parameters", {"type": "dict", "properties": {}}), for_grammar=True)
        if params.get("type") != "object":
            params = {"type": "object"}
        variants.append(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": [fn["name"]]},
                    "arguments": params,
                },
                "required": ["name", "arguments"],
                "additionalProperties": False,
            }
        )
    items = variants[0] if len(variants) == 1 else {"anyOf": variants}
    schema = {
        "type": "object",
        "properties": {"tool_calls": {"type": "array", "items": items}},
        "required": ["tool_calls"],
    }
    if with_final_answer:
        schema["properties"]["final_answer"] = {"type": "string"}
        schema["required"].append("final_answer")
    return schema


# ---------------------------------------------------------------------------
# Ground-truth-free validator (used by the "retry" fix and by the agent env)
# ---------------------------------------------------------------------------

def _type_ok(value: Any, bfcl_type: str | None) -> bool:
    if bfcl_type is None or bfcl_type == "any":
        return True
    if bfcl_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if bfcl_type in ("float", "number"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if bfcl_type == "string":
        return isinstance(value, str)
    if bfcl_type == "boolean":
        return isinstance(value, bool)
    if bfcl_type in ("array", "tuple"):
        return isinstance(value, list)
    if bfcl_type in ("dict", "object"):
        return isinstance(value, dict)
    return True  # unknown type names: do not block


def validate_call(call: dict, functions: list[dict]) -> list[str]:
    """Return a list of human-readable problems with ONE call (empty = looks valid).

    Checks only what the schema says; it never looks at the correct answer.
    """
    problems: list[str] = []
    by_name = {f["name"]: f for f in functions}
    name = call.get("name")
    if name not in by_name:
        problems.append(
            f"Unknown tool {json.dumps(name)}. Available tools: {', '.join(sorted(by_name))}."
        )
        return problems
    fn = by_name[name]
    params = fn.get("parameters", {}) or {}
    props = params.get("properties", {}) or {}
    required = params.get("required", []) or []
    args = call.get("arguments")
    if not isinstance(args, dict):
        problems.append(f"Arguments for {name} must be a JSON object.")
        return problems
    for r in required:
        if r not in args:
            problems.append(f"Missing required argument {json.dumps(r)} for tool {name}.")
    for k, v in args.items():
        if k not in props:
            problems.append(
                f"Unknown argument {json.dumps(k)} for tool {name}. Allowed arguments: {', '.join(props) or '(none)'}."
            )
            continue
        spec = props[k] or {}
        t = spec.get("type")
        if v is None and k not in required:
            continue  # null = "not set" for an optional argument (allowed, as in BFCL gold answers)
        if not _type_ok(v, t):
            problems.append(
                f"Argument {json.dumps(k)} of tool {name} should be of type {BFCL_TO_JSON_TYPE.get(t, t)}, got {type(v).__name__}."
            )
            continue
        if "enum" in spec and isinstance(spec["enum"], list) and v not in spec["enum"]:
            problems.append(f"Argument {json.dumps(k)} of tool {name} must be one of {spec['enum']}.")
    return problems


def _json_type_ok(v: Any, t: Any) -> bool:
    if t is None:
        return True
    if isinstance(t, list):
        return any(_json_type_ok(v, x) for x in t)
    return {
        "null": v is None,
        "boolean": isinstance(v, bool),
        "integer": isinstance(v, int) and not isinstance(v, bool),
        "number": isinstance(v, (int, float)) and not isinstance(v, bool),
        "string": isinstance(v, str),
        "array": isinstance(v, list),
        "object": isinstance(v, dict),
    }.get(t, True)


def _value_ok(v: Any, sch: dict) -> bool:
    if not isinstance(sch, dict):
        return True
    if not _json_type_ok(v, sch.get("type")):
        return False
    if isinstance(v, list) and isinstance(sch.get("items"), dict):
        return all(_value_ok(x, sch["items"]) for x in v)
    if isinstance(v, dict) and "properties" in sch:
        props = sch["properties"]
        if sch.get("additionalProperties") is False and any(k not in props for k in v):
            return False
        if any(r not in v for r in sch.get("required", [])):
            return False
        return all(_value_ok(x, props[k]) for k, x in v.items() if k in props)
    return True


def strict_compatible(call: dict, fn: dict) -> bool:
    """Would `call` be allowed by strict_schema([fn])? (no external jsonschema needed)"""
    if call.get("name") != fn["name"]:
        return False
    params = convert_param_schema(fn.get("parameters", {"type": "dict", "properties": {}}), for_grammar=True)
    if params.get("type") != "object":
        return isinstance(call.get("arguments"), dict)
    return _value_ok(call.get("arguments"), params)
