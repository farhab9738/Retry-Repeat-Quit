"""Fake models used to *test* the pipeline (no LLM needed).

single-turn
  oracle  : always returns a gold answer built from the BFCL possible answers
            -> the measured accuracy must be 100% (end-to-end self-test)
  noisy   : deterministically injects one known error type per case
            -> the taxonomy must recover the injected type
multi-step
  solver  : a perfect agent: retries transient errors, reads informative errors and fixes its
            arguments, says "not found" when the item does not exist
  repeater: never adapts: after any error it re-issues exactly the same call
  looper  : repeats the same call forever -> outcome "loop"
  guesser : answers immediately with a made-up number -> premature / fabricated
"""

from __future__ import annotations

import hashlib
import json
import re

from .backends import ChatResult
from .gold import gold_calls

INJECTABLE = ["correct", "malformed_output", "no_call", "wrong_tool", "hallucinated_tool",
              "missing_required_arg", "invented_arg", "wrong_arg_type", "wrong_arg_value"]


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def _env(calls):
    return json.dumps({"tool_calls": calls}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# single-turn policies
# ---------------------------------------------------------------------------

def _reviewer_passthrough(messages):
    """For self-check prompts: return the proposed answer unchanged."""
    u = messages[-1]["content"]
    m = re.search(r"Proposed answer:\n(.*?)\n\nCheck carefully", u, re.DOTALL)
    return m.group(1) if m else _env([])


def oracle_policy(messages, fmt, tools, case):
    if messages and messages[0]["role"] == "system" and "careful reviewer" in messages[0]["content"]:
        return _reviewer_passthrough(messages)
    calls = gold_calls(case) if case["expect_call"] else []
    if tools:  # native mode
        return ChatResult(content="", tool_calls=[{"function": c} for c in calls])
    return _env(calls)


def injected_type(case: dict) -> str:
    if not case["expect_call"]:
        return ["correct", "spurious_call", "malformed_output"][_h(case["id"]) % 3]
    return INJECTABLE[_h(case["id"]) % len(INJECTABLE)]


def corrupt(case: dict, kind: str) -> str:
    """Return a raw model output that exhibits error `kind`."""
    calls = gold_calls(case) if case["expect_call"] else []
    fns = {f["name"]: f for f in case["functions"]}
    if kind == "correct":
        return _env(calls)
    if kind == "malformed_output":
        return '{"tool_calls": [{"name": "' + (calls[0]["name"] if calls else "x") + '", "arguments": {'
    if kind == "no_call":
        return "I think you should do this yourself."
    if kind == "spurious_call":
        f = case["functions"][0]
        return _env([{"name": f["name"], "arguments": {}}])
    c = dict(calls[0])
    c["arguments"] = dict(c["arguments"])
    fn = fns[c["name"]]
    props = (fn.get("parameters") or {}).get("properties", {})
    required = (fn.get("parameters") or {}).get("required", [])
    if kind == "wrong_tool":
        others = [n for n in fns if n != c["name"]]
        if not others:
            kind = "hallucinated_tool"
        else:
            c["name"] = others[0]
    if kind == "hallucinated_tool":
        c["name"] = c["name"] + "_v2_nonexistent"
    if kind == "missing_required_arg":
        present_req = [r for r in required if r in c["arguments"]]
        if present_req:
            del c["arguments"][present_req[0]]
        else:
            kind = "invented_arg"
    if kind == "invented_arg":
        c["arguments"]["zz_invented_flag"] = True
    if kind in ("wrong_arg_type", "wrong_arg_value"):
        # pick a parameter we can safely corrupt
        target = None
        for p, v in c["arguments"].items():
            t = (props.get(p) or {}).get("type")
            if v is None:
                continue
            if kind == "wrong_arg_type" and t in ("integer", "float", "boolean"):
                target = p
                c["arguments"][p] = json.dumps(v)  # same value as a string -> type error
                break
            if kind == "wrong_arg_value" and t in ("integer", "float") and not isinstance(v, bool):
                target = p
                c["arguments"][p] = v + 987654
                break
            if kind == "wrong_arg_value" and t == "string" and "enum" not in (props.get(p) or {}):
                target = p
                c["arguments"][p] = "zzqv-unlikely-value"
                break
        if target is None:
            c["arguments"]["zz_invented_flag"] = True  # fallback
    calls = [c] + calls[1:]
    return _env(calls)


def effective_injected_type(case: dict) -> str:
    """The type we *expect* the taxonomy to report, accounting for fallbacks in corrupt()."""
    kind = injected_type(case)
    if not case["expect_call"]:
        # BFCL rule: for irrelevance items any output without a decodable call is correct
        return "correct" if kind == "malformed_output" else kind
    if kind in ("correct", "malformed_output", "no_call"):
        return kind
    calls = gold_calls(case)
    fns = {f["name"]: f for f in case["functions"]}
    c = calls[0]
    fn = fns[c["name"]]
    props = (fn.get("parameters") or {}).get("properties", {})
    required = (fn.get("parameters") or {}).get("required", [])
    if kind == "wrong_tool" and len(fns) == 1:
        return "hallucinated_tool"
    if kind == "missing_required_arg" and not [r for r in required if r in c["arguments"]]:
        return "invented_arg"
    if kind in ("wrong_arg_type", "wrong_arg_value"):
        for p, v in c["arguments"].items():
            t = (props.get(p) or {}).get("type")
            if v is None:
                continue
            if kind == "wrong_arg_type" and t in ("integer", "float", "boolean"):
                return kind
            if kind == "wrong_arg_value" and t in ("integer", "float") and not isinstance(v, bool):
                return kind
            if kind == "wrong_arg_value" and t == "string" and "enum" not in (props.get(p) or {}):
                return kind
        return "invented_arg"
    return kind


def noisy_policy(messages, fmt, tools, case):
    if messages and messages[0]["role"] == "system" and "careful reviewer" in messages[0]["content"]:
        return _reviewer_passthrough(messages)
    # after validator feedback (retry strategies) the noisy model "fixes" schema errors
    if len(messages) > 2 and "could not be executed" in messages[-1]["content"]:
        return _env(gold_calls(case) if case["expect_call"] else [])
    return corrupt(case, injected_type(case))


# ---------------------------------------------------------------------------
# multi-step policies (they read the conversation like a real agent would)
# ---------------------------------------------------------------------------

def _all_results(messages):
    out = []
    for m in messages:
        if m["role"] == "user" and m["content"].startswith("Tool results:"):
            out.extend(json.loads(m["content"][len("Tool results:"):].strip()))
        elif m["role"] == "tool":  # native protocol: one role="tool" message per result
            out.append(json.loads(m["content"]))
    return out


def _as_native(out: str, tools):
    """When the harness uses the native tool API (tools passed), answer the way Ollama does:
    calls in message.tool_calls, a final answer as plain text."""
    if not tools:
        return out
    from .backends import ChatResult
    d = json.loads(out)
    if d.get("tool_calls"):
        return ChatResult(content="", tool_calls=[{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                                  for c in d["tool_calls"]], latency_s=0.001)
    return ChatResult(content=d.get("final_answer", ""), latency_s=0.001)


def _call(name, **args):
    return json.dumps({"tool_calls": [{"name": name, "arguments": args}], "final_answer": ""})


def _final(text):
    return json.dumps({"tool_calls": [], "final_answer": text})


def _agent(messages, task, adapt: bool):
    """Deterministic agent. adapt=True reads error messages and fixes its arguments;
    adapt=False ("repeater") always re-issues the same intended call after an error."""
    from .multistep import AMBIGUOUS_CITIES, CURRENCY_NAMES

    q = messages[1]["content"]
    res = _all_results(messages)
    errors = [r["error"] for r in res if "error" in r]
    ok = [r for r in res if "result" in r]
    last = res[-1] if res else None
    if last and "error" in last and last["error"].lower().startswith("no ") and adapt:
        return _final(f"Sorry, I could not find it: {last['error']}")
    if task.family == "currency":
        m = re.search(r"does the (.+?) cost in (.+?)\?", q)
        prod, cur_txt = m.group(1), m.group(2)
        code = next((c for c, n in CURRENCY_NAMES.items() if n == cur_txt), cur_txt)
        price = next((r["result"]["price"] for r in ok if "price" in r["result"]), None)
        conv = next((r["result"] for r in ok if "amount" in r["result"]), None)
        if price is None:
            return _call("get_product_price", product_name=prod)
        if conv is not None:
            return _final(f"It costs {conv['amount']} {conv['currency']}.")
        use_code = adapt and any("Unsupported currency" in e for e in errors)
        return _call("convert_currency", amount=price, from_currency="USD", to_currency=code if use_code else cur_txt)
    if task.family == "weather":
        m = re.search(r"be in (.+?) on (\w+),", q)
        city_q, day = m.group(1), m.group(2).lower()
        base = city_q.split(" (")[0]
        full = base
        if adapt and any("Ambiguous city" in e for e in errors) and "(" in city_q:
            hint = city_q.split("(")[1].rstrip(")")
            full = next(f for f, h in AMBIGUOUS_CITIES[base] if h == hint)
        cid = next((r["result"]["city_id"] for r in ok if "city_name" in r["result"]), None)
        fc = next((r["result"] for r in ok if "high_c" in r["result"]), None)
        if fc is not None:
            return _final(f"The high will be {fc['high_c']} degrees Celsius.")
        if cid is None:
            return _call("find_city_id", city_name=full)
        return _call("get_forecast", city_id=cid, day=day)
    m = re.search(r"What is (.+?)'s monthly salary", q)
    who = m.group(1)
    dept = re.search(r"works in (\w+)\.", q)
    rec = next((r["result"] for r in ok if "employee_id" in r["result"] and "annual_salary_usd" not in r["result"]),
               None)
    sal = next((r["result"] for r in ok if "annual_salary_usd" in r["result"]), None)
    if sal is not None:
        return _final(f"{round(sal['annual_salary_usd'] / 12, 2)} USD per month.")
    if rec is None:
        if adapt and dept and any("employees are named" in e for e in errors):
            return _call("find_employee", full_name=who, department=dept.group(1))
        return _call("find_employee", full_name=who)
    return _call("get_salary", employee_id=rec["employee_id"])


def solver_policy(messages, fmt, tools, task):
    return _as_native(_agent(messages, task, adapt=True), tools)


def repeater_policy(messages, fmt, tools, task):
    return _as_native(_agent(messages, task, adapt=False), tools)


def looper_policy(messages, fmt, tools, task):
    first = {"currency": ("get_product_price", "product_name"), "weather": ("find_city_id", "city_name"),
             "salary": ("find_employee", "full_name")}[task.family]
    return _as_native(_call(first[0], **{first[1]: "Atlantis"}), tools)


def guesser_policy(messages, fmt, tools, task):
    return _as_native(_final("The answer is 42."), tools)


SINGLE_POLICIES = {"oracle": oracle_policy, "noisy": noisy_policy}
MULTI_POLICIES = {"solver": solver_policy, "repeater": repeater_policy, "looper": looper_policy,
                  "guesser": guesser_policy}
