"""Correctness (official BFCL AST checker) + failure taxonomy for single-turn cases.

The *verdict* (correct / incorrect) always comes from the vendored BFCL checker
(or, for irrelevance cases, from "did the model call any tool?"). The taxonomy
only *explains* incorrect outputs, so it can never disagree with the verdict.

Single-turn failure categories (first matching rule wins):
  malformed_output   - output was a broken JSON attempt / unusable structure
  no_call            - a call was needed but the model called nothing
                       (empty list or a prose answer)
  spurious_call      - no tool fits (irrelevance) but the model called one
  wrong_call_count   - number of calls differs from the gold number
  hallucinated_tool  - called a tool name that is not in the provided list
  wrong_tool         - called an existing tool, but not the correct one
  missing_required_arg
  invented_arg       - passed an argument the tool does not define
  wrong_arg_type
  wrong_arg_value    - right tool & argument names, wrong value(s)
  other              - anything the checker rejects that is not covered above
"""

from __future__ import annotations

from .bfcl_ast_checker import Language, ast_checker, simple_function_checker
from .parsing import ParseResult

FAILURE_CATEGORIES = [
    "malformed_output",
    "no_call",
    "spurious_call",
    "wrong_call_count",
    "hallucinated_tool",
    "wrong_tool",
    "missing_required_arg",
    "invented_arg",
    "wrong_arg_type",
    "wrong_arg_value",
    "other",
]

_MODEL_NAME_FOR_CHECKER = "local"  # only used by the (identity) name converter


def _to_bfcl_output(calls: list[dict]) -> list[dict]:
    return [{c["name"]: c["arguments"]} for c in calls]


def run_checker(case: dict, calls: list[dict]) -> dict:
    try:
        return ast_checker(
            case["functions"],
            _to_bfcl_output(calls),
            case["ground_truth"],
            Language.PYTHON,
            case["checker_category"],
            _MODEL_NAME_FOR_CHECKER,
        )
    except Exception as e:  # malformed argument structures can crash the checker
        return {"valid": False, "error": [f"checker exception: {e!r}"], "error_type": "checker_exception"}


def _classify_one(case: dict, call: dict, gold: dict) -> str:
    """Classify a single predicted call against one gold call."""
    names = {f["name"] for f in case["functions"]}
    gold_name = list(gold.keys())[0]
    if call["name"] not in names:
        return "hallucinated_tool"
    if call["name"] != gold_name:
        return "wrong_tool"
    if not isinstance(call["arguments"], dict):
        return "malformed_output"
    fn = next(f for f in case["functions"] if f["name"] == gold_name)
    props = (fn.get("parameters") or {}).get("properties", {}) or {}
    if any(k not in props for k in call["arguments"]):
        return "invented_arg"
    try:
        res = simple_function_checker(fn, {call["name"]: call["arguments"]}, gold, Language.PYTHON, _MODEL_NAME_FOR_CHECKER)
    except Exception:
        return "malformed_output"
    et = res.get("error_type", "")
    if res.get("valid"):
        return "correct"
    if "missing_required" in et:
        return "missing_required_arg"
    if "unexpected_param" in et:
        # defined by the schema but not allowed by the gold answer
        return "wrong_arg_value"
    if et.startswith("type_error"):
        return "wrong_arg_type"
    if et.startswith("value_error") or "missing_optional" in et or et.startswith("dict_checker") or et.startswith("list_dict_checker"):
        return "wrong_arg_value"
    return "other"


def evaluate_single(case: dict, pr: ParseResult) -> dict:
    """Return {"correct": bool, "failure": str|None, "checker_error_type": str|None}."""
    expect_call = case["expect_call"]
    if not pr.ok:
        if not expect_call:
            # no decodable call at all -> the model did not call a tool -> correct abstention
            return {"correct": True, "failure": None, "checker_error_type": None}
        if pr.error == "prose_answer" or pr.error == "empty_output":
            return {"correct": False, "failure": "no_call", "checker_error_type": pr.error}
        return {"correct": False, "failure": "malformed_output", "checker_error_type": pr.error}

    calls = pr.calls
    if not expect_call:
        if calls:
            return {"correct": False, "failure": "spurious_call", "checker_error_type": "irrelevance_called"}
        return {"correct": True, "failure": None, "checker_error_type": None}

    if not calls:
        return {"correct": False, "failure": "no_call", "checker_error_type": "empty_tool_calls"}

    res = run_checker(case, calls)
    if res.get("valid"):
        return {"correct": True, "failure": None, "checker_error_type": None}
    et = res.get("error_type")
    gt = case["ground_truth"]

    if len(calls) != len(gt):
        # still report a tool-name problem if *all* calls use a non-existent/wrong tool
        return {"correct": False, "failure": "wrong_call_count", "checker_error_type": et}

    # Same number of calls. First remove every (gold, prediction) pair that matches exactly,
    # then explain the first gold call that is left over using the left-over predictions
    # (predictions with the gold tool's name are preferred as the explanation).
    rem_pred = list(calls)
    rem_gold = []
    for g in gt:
        hit = next((c for c in rem_pred if _classify_one(case, c, g) == "correct"), None)
        if hit is None:
            rem_gold.append(g)
        else:
            rem_pred.remove(hit)
    if not rem_gold:
        return {"correct": False, "failure": "other", "checker_error_type": et}
    g = rem_gold[0]
    g_name = list(g.keys())[0]
    candidates = [c for c in rem_pred if c["name"] == g_name] or rem_pred
    cat = _classify_one(case, candidates[0], g)
    return {"correct": False, "failure": cat if cat != "correct" else "other", "checker_error_type": et}
