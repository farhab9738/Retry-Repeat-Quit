"""Build a concrete gold call from BFCL possible answers (first acceptable value per argument)."""

from __future__ import annotations

OMIT = object()


def _first_option(options):
    for o in options:
        if o != "":
            return o
    return OMIT


def _materialize(v):
    if isinstance(v, dict):  # dict-typed parameter: each key maps to a list of options
        out = {}
        for k, opts in v.items():
            o = _first_option(opts) if isinstance(opts, list) else opts
            if o is not OMIT:
                out[k] = _materialize(o)
        return out
    if isinstance(v, list):
        return [_materialize(e) if isinstance(e, dict) else e for e in v]
    return v


def gold_calls(case: dict) -> list[dict]:
    """One concrete correct call per gold entry. Among the acceptable values of an
    argument we prefer the first one whose JSON type matches the declared schema."""
    from .schema_utils import _value_ok, convert_param_schema

    fns = {f["name"]: f for f in case.get("functions", [])}
    calls = []
    for g in case["ground_truth"]:
        name = list(g.keys())[0]
        props = {}
        if name in fns:
            props = convert_param_schema(fns[name].get("parameters", {}), for_grammar=True).get("properties", {})
        args = {}
        for p, opts in g[name].items():
            cands = [o for o in opts if o != ""] if isinstance(opts, list) else [opts]
            if not cands:
                continue  # optional and best omitted
            mats = [_materialize(o) for o in cands]
            fitting = [m for m in mats if p in props and _value_ok(m, props[p])]
            args[p] = fitting[0] if fitting else mats[0]
        calls.append({"name": name, "arguments": args})
    return calls
