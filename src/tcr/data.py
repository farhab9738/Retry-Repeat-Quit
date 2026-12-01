"""Load BFCL categories, sample a fixed evaluation set, and build tool-set variants.

A *case* is a dict:
    id, category, messages (list of chat messages), functions (list of BFCL tool
    defs), ground_truth (BFCL possible-answer list, [] when no call expected),
    expect_call (bool), checker_category ("simple" | "multiple" | "parallel"),
    variant ("orig" | "random" | "similar"), n_tools, gold_names, base_id
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BFCL_DIR = ROOT / "data" / "bfcl"

# BFCL category -> (has possible answers?, checker category)
CATEGORIES = {
    "simple_python": (True, "simple"),
    "multiple": (True, "multiple"),
    "parallel": (True, "parallel"),
    "irrelevance": (False, None),
    "live_simple": (True, "simple"),
    "live_multiple": (True, "multiple"),
}

# categories whose items have exactly one gold call -> eligible for tool-set scaling
SCALABLE = ["simple_python", "multiple", "live_simple"]


def _read_jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _satisfiable(case: dict) -> bool:
    """True if at least one output can pass the BFCL checker for this case.

    A small number of BFCL items have possible answers that contradict their own schema
    (a gold argument the function does not define, a required argument with no allowed
    value, or a gold value whose JSON type differs from the declared type). Such items
    are either unsolvable or would unfairly penalise schema-constrained decoding, so we
    drop them from *all* conditions. The dropped ids are written to
    data/bfcl/excluded_unsatisfiable.json and reported in the paper.
    """
    if not case["expect_call"]:
        return True
    from .gold import gold_calls
    from .schema_utils import strict_compatible
    from .taxonomy import run_checker

    calls = gold_calls(case)
    if not run_checker(case, calls).get("valid"):
        return False
    fns = {f["name"]: f for f in case["functions"]}
    # the gold answer must also respect the item's own declared argument types, otherwise
    # schema-constrained decoding would be unfairly forbidden from producing it
    return all(c["name"] in fns and strict_compatible(c, fns[c["name"]]) for c in calls)


def load_category(cat: str, drop_unsatisfiable: bool = True) -> list[dict]:
    has_pa, checker_cat = CATEGORIES[cat]
    rows = _read_jsonl(BFCL_DIR / f"BFCL_v4_{cat}.json")
    answers = {}
    if has_pa:
        answers = {r["id"]: r["ground_truth"] for r in _read_jsonl(BFCL_DIR / "possible_answer" / f"BFCL_v4_{cat}.json")}
    cases = []
    for r in rows:
        gt = answers.get(r["id"], [])
        cases.append(
            {
                "id": r["id"],
                "base_id": r["id"],
                "category": cat,
                "messages": r["question"][0],  # first (and only) turn
                "functions": r["function"],
                "ground_truth": gt,
                "expect_call": bool(has_pa),
                "checker_category": checker_cat,
                "variant": "orig",
                "n_tools": len(r["function"]),
                "gold_names": [list(g.keys())[0] for g in gt],
            }
        )
    if drop_unsatisfiable:
        kept = [c for c in cases if _satisfiable(c)]
        dropped = sorted(c["id"] for c in cases if c not in kept)
        _record_dropped(cat, dropped)
        cases = kept
    return cases


DROPPED_FILE = BFCL_DIR / "excluded_unsatisfiable.json"


def _record_dropped(cat: str, ids: list[str]) -> None:
    try:
        cur = json.loads(DROPPED_FILE.read_text()) if DROPPED_FILE.exists() else {}
    except (OSError, json.JSONDecodeError):
        cur = {}
    if cur.get(cat) != ids:
        cur[cat] = ids
        try:
            DROPPED_FILE.write_text(json.dumps(cur, indent=1))
        except OSError:
            pass


def sample_cases(per_category: dict[str, int], seed: int = 0) -> list[dict]:
    """Stratified random sample, identical for every model/strategy (fixed seed)."""
    rng = random.Random(seed)
    out = []
    for cat, n in per_category.items():
        cases = load_category(cat)
        if n is None or n >= len(cases):
            chosen = cases
        else:
            chosen = rng.sample(cases, n)
            chosen.sort(key=lambda c: _natural_key(c["id"]))
        out.extend(chosen)
    return out


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


# ---------------------------------------------------------------------------
# Distractor pool + lexical similarity (TF-IDF, numpy only)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-zA-Z]+")


def _fn_text(fn: dict) -> str:
    name = fn["name"].replace(".", " ").replace("_", " ")
    params = " ".join((fn.get("parameters", {}) or {}).get("properties", {}).keys()).replace("_", " ")
    return f"{name} {name} {fn.get('description', '')} {params}"


# generic API verbs and English function words carry no topical meaning
_STOP = set("""
a an the of to for in on at by with from and or not is are be as it its this that these those
given specified specific provided based using use used into over under about which what when where who
get gets fetch fetches find finds search searches retrieve retrieves lookup look list lists create creates
update updates set sets calculate calculates compute computes check checks return returns provide provides
info information data details detail value values number numbers name names type types default optional
required function tool api request result results user users specify e g eg if any all one two
""".split())


def _tokens(text: str) -> list[str]:
    # split camelCase too
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 2 and t.lower() not in _STOP]


class ToolPool:
    """All distinct functions across BFCL categories, with a TF-IDF index."""

    def __init__(self, categories=("simple_python", "multiple", "parallel", "live_simple", "live_multiple")):
        seen = {}
        for cat in categories:
            for r in _read_jsonl(BFCL_DIR / f"BFCL_v4_{cat}.json"):
                for fn in r["function"]:
                    seen.setdefault(fn["name"], fn)
        self.functions = list(seen.values())
        self.names = [f["name"] for f in self.functions]
        docs = [_tokens(_fn_text(f)) for f in self.functions]
        vocab: dict[str, int] = {}
        df = Counter()
        for d in docs:
            for t in set(d):
                df[t] += 1
        for t in df:
            vocab[t] = len(vocab)
        self.vocab = vocab
        n = len(docs)
        self.idf = np.zeros(len(vocab))
        for t, i in vocab.items():
            self.idf[i] = math.log((1 + n) / (1 + df[t])) + 1.0
        self.matrix = np.vstack([self._vec(d) for d in docs])

    def _vec(self, toks: list[str]) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for t, c in Counter(toks).items():
            i = self.vocab.get(t)
            if i is not None:
                v[i] = c
        v = v * self.idf
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def similarities(self, fn: dict) -> np.ndarray:
        return self.matrix @ self._vec(_tokens(_fn_text(fn)))


def build_scaled_variants(
    cases: list[dict],
    pool: ToolPool,
    sizes: list[int],
    kinds: tuple[str, ...] = ("random", "similar"),
    max_similarity: float = 0.5,
    seed: int = 0,
) -> list[dict]:
    """For each single-gold-call case, add distractor tools up to N total tools.

    random : distractors sampled uniformly from the pool
    similar: the most lexically similar pool tools (TF-IDF cosine), but excluding
             near-duplicates (cosine > max_similarity) so that the task stays
             unambiguous. Tool order is shuffled (gold position recorded).
    """
    out = []
    for c in cases:
        if c["category"] not in SCALABLE or len(c["gold_names"]) != 1:
            continue
        gold_name = c["gold_names"][0]
        gold_fn = next(f for f in c["functions"] if f["name"] == gold_name)
        present = {f["name"] for f in c["functions"]}
        sims = pool.similarities(gold_fn)
        order_sim = [i for i in np.argsort(-sims) if pool.names[i] not in present and sims[i] <= max_similarity]
        for kind in kinds:
            for n in sizes:
                k = n - len(c["functions"])
                if k <= 0:
                    continue
                rng = random.Random(f"{seed}-{c['id']}-{kind}-{n}")
                if kind == "random":
                    cand = [i for i in range(len(pool.functions)) if pool.names[i] not in present
                            and sims[i] <= max_similarity]
                    picked = rng.sample(cand, k)
                else:
                    picked = order_sim[:k]
                funcs = list(c["functions"]) + [pool.functions[i] for i in picked]
                rng.shuffle(funcs)
                v = dict(c)
                v.update(
                    {
                        "id": f"{c['id']}__{kind}{n}",
                        "variant": kind,
                        "functions": funcs,
                        "n_tools": len(funcs),
                        "checker_category": "multiple",  # BFCL multiple-checker = simple checker + lookup
                        "gold_position": [f["name"] for f in funcs].index(gold_name),
                        "distractor_max_sim": float(max(sims[i] for i in picked)) if picked else 0.0,
                        "distractor_mean_sim": float(np.mean([sims[i] for i in picked])) if picked else 0.0,
                    }
                )
                out.append(v)
    return out


def save_cases(cases: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def load_cases(path: Path) -> list[dict]:
    return _read_jsonl(path)
