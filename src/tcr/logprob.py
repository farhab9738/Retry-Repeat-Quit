"""Probability side of the study: does the failure record make the failed call MORE likely?

For every episode that met a failure, the agent loop stores (in `probe`) the exact conversation just
before the first failed call, the model's failed output, and the tool results. Here we re-score that
conversation with a Hugging Face copy of the same model and compute the corrective gain of
Gumaan (2026):

    G = log p(a_fail | context) - log p(a_fail | context + record)

where a_fail is the failed assistant turn (scored token by token, teacher forcing) and `record` is
the failed turn plus the tool-result message. G < 0 means the record made the model MORE likely to
write the same failed call again ("feedback inversion"). We compute G for three records:

    verbatim  failed call kept, real error text          (standard harness)
    placebo   failed call kept, error -> "The call failed." (removes the error's meaning)
    redacted  failed call removed, real error text        (removes the call's surface form)

and relate it to what the agent actually did next in the free-running episode (behaviour).

The scorer is pluggable: tests use a fake scorer; real runs use HFScorer (torch + transformers),
which is only imported when needed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable, Iterable, Protocol

from .multistep import PLACEBO_ERROR, redacted_assistant_content
from .prompts import agent_tool_result_message

RECORDS = ["verbatim", "placebo", "redacted"]


class Scorer(Protocol):
    def score(self, messages: list[dict], target: str) -> tuple[float, int]:
        """Return (sum of token log-probabilities of `target` as the next assistant turn, n target tokens)."""
        ...


# ---------------------------------------------------------------------------
# contexts
# ---------------------------------------------------------------------------

def record_messages(probe: dict, record: str) -> list[dict]:
    """The two messages a harness appends after the failed turn, for one record type."""
    results = probe["results"]
    if record == "placebo":
        results = [dict(r, error=PLACEBO_ERROR) if "error" in r else r for r in results]
    if record == "redacted":
        assistant = redacted_assistant_content(probe.get("kept_calls") or [])
    else:
        assistant = probe["failed_output"]
    return [{"role": "assistant", "content": assistant},
            {"role": "user", "content": agent_tool_result_message(results)}]


def probe_contexts(probe: dict) -> dict[str, list[dict]]:
    """name -> conversation after which a_fail is scored. 'pre' = before the attempt."""
    ctx = [dict(m) for m in probe["context"]]
    out = {"pre": ctx}
    for rec in RECORDS:
        out[rec] = ctx + record_messages(probe, rec)
    return out


# ---------------------------------------------------------------------------
# extraction from result logs
# ---------------------------------------------------------------------------

def extract_probes(rows: Iterable[dict], strategy: str = "verbatim") -> list[dict]:
    out = []
    for r in rows:
        p = r.get("probe")
        if not p or r.get("strategy") != strategy or r.get("transport_error"):
            continue
        out.append({"model": r["model"], "model_label": r.get("model_label", r["model"]),
                    "hf_id": r.get("hf_id"), "params_b": r.get("params_b"), "family_model": r.get("family_model"),
                    "id": r["id"], "variant": r["variant"], "sample": r.get("sample", 0), **p})
    return out


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

@dataclass
class GainRow:
    model_label: str
    id: str
    variant: str
    kind: str
    next_action: str | None
    n_tokens: int
    lp_pre: float
    lp_verbatim: float
    lp_placebo: float
    lp_redacted: float

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        for rec in RECORDS:
            g = self.lp_pre - getattr(self, f"lp_{rec}")
            d[f"G_{rec}"] = g
            d[f"G_{rec}_per_token"] = g / max(self.n_tokens, 1)
        d["repeated"] = int(self.next_action == "exact_repeat")
        return d


def score_probe(scorer: Scorer, probe: dict) -> GainRow:
    ctxs = probe_contexts(probe)
    target = probe["failed_output"]
    lps, n = {}, None
    for name, msgs in ctxs.items():
        lp, nt = scorer.score(msgs, target)
        lps[name] = lp
        n = nt if n is None else n
    return GainRow(probe["model_label"], probe["id"], probe["variant"], probe["kind"], probe.get("next_action"),
                   int(n or 0), lps["pre"], lps["verbatim"], lps["placebo"], lps["redacted"])


def score_all(scorer: Scorer, probes: list[dict], progress: Callable | None = None) -> list[dict]:
    it = progress(probes) if progress else probes
    return [score_probe(scorer, p).as_dict() for p in it]


# ---------------------------------------------------------------------------
# small statistics (no sklearn / scipy needed)
# ---------------------------------------------------------------------------

def _ranks(x: list[float]) -> list[float]:
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]) -> float:
    if len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def auroc(scores: list[float], labels: list[int]) -> float:
    """P(score of a random positive > score of a random negative); ties count 1/2."""
    pos = [s for s, l_ in zip(scores, labels) if l_]
    neg = [s for s, l_ in zip(scores, labels) if not l_]
    if not pos or not neg:
        return float("nan")
    r = _ranks(scores)
    rp = sum(ri for ri, l_ in zip(r, labels) if l_)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


# ---------------------------------------------------------------------------
# Hugging Face scorer (used in Colab; needs torch + transformers)
# ---------------------------------------------------------------------------

class HFScorer:
    """Teacher-forced log-probability of an assistant turn under a model's own chat template.

    The prefix is rendered with `apply_chat_template(..., add_generation_prompt=True)`; the target's
    tokens are appended (tokenized on their own, no special tokens) and only those positions are
    summed. Qwen3 templates get enable_thinking=False, matching the Ollama runs (think: false).
    """

    def __init__(self, model_id: str, device: str | None = None, load_8bit: bool = False,
                 dtype: str = "auto", max_len: int = 8192):
        import torch  # noqa: F401  (imported here so the rest of the package works without torch)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        kw: dict = {}
        if load_8bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            kw["device_map"] = "auto"
        else:
            kw["dtype"] = (torch.float16 if torch.cuda.is_available() else torch.float32) \
                if dtype == "auto" else getattr(torch, dtype)
        try:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
            except TypeError:  # transformers older than 4.56 calls it torch_dtype
                if "dtype" in kw:
                    kw["torch_dtype"] = kw.pop("dtype")
                self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        except (ValueError, KeyError, OSError) as first_error:
            # e.g. google/gemma-3-4b-it is a vision-language checkpoint; load it text-only through the
            # image-text-to-text class (text input only, so the vision tower is never used)
            try:
                from transformers import AutoModelForImageTextToText
                self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
            except Exception:
                raise first_error
        if not load_8bit:
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
        else:
            self.device = next(self.model.parameters()).device
        self.model.eval()
        self.max_len = max_len

    def _prefix_ids(self, messages: list[dict]) -> list[int]:
        """Token ids of the conversation up to the start of the next assistant turn.

        The template is rendered to TEXT first and then tokenized without extra special tokens. This
        works the same in every transformers version (v5 returns a BatchEncoding from
        apply_chat_template(tokenize=True), older versions a list), and the template text already
        contains any BOS token the model needs."""
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        try:
            text = self.tok.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            text = self.tok.apply_chat_template(messages, **kwargs)
        if not isinstance(text, str):  # some versions return a list with one string
            text = text[0]
        return _as_id_list(self.tok(text, add_special_tokens=False)["input_ids"])

    def score(self, messages: list[dict], target: str) -> tuple[float, int]:
        torch = self.torch
        prefix = self._prefix_ids(messages)
        tgt = _as_id_list(self.tok(target, add_special_tokens=False)["input_ids"])
        ids = (prefix + tgt)[-self.max_len:]
        n_t = len(tgt)
        x = torch.tensor([ids], device=self.device)
        with torch.no_grad():
            logits = self.model(x).logits[0].float()
        logp = torch.log_softmax(logits[:-1], dim=-1)
        tgt_pos = range(len(ids) - n_t, len(ids))
        total = sum(float(logp[p - 1, ids[p]]) for p in tgt_pos)
        return total, n_t

    def selftest(self, n_new: int = 24) -> dict:
        """Check the alignment of `score` against the model's own greedy generation: for a greedy
        continuation, the teacher-forced log-probability must equal the sum of the per-step maxima
        reported by generate(). Returns both numbers; they should agree to ~1e-2."""
        torch = self.torch
        msgs = [{"role": "user", "content": "Reply with a JSON object with one key named answer."}]
        prefix = self._prefix_ids(msgs)
        x = torch.tensor([prefix], device=self.device)
        with torch.no_grad():
            # raw logits (not post-processed scores), so penalties in a model's generation config
            # cannot make the two numbers differ
            out = self.model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=n_new,
                                      do_sample=False, output_logits=True, output_scores=True,
                                      return_dict_in_generate=True)
        step_logits = getattr(out, "logits", None) or out.scores
        new = out.sequences[0, len(prefix):].tolist()
        eos = set([self.tok.eos_token_id] if self.tok.eos_token_id is not None else [])
        keep = []
        for t in new:
            if t in eos:
                break
            keep.append(t)
        gen_lp = sum(float(torch.log_softmax(s[0].float(), -1)[t]) for s, t in zip(step_logits, keep))
        text = self.tok.decode(keep, skip_special_tokens=False)
        lp, n = self.score(msgs, text)
        return {"device": str(self.device), "generated": text, "n_generated": len(keep), "n_rescored": n,
                "logprob_generate": gen_lp, "logprob_score": lp, "abs_diff": abs(gen_lp - lp)}


def _as_id_list(ids) -> list[int]:
    """Plain list of ints from whatever a tokenizer returned (list, nested list, tensor)."""
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(i) for i in ids]


def load_rows(path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows
