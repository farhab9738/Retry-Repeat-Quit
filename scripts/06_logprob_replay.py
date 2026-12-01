"""STEP 6 (extension) - re-score the first failure of every episode with a Hugging Face copy of the model.

For each episode of the VERBATIM condition that met a failure, the run stored the conversation just
before the failed call (the "probe"). This script computes, with teacher forcing,

    G = log p(failed call | context) - log p(failed call | context + failure record)

for three records (verbatim, placebo, redacted). G < 0 = the record made the failed call MORE likely
(Gumaan 2026 found G < 0 for every model up to 1.7B). We then relate G to what the agent actually did.

Needs:  the GPU build of torch (https://pytorch.org/get-started/locally/), then
        python -m pip install transformers accelerate bitsandbytes
Gated models (Llama, Gemma): accept the licence on huggingface.co, then log in once with
        python -c "from huggingface_hub import login; login()"

Usage (Colab, after the main run):
    python scripts/06_logprob_replay.py --selftest HuggingFaceTB/SmolLM2-360M-Instruct   # 1 minute check
    python scripts/06_logprob_replay.py --config configs/backfire.yaml --models Qwen2.5-0.5B Qwen2.5-1.5B
    python scripts/06_logprob_replay.py --config configs/backfire.yaml --models Qwen2.5-7B --load-8bit
    python scripts/03_analyze.py --only backfire        # also makes the logprob table + figure
"""

import argparse
import json
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # harmless Windows cache warning

import _bootstrap  # noqa: F401

from tcr.data import ROOT
from tcr.logprob import HFScorer, extract_probes, load_rows, score_probe
from tcr.runner import load_config, results_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/backfire.yaml")
    ap.add_argument("--models", nargs="*", default=None, help="labels or tags (default: every model with hf_id)")
    ap.add_argument("--limit", type=int, default=None, help="at most this many probes per model")
    ap.add_argument("--load-8bit", action="store_true", help="8-bit weights (needed for 7-8B on a 16 GB GPU)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--hf-id", nargs="*", default=[], metavar="LABEL=REPO",
                    help="use another Hugging Face repo for a model, e.g. Llama3.1-8B=unsloth/Llama-3.1-8B-Instruct")
    ap.add_argument("--selftest", metavar="HF_MODEL_ID", default=None,
                    help="only check that scoring agrees with the model's own greedy generation, then exit")
    a = ap.parse_args()

    if a.selftest:
        sc = HFScorer(a.selftest, device=a.device, load_8bit=a.load_8bit)
        r = sc.selftest()
        print(json.dumps(r, indent=1))
        ok = r["abs_diff"] < 0.05 * max(1, r["n_generated"]) and r["n_generated"] > 0
        print("SELFTEST", "PASSED" if ok else "FAILED (scores do not match generation; see README C4)")
        if ok and r.get("device", "").startswith("cpu"):
            print("NOTE: running on the CPU. Fine for this test, far too slow for 7 to 8B models: install the "
                  "GPU build of torch (README C3).")
        sys.exit(0 if ok else 1)

    cfg = load_config(ROOT / a.config if not a.config.startswith("/") else a.config)
    d = results_dir(cfg)
    rows = load_rows(d / "multistep.jsonl")
    hf_of = {m.get("label", m["tag"]): m.get("hf_id") for m in cfg["models"]}
    hf_of.update({m["tag"]: m.get("hf_id") for m in cfg["models"]})
    probes = extract_probes(rows)
    if not probes:
        sys.exit(f"No probes in {d / 'multistep.jsonl'}. Run the main study first (verbatim condition).")
    out = d / "logprob_gain.jsonl"
    done = {(r["model_label"], r["id"]) for r in load_rows(out)} if out.exists() else set()
    labels = sorted({p["model_label"] for p in probes})
    if a.models:
        wanted = set(a.models)
        labels = [x for x in labels if x in wanted or any(p["model"] in wanted for p in probes if p["model_label"] == x)]
    override = {}
    for item in a.hf_id:
        if "=" not in item:
            sys.exit(f"--hf-id expects LABEL=REPO, got {item!r}")
        k, v = item.split("=", 1)
        override[k.strip()] = v.strip()
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None
    failed = []
    for lab in labels:
        ps = [p for p in probes if p["model_label"] == lab and (lab, p["id"]) not in done]
        if a.limit:
            ps = ps[: a.limit]
        hf_id = override.get(lab) or (override.get(ps[0]["model"]) if ps else None) or \
            next((p["hf_id"] for p in ps if p.get("hf_id")), None) or hf_of.get(lab) or \
            hf_of.get(ps[0]["model"] if ps else "")
        if not ps:
            print(f"[skip] {lab}: nothing left to score")
            continue
        if not hf_id:
            print(f"[skip] {lab}: no hf_id in the config")
            continue
        print(f"== {lab}: {len(ps)} probes with {hf_id}")
        try:
            sc = HFScorer(hf_id, device=a.device, load_8bit=a.load_8bit)
        except Exception as e:  # e.g. a gated repo without access: skip it, go on with the others
            msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
            gated = "gated" in str(e).lower() or "403" in str(e)
            print(f"[skip] {lab}: could not load {hf_id}: {msg}")
            if gated:
                print(f"       Request access at https://huggingface.co/{hf_id} (same account as your token), "
                      "then run this command again.")
            failed.append(lab)
            continue
        it = tqdm(ps, ncols=90) if tqdm else ps
        with open(out, "a", encoding="utf-8") as f:
            for p in it:
                row = score_probe(sc, p).as_dict()
                row.update(model=p["model"], hf_id=hf_id, params_b=p.get("params_b"), family_model=p.get("family_model"))
                f.write(json.dumps(row) + "\n")
                f.flush()
        del sc
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    print(f"written: {out}")
    if failed:
        print(f"Not scored (fix access, then rerun; finished work is kept): {', '.join(failed)}")


if __name__ == "__main__":
    main()
