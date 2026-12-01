"""STEP 1 - build the fixed evaluation set for a config and estimate the run time.

Usage:
    python scripts/01_prepare_data.py --config configs/main.yaml
"""

import argparse
from collections import Counter

import _bootstrap  # noqa: F401

from tcr.runner import load_config, prepare_cases, results_dir
from tcr.strategies import build_messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sec-per-call", type=float, default=None,
                    help="your measured seconds per model call (default: rough guess)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = results_dir(cfg)
    cases = prepare_cases(cfg, out) if (cfg.get("data") or {}).get("per_category") or \
        ((cfg.get("data") or {}).get("scaling") or {}).get("enabled") else []
    print(f"Config: {cfg['name']}   ->  {out}")
    if cases:
        print(f"single-turn cases: {len(cases)}")
        for (cat, var), n in sorted(Counter((c['category'], c['variant']) for c in cases).items()):
            print(f"   {cat:15s} {var:8s} {n}")
        toks = [len(build_messages(c, 0)[0]["content"]) / 3.5 for c in cases]
        print(f"approx. prompt length: mean {sum(toks) / len(toks):.0f} tokens, max {max(toks):.0f} tokens "
              f"(num_ctx = {cfg['generation'].get('num_ctx', 8192)})")
        if max(toks) > 0.9 * cfg["generation"].get("num_ctx", 8192):
            print("   !! some prompts are close to the context window: increase generation.num_ctx")
    n_models = len(cfg["models"])
    calls = 0
    if cases:
        mult = {"retry": 1.3, "envelope_retry": 1.2, "self_check": 2.0}
        for s in cfg["strategies"]:
            reps = 1 if s == "native" else len(cfg["templates"])
            calls += len(cases) * reps * mult.get(s, 1.0)
    ms = cfg.get("multistep") or {}
    if ms.get("enabled"):
        n_tasks = int(ms.get("n_per_cell", 8)) * len(ms.get("families", [1, 2, 3])) * len(ms.get("variants", [1, 2, 3, 4]))
        samples = int(ms.get("samples", 1))
        calls += n_tasks * len(ms.get("strategies", ["verbatim"])) * 3.5 * samples
        print(f"multi-step tasks: {n_tasks} per condition" + (f" x {samples} samples" if samples > 1 else ""))
    calls *= n_models
    spc = args.sec_per_call
    print(f"\nestimated model calls: {calls:,.0f}  (over {n_models} model(s))")
    for label, s in ([("your speed", spc)] if spc else [("GPU (e.g. Colab T4), ~1.5 s/call", 1.5),
                                                        ("laptop CPU, ~8 s/call", 8.0)]):
        print(f"   {label:34s}: ~{calls * s / 3600:.1f} hours")
    print("\nNext:  python scripts/02_run.py --config", args.config)


if __name__ == "__main__":
    main()
