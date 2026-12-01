"""STEP 3 - make all tables and figures (into results/<name>/summary and paper/generated).

Usage:
    python scripts/03_analyze.py            # analyses every finished experiment it finds
    python scripts/03_analyze.py --only main agent
"""

import argparse
import json

import _bootstrap  # noqa: F401

from tcr import analysis
from tcr.data import ROOT
from tcr.runner import load_config

KINDS = {  # results folder name -> which analyses to run
    "pilot": ["backfire"],
    "backfire": ["backfire"],
    "backfire_sampling": ["backfire"],
    "backfire_ext": ["extensions"],
    "main": ["single"],
    "prompts": ["prompts"],
    "quant": ["quant"],
    "scaling": ["scaling"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="result folder names, e.g. main agent")
    ap.add_argument("--include-mock", action="store_true", help="also analyse fake-model test runs")
    a = ap.parse_args()
    res = ROOT / "results"
    names = a.only or [d.name for d in sorted(res.iterdir()) if d.is_dir()
                       and (a.include_mock or ("__mock_" not in d.name and not d.name.startswith("_")))]
    all_models = []
    for name in names:
        d = res / name
        if not d.exists():
            print(f"[skip] {d} does not exist")
            continue
        base = name.split("__mock_")[0]
        kinds = KINDS.get(base, ["single", "backfire"])
        print(f"== {name}: {kinds}")
        tag = name.replace("__mock_", "_mock_")
        for k in kinds:
            if k == "single":
                s = analysis.analyze_single(d, tag=tag)
                if s:
                    print(json.dumps(s, indent=1)[:1500])
            elif k == "prompts":
                analysis.analyze_prompts(d, tag=tag)
            elif k == "quant":
                analysis.analyze_quant(d, tag=tag)
            elif k == "scaling":
                analysis.analyze_scaling(d, tag=tag)
            elif k == "agent":
                analysis.analyze_agent(d, tag=tag)
            elif k == "backfire":
                s = analysis.analyze_backfire(d, tag=tag)
                if s:
                    print(json.dumps({k2: v for k2, v in s.items() if k2 != "per_condition"}, indent=1, default=float))
                if (d / "logprob_gain.jsonl").exists():  # written by scripts/06_logprob_replay.py
                    s = analysis.analyze_logprob(d, tag=f"{tag}_logprob")
                    print(json.dumps(s, indent=1, default=float))
            elif k == "extensions":
                ext_cfg = ROOT / "configs" / f"{base}.yaml"
                main_name = load_config(ext_cfg).get("compare_with", "backfire") if ext_cfg.exists() else "backfire"
                s = analysis.analyze_extensions(d, res / main_name, tag=tag)
                if s:
                    print(json.dumps({k2: len(v) for k2, v in s.items()}, indent=1))
        cfgp = ROOT / "configs" / f"{base}.yaml"
        if not cfgp.exists():
            cfgp = ROOT / "configs" / "optional" / f"{base}.yaml"
        if cfgp.exists() and "__mock_" not in name:
            for m in load_config(cfgp)["models"]:
                if m["tag"] not in [x["tag"] for x in all_models]:
                    all_models.append(m)
    if all_models:
        analysis.write_model_table(res / "model_info.json", all_models, res)
    print(f"\nTables and figures written to {analysis.PAPER_GEN}")
    print("Next: compile the paper (see README, step 7) and write up what the numbers show.")


if __name__ == "__main__":
    main()
