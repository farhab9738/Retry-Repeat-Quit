"""Merge result files from several teammates/computers into one.

Example (each teammate ran different --models of configs/main.yaml):
    python scripts/05_merge.py --into results/main  from_maya/results/main  from_omar/results/main

Lines are de-duplicated by (model, strategy, template, case id); the analysis step also
keeps only one record per key, so merging the same file twice is harmless.
"""

import argparse
import json
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--into", required=True, help="target results folder, e.g. results/main")
    ap.add_argument("sources", nargs="+", help="other results folders with the same config")
    a = ap.parse_args()
    target = Path(a.into)
    target.mkdir(parents=True, exist_ok=True)
    for fname in ["single_turn.jsonl", "multistep.jsonl"]:
        seen, lines = set(), []
        for folder in [target] + [Path(s) for s in a.sources]:
            p = folder / fname
            if not p.exists():
                continue
            for line in open(p, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = (r.get("model"), r.get("strategy"), r.get("template"), r.get("id"), bool(r.get("transport_error")))
                if k not in seen:
                    seen.add(k)
                    lines.append(line if line.endswith("\n") else line + "\n")
        if lines:
            (target / fname).write_text("".join(lines), encoding="utf-8")
            print(f"{target / fname}: {len(lines)} records")
    for folder in a.sources:
        src = Path(folder) / "cases.jsonl"
        if src.exists() and not (target / "cases.jsonl").exists():
            shutil.copy(src, target / "cases.jsonl")
            meta = Path(folder) / "cases.meta.json"
            if meta.exists():
                shutil.copy(meta, target / "cases.meta.json")
        elif src.exists() and src.read_bytes() != (target / "cases.jsonl").read_bytes():
            print(f"WARNING: {src} differs from {target / 'cases.jsonl'} - were different configs used?")


if __name__ == "__main__":
    main()
