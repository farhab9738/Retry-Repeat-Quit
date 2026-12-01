"""STEP 4 (recommended) - human check of the automatic labels (~1 hour of work).

Reviewers trust automatic metrics more when you show that humans agree with them.

  1) export:   python scripts/04_audit.py export --n 60
       -> results/audit/audit_single.csv  and  results/audit/audit_agent.csv
     Two teammates each copy the file, fill the column `human_label` WITHOUT looking at
     each other's answers (use the category names listed in the file header / README).
  2) score:    python scripts/04_audit.py score results/audit/audit_single_A.csv results/audit/audit_single_B.csv
       -> agreement of each person with the automatic label + Cohen's kappa between people.
     Put these numbers in the paper (Method section, "Verifying the harness").
"""

import argparse
import csv
import json
import random
from collections import Counter

import _bootstrap  # noqa: F401

from tcr.data import ROOT
from tcr.taxonomy import FAILURE_CATEGORIES

AGENT_OUTCOMES = ["success", "loop", "step_limit", "premature_answer", "wrong_final_answer", "fabricated_answer"]


def _load(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")] if p.exists() else []


def export(n: int, seed: int):
    out = ROOT / "results" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = [r for r in _load(ROOT / "results" / "main" / "single_turn.jsonl")
            if r.get("strategy") == "baseline" and r.get("correct") is False]
    if rows:
        cases = {json.loads(line)["id"]: json.loads(line)
                 for line in open(ROOT / "results" / "main" / "cases.jsonl", encoding="utf-8")}
        sample = rng.sample(rows, min(n, len(rows)))
        with open(out / "audit_single.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "model", "user_request", "tools", "gold_answer", "model_output", "auto_label",
                        "human_label", "notes"])
            w.writerow(["# allowed labels: " + " | ".join(FAILURE_CATEGORIES)] + [""] * 8)
            for r in sample:
                c = cases[r["id"]]
                w.writerow([r["id"], r["model_label"], " / ".join(m["content"] for m in c["messages"]),
                            ", ".join(fn["name"] for fn in c["functions"]), json.dumps(c["ground_truth"])[:1500],
                            r["raw_outputs"][-1][:1500], r["failure"], "", ""])
        print(f"wrote {out / 'audit_single.csv'} ({len(sample)} rows)")
    else:
        print("no main results yet (results/main/single_turn.jsonl)")
    rows = _load(ROOT / "results" / "backfire" / "multistep.jsonl")
    if rows:
        sample = rng.sample(rows, min(n, len(rows)))
        with open(out / "audit_agent.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "model", "strategy", "expected", "final_answer", "trace", "auto_label", "human_label",
                        "notes", "first_failure_next_action_auto", "first_failure_next_action_human"])
            w.writerow(["# allowed labels: " + " | ".join(AGENT_OUTCOMES)] + [""] * 8)
            for r in sample:
                trace = " || ".join(t["output"][:300] for t in r["trace"])
                evs = sorted(r.get("failure_events") or [], key=lambda e: e["step"])
                w.writerow([r["id"], r["model_label"], r["strategy"], r["expected"], r["final_answer"], trace[:3000],
                            r["outcome"], "", "", evs[0]["next_action"] if evs else "", ""])
        print(f"wrote {out / 'audit_agent.csv'} ({len(sample)} rows)")


def _read(p):
    with open(p, encoding="utf-8") as f:
        return {r["id"] + "|" + r.get("model", "") + "|" + r.get("strategy", ""): r
                for r in csv.DictReader(f) if not r["id"].startswith("#")}


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score(files):
    data = [_read(f) for f in files]
    keys = [k for k in data[0] if all(k in d and d[k]["human_label"].strip() for d in data)]
    print(f"{len(keys)} rows labelled by all {len(files)} annotator(s)")
    for f, d in zip(files, data):
        agree = sum(d[k]["human_label"].strip() == d[k]["auto_label"] for k in keys) / len(keys)
        print(f"  {f}: agreement with automatic label = {100 * agree:.1f}%")
    if len(data) >= 2:
        a = [data[0][k]["human_label"].strip() for k in keys]
        b = [data[1][k]["human_label"].strip() for k in keys]
        print(f"  Cohen's kappa between annotators 1 and 2 = {kappa(a, b):.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--n", type=int, default=60)
    e.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.n, a.seed)
    else:
        score(a.files)


if __name__ == "__main__":
    main()
