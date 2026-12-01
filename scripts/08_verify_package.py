"""Verify this replication package (no GPU, no model, no network needed).

    python scripts/08_verify_package.py

1. Integrity: recomputes the SHA-256 of every file listed in SHA256SUMS and reports any file that is
   missing or changed. The SHA-256 of SHA256SUMS itself is printed in the paper, so a reader can confirm
   that the results have not been modified since the paper was written.
2. Reproduction: re-runs the full analysis from the raw episode logs (results/*/multistep.jsonl and
   results/backfire/logprob_gain.jsonl) in a temporary folder and compares every number in the frozen
   summary files (results/*/summary/*.json and *.csv) with the recomputed ones. All statistics use fixed
   seeds, so the numbers must match exactly (up to floating-point rounding).

Exit code 0 = everything verified.
"""

import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
RAW = ["multistep.jsonl", "logprob_gain.jsonl", "cases.jsonl", "cases.meta.json"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_integrity() -> bool:
    man = ROOT / "SHA256SUMS"
    if not man.exists():
        print("SHA256SUMS not found")
        return False
    bad, n = [], 0
    for line in man.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        rel = rel.lstrip("*").strip()
        p = ROOT / rel
        n += 1
        if not p.exists():
            bad.append(f"missing  {rel}")
        elif sha256(p) != digest:
            bad.append(f"CHANGED  {rel}")
    print(f"[1/2] integrity: {n} files checked, {len(bad)} problems")
    for b in bad[:50]:
        print("      ", b)
    print(f"      SHA-256 of SHA256SUMS = {sha256(man)}  (compare with the value printed in the paper)")
    return not bad


def _close(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
            return (isinstance(a, float) and math.isnan(a)) and (isinstance(b, float) and math.isnan(b))
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    return a == b


def _compare_csv(frozen: Path, fresh: Path) -> bool:
    import pandas as pd
    a, b = pd.read_csv(frozen), pd.read_csv(fresh)
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return False
    for c in a.columns:
        if a[c].dtype.kind in "fi" and b[c].dtype.kind in "fi":
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            both_nan = (x != x) & (y != y)
            ok = both_nan | (abs(x - y) <= 1e-9 * (1 + abs(x)))
            if not ok.all():
                return False
        elif not (a[c].astype(str) == b[c].astype(str)).all():
            return False
    return True


def check_reproduction() -> bool:
    from tcr import analysis

    tmp = Path(tempfile.mkdtemp(prefix="verify_"))
    analysis.PAPER_GEN = tmp / "paper_generated"
    try:
        for name in ["backfire", "backfire_sampling", "backfire_ext"]:
            (tmp / name).mkdir(parents=True)
            for f in RAW:
                src = ROOT / "results" / name / f
                if src.exists():
                    shutil.copy2(src, tmp / name / f)
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            analysis.analyze_backfire(tmp / "backfire", tag="backfire")
            analysis.analyze_logprob(tmp / "backfire", tag="backfire_logprob")
            analysis.analyze_backfire(tmp / "backfire_sampling", tag="backfire_sampling")
            analysis.analyze_extensions(tmp / "backfire_ext", tmp / "backfire", tag="backfire_ext")
        checked, failed = 0, []
        for name in ["backfire", "backfire_sampling", "backfire_ext"]:
            frozen_dir = ROOT / "results" / name / "summary"
            fresh_dir = tmp / name / "summary"
            for frozen in sorted(frozen_dir.glob("*.json")) + sorted(frozen_dir.glob("*.csv")):
                fresh = fresh_dir / frozen.name
                checked += 1
                if not fresh.exists():
                    failed.append(f"not recomputed: {name}/{frozen.name}")
                    continue
                if frozen.suffix == ".json":
                    ok = _close(json.loads(frozen.read_text()), json.loads(fresh.read_text()))
                else:
                    ok = _compare_csv(frozen, fresh)
                if not ok:
                    failed.append(f"differs: {name}/{frozen.name}")
        print(f"[2/2] reproduction: {checked} summary files recomputed from raw logs, {len(failed)} differ")
        for f in failed:
            print("      ", f)
        return not failed
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ok1 = check_integrity()
    ok2 = check_reproduction()
    print("VERIFIED" if (ok1 and ok2) else "NOT VERIFIED")
    sys.exit(0 if (ok1 and ok2) else 1)


if __name__ == "__main__":
    main()
