"""STEP 2 - run the experiments (safe to stop with Ctrl+C and re-run: it resumes).

Usage:
    python scripts/02_run.py --config configs/pilot.yaml
    python scripts/02_run.py --config configs/main.yaml --models qwen2.5:3b     # just one model
    python scripts/02_run.py --config configs/main.yaml --part single           # skip the agent part

Testing without any model (fake models):
    python scripts/02_run.py --config configs/pilot.yaml --mock-single oracle   # should give 100% accuracy
    python scripts/02_run.py --config configs/pilot.yaml --mock-multi solver    # should give 100% success
"""

import argparse

import _bootstrap  # noqa: F401

from tcr.runner import main_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", nargs="*", default=None, help="only run these model tags/labels")
    ap.add_argument("--part", choices=["all", "single", "multi"], default="all")
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases (quick test)")
    ap.add_argument("--mock-single", choices=["oracle", "noisy"], default=None)
    ap.add_argument("--mock-multi", choices=["solver", "repeater", "looper", "guesser"], default=None)
    a = ap.parse_args()
    try:
        main_run(a.config, mock_single=a.mock_single, mock_multi=a.mock_multi, only_models=a.models,
                 limit=a.limit, part=a.part)
    except KeyboardInterrupt:
        print("\nStopped. Everything finished so far is saved; run the same command again to continue.")


if __name__ == "__main__":
    main()
