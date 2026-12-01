"""STEP 0 - check that everything is installed and that Ollama + the models work.

Usage:
    python scripts/00_check_setup.py --config configs/pilot.yaml          # check only
    python scripts/00_check_setup.py --config configs/pilot.yaml --pull   # also download missing models
"""

import argparse
import json
import sys

import _bootstrap  # noqa: F401

OK, BAD, WARN = "[ OK ]", "[FAIL]", "[WARN]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--pull", action="store_true", help="download models that are missing")
    args = ap.parse_args()

    print("1) Python and packages")
    if sys.version_info < (3, 9):
        print(f"{BAD} Python {sys.version.split()[0]} is too old: install Python 3.10 or newer.")
        return 1
    print(f"{OK} Python {sys.version.split()[0]}")
    missing = []
    for pkg in ["requests", "yaml", "numpy", "pandas", "matplotlib"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"{BAD} missing packages: {missing}. Run:  pip install -r requirements.txt")
        return 1
    print(f"{OK} required packages installed")

    import requests

    from tcr.backends import OllamaBackend
    from tcr.data import ROOT
    from tcr.runner import load_config

    cfg = load_config(args.config)
    gen = cfg["generation"]
    b = OllamaBackend(model="x", host=gen.get("host"))
    print("\n2) Ollama server")
    if not b.server_ok():
        print(f"{BAD} cannot reach Ollama at {b.host}.")
        print("       Start it: open the Ollama app (Windows/Mac) or run `ollama serve` in another terminal.")
        return 1
    ver = requests.get(f"{b.host}/api/version", timeout=5).json().get("version")
    print(f"{OK} Ollama {ver} is running at {b.host}")

    print("\n3) Models in", args.config)
    installed = set(b.installed_models())
    info_path = ROOT / "results" / "model_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    all_ok = True
    for m in cfg["models"]:
        tag = m["tag"]
        have = tag in installed or (":" not in tag and f"{tag}:latest" in installed)
        if not have and args.pull:
            print(f"      downloading {tag} (this can take a few minutes) ...")
            r = requests.post(f"{b.host}/api/pull", json={"model": tag, "stream": False}, timeout=7200)
            have = r.status_code == 200 and r.json().get("status") == "success"
            if not have:
                print(f"{BAD} could not pull {tag}: {r.text[:200]}")
                print("       Check the exact tag on https://ollama.com/library and fix it in the config.")
        if not have:
            print(f"{BAD} {tag} is not installed. Run:  ollama pull {tag}   (or re-run this script with --pull)")
            all_ok = False
            continue
        show = requests.post(f"{b.host}/api/show", json={"model": tag}, timeout=60).json()
        det = show.get("details", {}) or {}
        caps = show.get("capabilities") or []
        info[tag] = {"parameter_size": det.get("parameter_size"), "quantization_level": det.get("quantization_level"),
                     "family": det.get("family"), "capabilities": caps}
        note = ""
        if caps and m.get("native_tools") and "tools" not in caps:
            note = f"  {WARN} config says native_tools: true but Ollama reports no 'tools' capability -> set it to false"
        if caps and m.get("think") is not None and "thinking" not in caps:
            note += f"  {WARN} config sets `think` but the model has no 'thinking' capability -> remove `think`"
        if caps and m.get("native_tools") is None and "native" in str(m.get("strategies") or "") \
                and "tools" not in caps:
            note += f"  {WARN} the `native` condition needs the 'tools' capability -> drop this model from it"
        # Qwen3 thinking on/off must use the ORIGINAL hybrid checkpoints (40K context). The 2507 refresh
        # (256K context) is thinking-only or instruct-only, so `think` cannot switch it. Ollama's plain
        # `qwen3:4b` tag points to Qwen3-4B-Thinking-2507; use `qwen3:4b-q4_K_M` instead.
        ctx = next((v for k, v in (show.get("model_info") or {}).items() if k.endswith(".context_length")), None)
        if str(det.get("family", "")).startswith("qwen3") and m.get("think") is not None and ctx and int(ctx) > 40960:
            note += (f"  {WARN} context {ctx} suggests a Qwen3-2507 checkpoint (thinking-only or instruct-only); "
                     "`think` will not switch it. Use the hybrid tag, e.g. qwen3:4b-q4_K_M")
        # smoke test: one tiny constrained call
        mb = OllamaBackend(model=tag, host=gen.get("host"), num_ctx=2048, num_predict=64, think=m.get("think"))
        r = mb.chat([{"role": "user", "content": 'Reply with the JSON {"ok": true}'}],
                    fmt={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]})
        if r.error:
            print(f"{BAD} {tag}: test call failed: {r.error[:200]}")
            all_ok = False
            continue
        speed = r.completion_tokens / r.latency_s if r.latency_s else 0
        print(f"{OK} {tag:34s} {str(det.get('parameter_size')):>6s} {str(det.get('quantization_level')):>8s} "
              f"caps={','.join(caps) or '?'}  test-call {r.latency_s:.1f}s{note}")
        del speed
    info_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, indent=2))
    print(f"\nModel details saved to {info_path}")
    if all_ok:
        print("\nEverything looks good. Next:  python scripts/01_prepare_data.py --config", args.config)
        return 0
    print("\nFix the [FAIL] lines above, then run this script again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
