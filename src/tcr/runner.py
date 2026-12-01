"""Experiment runner: resumable, writes one JSON line per (model, strategy, template, case)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import yaml

from .backends import Backend, MockBackend, make_backend
from .data import ROOT, ToolPool, build_scaled_variants, load_cases, sample_cases, save_cases
from .mock_policies import MULTI_POLICIES, SINGLE_POLICIES
from .multistep import generate_tasks, run_episode
from .strategies import run_case

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    tqdm = None


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("templates", [0])
    cfg.setdefault("max_retries", 2)
    cfg.setdefault("generation", {})
    cfg.setdefault("multistep", {"enabled": False})
    return cfg


def results_dir(cfg: dict, mock: str | None = None) -> Path:
    name = cfg["name"] + (f"__mock_{mock}" if mock else "")
    d = ROOT / "results" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# data preparation (deterministic; cached in results/<name>/cases.jsonl)
# ---------------------------------------------------------------------------

def prepare_cases(cfg: dict, out_dir: Path) -> list[dict]:
    """Build (or load the cached) evaluation set. The cache is rebuilt automatically if the
    `data:` section of the config changed; it refuses to silently mix results from two
    different evaluation sets."""
    import hashlib

    path = out_dir / "cases.jsonl"
    meta = out_dir / "cases.meta.json"
    h = hashlib.sha1(json.dumps(cfg.get("data", {}), sort_keys=True).encode()).hexdigest()[:12]
    if path.exists() and meta.exists() and json.loads(meta.read_text()).get("data_hash") == h:
        return load_cases(path)
    if path.exists() and (out_dir / "single_turn.jsonl").exists():
        raise SystemExit(
            f"The `data:` section of config '{cfg['name']}' changed, but {out_dir} already holds results for the old "
            "evaluation set. Either undo the change, or move/rename that results folder and run again.")
    dcfg = cfg["data"]
    seed = int(dcfg.get("seed", 0))
    cases = sample_cases(dcfg.get("per_category", {}), seed=seed) if dcfg.get("per_category") else []
    sc = dcfg.get("scaling") or {}
    if sc.get("enabled"):
        base = sample_cases(sc["base_per_category"], seed=seed + 1)
        pool = ToolPool()
        variants = build_scaled_variants(
            base, pool, sizes=sc.get("sizes", [8, 16, 32]), kinds=tuple(sc.get("kinds", ["random", "similar"])),
            max_similarity=float(sc.get("max_similarity", 0.5)), seed=seed)
        if sc.get("include_original", True):
            cases += [dict(c, id=c["id"] + "__orig") for c in base]
        cases += variants
    save_cases(cases, path)
    meta.write_text(json.dumps({"data_hash": h, "n_cases": len(cases)}, indent=1))
    return cases


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _done_keys(path: Path, keyfn) -> set:
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a half-written last line after a crash
                if r.get("transport_error"):
                    continue  # re-run cases that failed for infrastructure reasons
                done.add(keyfn(r))
    return done


def _progress(iterable, total, desc):
    if tqdm is not None:
        return tqdm(iterable, total=total, desc=desc, ncols=100)
    return iterable


def _backend_for(model_cfg: dict, cfg: dict, mock: str | None, multi: bool) -> Backend:
    if mock:
        pol = (MULTI_POLICIES if multi else SINGLE_POLICIES)[mock]
        return MockBackend(pol, name=f"mock-{mock}")
    return make_backend(model_cfg, cfg["generation"])


# ---------------------------------------------------------------------------
# single-turn
# ---------------------------------------------------------------------------

def run_single_turn(cfg: dict, mock: str | None = None, only_models: list[str] | None = None,
                    limit: int | None = None) -> Path:
    out_dir = results_dir(cfg, mock)
    cases = prepare_cases(cfg, out_dir)
    if limit:
        cases = cases[:limit]
    out = out_dir / "single_turn.jsonl"
    key = lambda r: (r["model"], r["strategy"], r["template"], r["id"])  # noqa: E731
    done = _done_keys(out, key)
    models = cfg["models"] if not mock else [{"tag": f"mock-{mock}", "label": f"mock-{mock}", "native_tools": True}]
    if only_models:
        models = [m for m in models if m["tag"] in only_models or m.get("label") in only_models]
    strategies = cfg["strategies"]
    templates = cfg["templates"]
    with open(out, "a", encoding="utf-8") as fout:
        for m in models:
            backend = _backend_for(m, cfg, mock, multi=False)
            for strat in strategies:
                if strat == "native" and not m.get("native_tools", False):
                    print(f"[skip] {m['tag']}: native tool calling disabled for this model in the config")
                    continue
                tmpls = [-1] if strat == "native" else templates
                for t in tmpls:
                    todo = [c for c in cases if (backend.name, strat, t, c["id"]) not in done]
                    if not todo:
                        continue
                    desc = f"{m.get('label', m['tag'])[:18]:18s} {strat[:20]:20s} T{t}"
                    consecutive_errors = 0
                    for c in _progress(todo, len(todo), desc):
                        backend.context = c
                        rec = run_case(backend, c, strat, template=max(t, 0), max_retries=int(cfg["max_retries"]))
                        rec["template"] = t
                        rec["model_label"] = m.get("label", m["tag"])
                        rec["config"] = cfg["name"]
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        if rec["transport_error"]:
                            consecutive_errors += 1
                            if "does not support tools" in rec["transport_error"]:
                                print(f"\n[warn] {m['tag']} does not support native tools; skipping 'native'.")
                                break
                            if consecutive_errors >= 5:
                                print(f"\n[error] 5 errors in a row for {m['tag']}: {rec['transport_error'][:300]}")
                                print("        Is Ollama running, and did you `ollama pull` this model? Skipping.")
                                break
                        else:
                            consecutive_errors = 0
    return out


# ---------------------------------------------------------------------------
# multi-step
# ---------------------------------------------------------------------------

def run_multistep(cfg: dict, mock: str | None = None, only_models: list[str] | None = None) -> Path | None:
    ms = cfg.get("multistep") or {}
    if not ms.get("enabled"):
        return None
    out_dir = results_dir(cfg, mock)
    tasks = generate_tasks(n_per_cell=int(ms.get("n_per_cell", 8)), seed=int(ms.get("seed", 0)),
                           families=tuple(ms.get("families", ["currency", "weather", "salary"])),
                           variants=tuple(ms.get("variants", ["normal", "transient", "not_found", "recoverable"])))
    samples = int(ms.get("samples", 1))  # >1 only makes sense with temperature > 0
    # conversations at the first failure are stored for these conditions (for 06_logprob_replay.py)
    probe_conditions = set(ms.get("probe_conditions", ["verbatim"]))
    out = out_dir / "multistep.jsonl"
    key = lambda r: (r["model"], r["strategy"], r["id"], r.get("sample", 0))  # noqa: E731
    done = _done_keys(out, key)
    models = cfg["models"] if not mock else [{"tag": f"mock-{mock}", "label": f"mock-{mock}"}]
    native_only = {"native"}
    if only_models:
        models = [m for m in models if m["tag"] in only_models or m.get("label") in only_models]
    with open(out, "a", encoding="utf-8") as fout:
        for m in models:
            for smp in range(samples):
                gen = dict(cfg["generation"], seed=int(cfg["generation"].get("seed", 42)) + smp)
                backend = _backend_for(m, dict(cfg, generation=gen), mock, multi=True)
                strats = m.get("strategies") or ms.get("strategies", ["verbatim"])
                for strat in strats:
                    if strat in native_only and m.get("native_tools") is False:
                        print(f"[skip] {m['tag']}: native tool calling disabled for this model in the config")
                        continue
                    todo = [t for t in tasks if (backend.name, strat, t.id, smp) not in done]
                    if not todo:
                        continue
                    desc = f"{m.get('label', m['tag'])[:16]:16s} {strat[:18]:18s} s{smp}"
                    consecutive_errors = 0
                    for t in _progress(todo, len(todo), desc):
                        backend.context = t
                        rec = run_episode(backend, t, strat, max_steps=int(ms.get("max_steps", 8)),
                                          loop_threshold=int(ms.get("loop_threshold", 3)),
                                          record_probe=bool(ms.get("record_probes", True)) and smp == 0
                                          and strat in probe_conditions)
                        rec["sample"] = smp
                        rec["model_label"] = m.get("label", m["tag"])
                        rec["params_b"] = m.get("params_b")
                        rec["family_model"] = m.get("family")
                        rec["config"] = cfg["name"]
                        rec["tag"] = m.get("tag")
                        rec["think"] = m.get("think")
                        rec["hf_id"] = m.get("hf_id")
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        if rec["transport_error"]:
                            consecutive_errors += 1
                            if "does not support tools" in rec["transport_error"]:
                                print(f"\n[warn] {m['tag']} does not support native tools; skipping '{strat}'.")
                                break
                            if consecutive_errors >= 5:
                                print(f"\n[error] 5 errors in a row for {m['tag']}: {rec['transport_error'][:300]}")
                                print("        Is Ollama running, and did you `ollama pull` this model? Skipping.")
                                break
                        else:
                            consecutive_errors = 0
    return out


def main_run(config_path: str, mock_single: str | None = None, mock_multi: str | None = None,
             only_models=None, limit=None, part: str = "all"):
    """part: 'all' | 'single' | 'multi'. Mock modes run without any model (for testing)."""
    cfg = load_config(config_path)
    mocking = bool(mock_single or mock_multi)
    t0 = time.time()
    if part in ("all", "single") and (not mocking or mock_single):
        p = run_single_turn(cfg, mock=mock_single, only_models=only_models, limit=limit)
        print(f"single-turn results -> {p}")
    if part in ("all", "multi") and (not mocking or mock_multi):
        p = run_multistep(cfg, mock=mock_multi, only_models=only_models)
        if p:
            print(f"multi-step results  -> {p}")
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    sys.stdout.flush()
