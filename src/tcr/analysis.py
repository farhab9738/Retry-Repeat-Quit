"""Turn raw JSONL results into CSV summaries, LaTeX tables and PDF figures.

Every table/figure is written to BOTH results/<name>/summary/ and paper/generated/
so the paper always shows the latest numbers after `python scripts/03_analyze.py`.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .data import ROOT  # noqa: E402
from .stats import bootstrap_ci, holm, mcnemar_exact  # noqa: E402
from .taxonomy import FAILURE_CATEGORIES  # noqa: E402

PAPER_GEN = ROOT / "paper" / "generated"

# ---- style (validated categorical palette; see README "Figures") -------------
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
HATCH = ["", "////", "....", "\\\\\\\\", "xx", "--", "oo"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#c23b3a", "#f0efec", "#1c5cab"])

FAILURE_GROUPS = {  # <= 7 groups so the categorical palette never cycles
    "Malformed output": ["malformed_output"],
    "No call (missed)": ["no_call"],
    "Spurious call": ["spurious_call"],
    "Wrong / hallucinated tool": ["wrong_tool", "hallucinated_tool"],
    "Arg. structure (missing / invented / type)": ["missing_required_arg", "invented_arg", "wrong_arg_type"],
    "Wrong argument value": ["wrong_arg_value"],
    "Call count / other": ["wrong_call_count", "other"],
}
GROUP_OF = {c: g for g, cs in FAILURE_GROUPS.items() for c in cs}

STRATEGY_LABEL = {
    "baseline": "Baseline", "json_mode": "JSON mode", "constrained_envelope": "Constr. (envelope)",
    "constrained_strict": "Constr. (strict)", "retry": "Validator retry", "self_check": "Self-check",
    "envelope_retry": "Envelope + retry", "native": "Native tools",
    "loop_guard": "Loop guard", "combined": "Envelope+retry+guard",
    "verbatim": "Verbatim (standard)", "placebo": "Placebo error", "redacted": "Redacted call",
    "no_repeat_instruction": "No-repeat rule", "redacted_guard": "Redacted + guard",
}
FAIL_LABEL = {
    "malformed_output": "Malformed", "no_call": "No call", "spurious_call": "Spurious call",
    "wrong_call_count": "Call count", "hallucinated_tool": "Halluc. tool", "wrong_tool": "Wrong tool",
    "missing_required_arg": "Missing arg", "invented_arg": "Invented arg", "wrong_arg_type": "Arg type",
    "wrong_arg_value": "Arg value", "other": "Other",
}


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def dedupe(rows: list[dict], key_fields: tuple[str, ...]) -> pd.DataFrame:
    """Keep the last *valid* record per key (transport errors are dropped if a valid one exists)."""
    best: dict = {}
    for r in rows:
        k = tuple(r.get(f) for f in key_fields)
        if r.get("transport_error"):
            best.setdefault(k, r)
        else:
            best[k] = r
    df = pd.DataFrame(list(best.values()))
    return df


def model_order(df: pd.DataFrame) -> list[str]:
    seen = []
    for m in df["model_label"]:
        if m not in seen:
            seen.append(m)
    return seen


AGENT_ORDER = ["verbatim", "placebo", "redacted", "no_repeat_instruction", "loop_guard", "redacted_guard",
               "baseline", "constrained_envelope", "retry", "combined"]


def strat_order(df: pd.DataFrame, pool=None) -> list[str]:
    pool = pool or list(STRATEGY_LABEL)
    present = set(df["strategy"])
    return [s for s in pool if s in present]


# ---------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------

def _write(text: str, name: str, out_dir: Path):
    for d in (out_dir, PAPER_GEN):
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(text, encoding="utf-8")


def _savefig(fig, name: str, out_dir: Path):
    for d in (out_dir, PAPER_GEN):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / name)
        fig.savefig(d / name.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)


def _tex_escape(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def _pct(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


# ---------------------------------------------------------------------------
# single-turn: main experiment
# ---------------------------------------------------------------------------

def analyze_single(results_dir: Path, tag: str = "main") -> dict:
    rows = load_jsonl(results_dir / "single_turn.jsonl")
    if not rows:
        print(f"[analyze] no single-turn results in {results_dir}")
        return {}
    df = dedupe(rows, ("model", "strategy", "template", "id"))
    n_transport = int(df["transport_error"].notna().sum())
    df = df[df["transport_error"].isna()].copy()
    df["correct"] = df["correct"].astype(bool)
    out = results_dir / "summary"
    out.mkdir(exist_ok=True)
    _style()
    models = model_order(df)
    strats = strat_order(df)
    base = df[(df.strategy == "baseline") & (df.template == df[df.strategy == "baseline"].template.min())]

    # ---- accuracy table (model x strategy) with bootstrap CI ----
    acc_rows = []
    for m in models:
        for s in strats:
            sub = df[(df.model_label == m) & (df.strategy == s)]
            if s != "native":
                sub = sub[sub.template == sub.template.min()] if len(sub) else sub
            if not len(sub):
                continue
            xs = sub.correct.astype(int).tolist()
            lo, hi = bootstrap_ci(xs)
            acc_rows.append({"model": m, "strategy": s, "n": len(xs), "acc": np.mean(xs), "ci_lo": lo, "ci_hi": hi,
                             "acc_relevant": sub[sub.category != "irrelevance"].correct.mean(),
                             "acc_irrelevance": sub[sub.category == "irrelevance"].correct.mean(),
                             "calls": sub.n_model_calls.mean(), "latency": sub.latency_s.mean(),
                             "tokens": (sub.prompt_tokens + sub.completion_tokens).mean()})
    acc = pd.DataFrame(acc_rows)
    acc.to_csv(out / f"{tag}_accuracy.csv", index=False)

    # LaTeX: accuracy table
    cols = strats
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Model & " + " & ".join(STRATEGY_LABEL.get(s, s) for s in cols) + r" \\", r"\midrule"]
    for m in models:
        cells = []
        best = acc[acc.model == m].acc.max() if len(acc[acc.model == m]) else None
        for s in cols:
            r = acc[(acc.model == m) & (acc.strategy == s)]
            if not len(r):
                cells.append("n/a")
                continue
            v = r.iloc[0].acc
            txt = _pct(v)
            cells.append(r"\textbf{" + txt + "}" if best is not None and abs(v - best) < 1e-12 else txt)
        lines.append(_tex_escape(m) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("\n".join(lines) + "\n", f"table_{tag}_accuracy.tex", out)

    # ---- failure taxonomy at baseline ----
    tax_rows = []
    for m in models:
        sub = base[base.model_label == m]
        cnt = Counter(sub.failure.dropna())
        n = len(sub)
        row = {"model": m, "n": n, "acc": sub.correct.mean()}
        for c in FAILURE_CATEGORIES:
            row[c] = cnt.get(c, 0) / n if n else np.nan
        tax_rows.append(row)
    tax = pd.DataFrame(tax_rows)
    tax.to_csv(out / f"{tag}_taxonomy_baseline.csv", index=False)
    show = [c for c in FAILURE_CATEGORIES if c in tax and tax[c].fillna(0).sum() > 0]
    lines = [r"\begin{tabular}{l" + "r" * (len(show) + 1) + "}", r"\toprule",
             "Model & Acc. & " + " & ".join(FAIL_LABEL[c] for c in show) + r" \\", r"\midrule"]
    for _, r in tax.iterrows():
        lines.append(_tex_escape(r.model) + f" & {_pct(r.acc)} & " + " & ".join(_pct(r[c]) for c in show) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("\n".join(lines) + "\n", f"table_{tag}_taxonomy.tex", out)

    # figure: stacked horizontal bars of failure groups (share of all cases)
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(models) + 1.3))
    left = np.zeros(len(models))
    for gi, (g, cs) in enumerate(FAILURE_GROUPS.items()):
        vals = np.array([sum(tax.loc[tax.model == m, c].fillna(0).sum() for c in cs) for m in models]) * 100
        ax.barh(range(len(models)), vals, left=left, color=SERIES[gi], hatch=HATCH[gi], edgecolor="white",
                linewidth=1.0, label=g, height=0.62)
        left += vals
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.set_xlabel("Share of all test cases that fail (%), by failure type - baseline prompting")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.32 if len(models) < 5 else -0.12), fontsize=7)
    _savefig(fig, f"fig_{tag}_taxonomy.pdf", out)

    # ---- effect of each fix vs baseline (paired McNemar, Holm-corrected) ----
    eff_rows = []
    b_idx = base.set_index(["model_label", "id"]).correct
    b_cost = base.groupby("model_label")[["n_model_calls", "latency_s"]].mean()
    for s in strats:
        if s == "baseline":
            continue
        for m in models:
            sub = df[(df.model_label == m) & (df.strategy == s)]
            if s != "native" and len(sub):
                sub = sub[sub.template == sub.template.min()]
            if not len(sub):
                continue
            pairs = [(b_idx.get((m, i)), c) for i, c in zip(sub.id, sub.correct) if (m, i) in b_idx.index]
            bc = sum(1 for x, y in pairs if x and not y)
            cb = sum(1 for x, y in pairs if (not x) and y)
            p = mcnemar_exact(bc, cb)
            fr = sub[sub.first_attempt_correct == False]  # noqa: E712
            fixed = fr.correct.mean() if len(fr) else np.nan
            br = sub[sub.first_attempt_correct == True]  # noqa: E712
            broke = (1 - br.correct.mean()) if len(br) else np.nan
            bl = b_cost.loc[m] if m in b_cost.index else None
            eff_rows.append({"strategy": s, "model": m, "n_pairs": len(pairs),
                             "delta": np.mean([int(y) - int(x) for x, y in pairs]) if pairs else np.nan,
                             "base_right_fix_wrong": bc, "base_wrong_fix_right": cb, "p": p,
                             "fix_rate": fixed if s in ("retry", "self_check", "envelope_retry") else np.nan,
                             "break_rate": broke if s in ("retry", "self_check", "envelope_retry") else np.nan,
                             "call_ratio": sub.n_model_calls.mean() / bl.n_model_calls if bl is not None else np.nan,
                             "latency_ratio": sub.latency_s.mean() / bl.latency_s if bl is not None and bl.latency_s > 0 else np.nan})
    eff = pd.DataFrame(eff_rows)
    if len(eff):
        eff["p_holm"] = holm(eff.p.tolist())
        eff.to_csv(out / f"{tag}_fix_effects.csv", index=False)
        lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
                 r"Strategy & $\Delta$Acc (pp) & Helps & Hurts & Fix rate & Break rate & Latency $\times$ \\",
                 r"\midrule"]
        for s in [x for x in strats if x != "baseline"]:
            e = eff[eff.strategy == s]
            if not len(e):
                continue
            helps = int(((e.p_holm < 0.05) & (e.delta > 0)).sum())
            hurts = int(((e.p_holm < 0.05) & (e.delta < 0)).sum())
            fr = e.fix_rate.mean()
            brk = e.break_rate.mean()
            lines.append(
                f"{STRATEGY_LABEL.get(s, s)} & {100 * e.delta.mean():+.1f} & {helps}/{len(e)} & {hurts}/{len(e)} & "
                f"{_pct(fr) if not np.isnan(fr) else 'n/a'} & {_pct(brk) if not np.isnan(brk) else 'n/a'} & "
                f"{e.latency_ratio.mean():.2f}" + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        _write("\n".join(lines) + "\n", f"table_{tag}_fixes.tex", out)

        # heatmap: delta accuracy (pp), model x strategy
        es = [s for s in strats if s != "baseline"]
        mat = np.full((len(models), len(es)), np.nan)
        for i, m in enumerate(models):
            for j, s in enumerate(es):
                r = eff[(eff.model == m) & (eff.strategy == s)]
                if len(r):
                    mat[i, j] = 100 * r.iloc[0].delta
        lim = max(5.0, np.nanmax(np.abs(mat)) if np.isfinite(mat).any() else 5.0)
        fig, ax = plt.subplots(figsize=(0.75 * len(es) + 2.2, 0.32 * len(models) + 1.2))
        im = ax.imshow(mat, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(len(models)):
            for j in range(len(es)):
                if np.isfinite(mat[i, j]):
                    r = eff[(eff.model == models[i]) & (eff.strategy == es[j])].iloc[0]
                    star = "*" if r.p_holm < 0.05 else ""
                    ax.text(j, i, f"{mat[i, j]:+.0f}{star}", ha="center", va="center", fontsize=7,
                            color="white" if abs(mat[i, j]) > 0.6 * lim else INK)
        ax.set_xticks(range(len(es)))
        ax.set_xticklabels([STRATEGY_LABEL.get(s, s) for s in es], rotation=30, ha="right")
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("Accuracy change vs. baseline (pp)")
        cb.outline.set_visible(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        _savefig(fig, f"fig_{tag}_fix_heatmap.pdf", out)

        # failure shift: how each fix changes the failure-group mix (summed over models)
        fig, ax = plt.subplots(figsize=(6.6, 2.6))
        groups = list(FAILURE_GROUPS)
        show_s = [s for s in strats if s != "native"] or strats
        width = 0.8 / len(groups)
        for gi, g in enumerate(groups):
            vals = []
            for s in show_s:
                sub = df[(df.strategy == s)]
                sub = sub[sub.template == sub.template.min()] if len(sub) else sub
                vals.append(100 * sub.failure.map(GROUP_OF).eq(g).mean() if len(sub) else 0)
            ax.bar(np.arange(len(show_s)) + (gi - len(groups) / 2 + 0.5) * width, vals, width=width * 0.92,
                   color=SERIES[gi], hatch=HATCH[gi], edgecolor="white", linewidth=0.6, label=g)
        ax.set_xticks(range(len(show_s)))
        ax.set_xticklabels([STRATEGY_LABEL.get(s, s) for s in show_s], rotation=20, ha="right")
        ax.set_ylabel("% of all cases (all models)")
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.legend(ncol=2, fontsize=6.5, loc="upper right")
        _savefig(fig, f"fig_{tag}_failure_shift.pdf", out)

    # ---- per-category baseline accuracy (appendix) ----
    cats = sorted(base.category.unique())
    lines = [r"\begin{tabular}{l" + "r" * len(cats) + "}", r"\toprule",
             "Model & " + " & ".join(_tex_escape(c) for c in cats) + r" \\", r"\midrule"]
    for m in models:
        sub = base[base.model_label == m]
        lines.append(_tex_escape(m) + " & " + " & ".join(_pct(sub[sub.category == c].correct.mean()) for c in cats) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("\n".join(lines) + "\n", f"table_{tag}_per_category.tex", out)

    # repairs: how often the lenient parser had to fix the format (baseline)
    rep = Counter(r for lst in base.repairs for r in lst)
    pd.DataFrame([{"repair": k, "count": v, "share": v / len(base)} for k, v in rep.most_common()]).to_csv(
        out / f"{tag}_parser_repairs.csv", index=False)

    summary = {
        "n_models": len(models), "n_cases": int(base.groupby("model_label").size().max()) if len(base) else 0,
        "n_records": int(len(df)), "n_transport_errors_dropped": n_transport,
        "baseline_acc_mean": float(base.correct.mean()) if len(base) else None,
        "best_strategy_by_mean_delta": (eff.groupby("strategy").delta.mean().idxmax() if len(eff) else None),
        "baseline_failure_mix": {g: float(base.failure.map(GROUP_OF).eq(g).mean()) for g in FAILURE_GROUPS},
        "parser_repair_rate_baseline": float(np.mean([len(x) > 0 for x in base.repairs])) if len(base) else None,
    }
    if len(eff):
        summary["mean_delta_by_strategy_pp"] = {s: float(100 * v) for s, v in eff.groupby("strategy").delta.mean().items()}
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    _write_macros(summary, tag, out)
    return summary


def _write_macros(summary: dict, tag: str, out: Path):
    T = tag.capitalize()
    lines = [f"% auto-generated by scripts/03_analyze.py ({tag})"]
    lines.append(rf"\newcommand{{\{T}NumModels}}{{{summary.get('n_models', 'n/a')}}}")
    lines.append(rf"\newcommand{{\{T}NumCases}}{{{summary.get('n_cases', 'n/a')}}}")
    b = summary.get("baseline_acc_mean")
    lines.append(rf"\newcommand{{\{T}BaselineAcc}}{{{_pct(b) if b is not None else 'n/a'}}}")
    _write("\n".join(lines) + "\n", f"macros_{tag}.tex", out)


# ---------------------------------------------------------------------------
# prompt sensitivity
# ---------------------------------------------------------------------------

def analyze_prompts(results_dir: Path, tag: str = "prompts"):
    rows = load_jsonl(results_dir / "single_turn.jsonl")
    if not rows:
        return
    df = dedupe(rows, ("model", "strategy", "template", "id"))
    df = df[df.transport_error.isna() & (df.strategy != "native")]
    out = results_dir / "summary"
    out.mkdir(exist_ok=True)
    g = df.groupby(["model_label", "strategy", "template"]).correct.mean().unstack("template")
    g.to_csv(out / f"{tag}_by_template.csv")
    temps = list(g.columns)
    lines = [r"\begin{tabular}{ll" + "r" * len(temps) + "r}", r"\toprule",
             "Model & Strategy & " + " & ".join(f"T{t}" for t in temps) + r" & Range \\", r"\midrule"]
    for (m, s), r in g.iterrows():
        vals = [r[t] for t in temps]
        rng = np.nanmax(vals) - np.nanmin(vals)
        lines.append(f"{_tex_escape(m)} & {STRATEGY_LABEL.get(s, s)} & " + " & ".join(_pct(v) for v in vals) +
                     f" & {100 * rng:.1f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("\n".join(lines) + "\n", f"table_{tag}_sensitivity.tex", out)
    # does the ranking of strategies flip across templates?
    flips = []
    for m in df.model_label.unique():
        sub = df[df.model_label == m].groupby(["template", "strategy"]).correct.mean().unstack("strategy")
        if sub.shape[1] >= 2:
            winners = sub.idxmax(axis=1).tolist()
            flips.append({"model": m, "winner_per_template": winners, "stable": len(set(winners)) == 1})
    (out / f"{tag}_ranking_stability.json").write_text(json.dumps(flips, indent=2))


# ---------------------------------------------------------------------------
# quantization
# ---------------------------------------------------------------------------

def analyze_quant(results_dir: Path, tag: str = "quant"):
    rows = load_jsonl(results_dir / "single_turn.jsonl")
    if not rows:
        return
    df = dedupe(rows, ("model", "strategy", "template", "id"))
    df = df[df.transport_error.isna()]
    out = results_dir / "summary"
    out.mkdir(exist_ok=True)
    g = df.groupby(["model_label", "strategy"]).correct.mean().unstack("strategy")
    g.to_csv(out / f"{tag}_accuracy.csv")
    strats = [s for s in STRATEGY_LABEL if s in g.columns]
    lines = [r"\begin{tabular}{l" + "r" * len(strats) + "}", r"\toprule",
             "Model (quantization) & " + " & ".join(STRATEGY_LABEL[s] for s in strats) + r" \\", r"\midrule"]
    for m, r in g.iterrows():
        lines.append(_tex_escape(m) + " & " + " & ".join(_pct(r[s]) for s in strats) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("\n".join(lines) + "\n", f"table_{tag}.tex", out)


# ---------------------------------------------------------------------------
# tool-set scaling
# ---------------------------------------------------------------------------

def analyze_scaling(results_dir: Path, tag: str = "scaling"):
    rows = load_jsonl(results_dir / "single_turn.jsonl")
    if not rows:
        return
    df = dedupe(rows, ("model", "strategy", "template", "id"))
    df = df[df.transport_error.isna()].copy()
    out = results_dir / "summary"
    out.mkdir(exist_ok=True)
    _style()
    # original cases are the "orig" variant; give them their own (small) tool count
    df["kind"] = df.variant.replace({"orig": "original"})
    g = df.groupby(["strategy", "kind", "n_tools"]).correct.mean().reset_index()
    g.to_csv(out / f"{tag}_curve.csv", index=False)
    per_model = df.groupby(["model_label", "strategy", "kind", "n_tools"]).correct.mean().reset_index()
    per_model.to_csv(out / f"{tag}_curve_per_model.csv", index=False)
    fails = df[~df.correct.astype(bool)].groupby(["kind", "n_tools"]).failure.value_counts(normalize=True)
    fails.rename("share").reset_index().to_csv(out / f"{tag}_failure_mix.csv", index=False)

    strats = strat_order(df)
    fig, axes = plt.subplots(1, len(strats), figsize=(2.3 * len(strats) + 0.4, 2.3), sharey=True, squeeze=False)
    orig_acc = df[df.kind == "original"].groupby("strategy").correct.mean()
    for ax, s in zip(axes[0], strats):
        for ki, kind in enumerate(["random", "similar"]):
            sub = g[(g.strategy == s) & (g.kind == kind)].sort_values("n_tools")
            if not len(sub):
                continue
            xs = list(sub.n_tools)
            ys = list(100 * sub.correct)
            if s in orig_acc.index:
                xs = [1.5] + xs  # plot the original (few-tool) setting at the left edge
                ys = [100 * orig_acc[s]] + ys
            ax.plot(xs, ys, color=SERIES[ki], linewidth=2, marker="o", markersize=4,
                    markeredgecolor="white", markeredgewidth=1.0,
                    label=("random distractors" if kind == "random" else "similar distractors"))
            ax.text(xs[-1] * 1.06, ys[-1], f"{ys[-1]:.0f}", fontsize=7, color=INK2, va="center")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1.5, 8, 16, 32])
        ax.set_xticklabels(["orig.", "8", "16", "32"])
        ax.set_title(STRATEGY_LABEL.get(s, s), fontsize=8, color=INK)
        ax.set_xlabel("tools in context")
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("Accuracy (%)")
    axes[0][0].legend(fontsize=7, loc="lower left")
    _savefig(fig, f"fig_{tag}.pdf", out)


# ---------------------------------------------------------------------------
# multi-step agent
# ---------------------------------------------------------------------------

OUTCOMES = ["success", "loop", "step_limit", "premature_answer", "wrong_final_answer", "fabricated_answer"]
OUTCOME_LABEL = {"success": "Success", "loop": "Loop", "step_limit": "Step limit", "premature_answer": "Premature",
                 "wrong_final_answer": "Wrong answer", "fabricated_answer": "Fabricated"}


def analyze_agent(results_dir: Path, tag: str = "agent"):
    rows = load_jsonl(results_dir / "multistep.jsonl")
    if not rows:
        print(f"[analyze] no multi-step results in {results_dir}")
        return
    df = dedupe(rows, ("model", "strategy", "id"))
    df = df[df.transport_error.isna()].copy()
    out = results_dir / "summary"
    out.mkdir(exist_ok=True)
    _style()
    models = model_order(df)
    strats = strat_order(df, pool=AGENT_ORDER)
    rec = []
    for m in models:
        for s in strats:
            sub = df[(df.model_label == m) & (df.strategy == s)]
            if not len(sub):
                continue
            row = {"model": m, "strategy": s, "n": len(sub), "loop_any": sub.looped.mean(),
                   "steps": sub.steps.mean(), "calls": sub.n_model_calls.mean(), "latency": sub.latency_s.mean(),
                   "malformed_turns": sub.malformed_turns.mean(), "invalid_calls": sub.invalid_calls.mean()}
            for o in OUTCOMES:
                row[o] = (sub.outcome == o).mean()
            for v in ["normal", "transient", "not_found", "recoverable"]:
                vv = sub[sub.variant == v]
                row[f"success_{v}"] = vv.success.mean() if len(vv) else np.nan
            rec.append(row)
    t = pd.DataFrame(rec)
    t.to_csv(out / f"{tag}_outcomes.csv", index=False)
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"Model & Strategy & Success & Normal & Transient & Not found & Recov. & Loop & Steps \\", r"\midrule"]
    for m in models:
        first = True
        for _, r in t[t.model == m].iterrows():
            lines.append((_tex_escape(m) if first else "") + f" & {STRATEGY_LABEL.get(r.strategy, r.strategy)} & "
                         f"{_pct(r.success)} & {_pct(r.success_normal)} & {_pct(r.success_transient)} & "
                         f"{_pct(r.success_not_found)} & {_pct(r.success_recoverable)} & {_pct(r['loop'])} & "
                         f"{r.steps:.1f}" + r" \\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    _write("\n".join(lines) + "\n", f"table_{tag}.tex", out)

    # stacked outcome bars per model for baseline and the best strategy
    fig, axes = plt.subplots(1, len(strats), figsize=(2.0 * len(strats) + 1.4, 0.3 * len(models) + 1.4),
                             sharey=True, squeeze=False)
    for ax, s in zip(axes[0], strats):
        left = np.zeros(len(models))
        for oi, o in enumerate(OUTCOMES):
            vals = np.array([100 * t[(t.model == m) & (t.strategy == s)][o].sum() for m in models])
            ax.barh(range(len(models)), vals, left=left, color=SERIES[oi], hatch=HATCH[oi], edgecolor="white",
                    linewidth=1.0, height=0.62, label=OUTCOME_LABEL[o])
            left += vals
        ax.set_title(STRATEGY_LABEL.get(s, s), fontsize=8, color=INK)
        ax.set_xlim(0, 100)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models)
        ax.invert_yaxis()
        ax.set_xlabel("% of episodes")
    axes[0][0].legend(ncol=len(OUTCOMES), loc="upper left", bbox_to_anchor=(0, -0.35 if len(models) < 5 else -0.15),
                      fontsize=7)
    _savefig(fig, f"fig_{tag}_outcomes.pdf", out)


def write_model_table(model_info_path: Path, cfg_models: list[dict], out_dir: Path):
    """Table of evaluated models (size & quantization from `ollama show`, if available)."""
    info = json.loads(model_info_path.read_text()) if model_info_path.exists() else {}
    lines = [r"\begin{tabular}{llll}", r"\toprule", r"Label & Ollama tag & Params & Quantization \\", r"\midrule"]
    for m in cfg_models:
        i = info.get(m["tag"], {})
        lines.append(f"{_tex_escape(m.get('label', m['tag']))} & \\texttt{{{_tex_escape(m['tag'])}}} & "
                     f"{_tex_escape(i.get('parameter_size', m.get('params', 'n/a')))} & "
                     f"{_tex_escape(i.get('quantization_level', m.get('quant', 'n/a')))}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("\n".join(lines) + "\n", "table_models.tex", out_dir)


# ---------------------------------------------------------------------------
# Repeat-after-failure study ("feedback that backfires" at 0.5-8B)
# ---------------------------------------------------------------------------

WRONG_TO_REPEAT = ("not_found", "recoverable", "invalid")
FAMILY_ORDER = ["Qwen2.5", "Qwen3", "Llama3", "Gemma3", "Phi", "Other"]


def _first_events(df: pd.DataFrame) -> pd.DataFrame:
    """One row per episode that met >=1 failure: the FIRST failure and the model's next action."""
    rows = []
    for _, r in df.iterrows():
        evs = r.get("failure_events") or []
        if not evs:
            continue
        e = sorted(evs, key=lambda x: x["step"])[0]
        rows.append({"model_label": r.model_label, "strategy": r.strategy, "id": r["id"],
                     "sample": r.get("sample", 0), "variant": r.variant, "kind": e["kind"],
                     "next_action": e["next_action"], "params_b": r.get("params_b"),
                     "family_model": r.get("family_model")})
    return pd.DataFrame(rows)


def _cluster_boot_diff(a: dict, b: dict, n_boot: int = 2000, seed: int = 0):
    """Bootstrap CI for mean(b) - mean(a) over shared units (dict unit -> 0/1)."""
    units = sorted(set(a) & set(b))
    if not units:
        return (float("nan"),) * 3
    import random as _r
    rng = _r.Random(seed)
    d = [b[u] - a[u] for u in units]
    est = float(np.mean(d))
    boots = sorted(float(np.mean([d[rng.randrange(len(d))] for _ in d])) for _ in range(n_boot))
    return est, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def _spearman(x, y, n_perm: int = 5000, seed: int = 0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return float("nan"), float("nan")
    rx, ry = pd.Series(x).rank().values, pd.Series(y).rank().values
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    perm = [abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) for _ in range(n_perm)]
    p = (1 + sum(v >= abs(rho) for v in perm)) / (n_perm + 1)
    return rho, float(p)


def analyze_backfire(results_dir: Path, tag: str = "backfire") -> dict:
    rows = load_jsonl(results_dir / "multistep.jsonl")
    if not rows:
        print(f"[analyze] no multi-step results in {results_dir}")
        return {}
    df = dedupe(rows, ("model", "strategy", "id", "sample"))
    df = df[df.transport_error.isna()].copy()
    if "sample" not in df:
        df["sample"] = 0
    out = results_dir / "summary"
    out.mkdir(exist_ok=True)
    _style()
    models = model_order(df)
    strats = strat_order(df, pool=AGENT_ORDER)
    params = df.groupby("model_label").params_b.first().to_dict() if "params_b" in df else {}
    fams = df.groupby("model_label").family_model.first().to_dict() if "family_model" in df else {}
    fe = _first_events(df)
    fe.to_csv(out / f"{tag}_first_failure_events.csv", index=False)
    if not len(fe):
        print("[analyze] no failure events found")
        return {}
    fe["repeat"] = (fe.next_action == "exact_repeat").astype(int)
    fe["fix"] = (fe.next_action == "same_tool_new_args").astype(int)
    wrong = fe[fe.kind.isin(WRONG_TO_REPEAT)]
    trans = fe[fe.kind == "transient"]
    recov = fe[fe.kind == "recoverable"]

    # ---- per model x condition table ----
    rec = []
    for m in models:
        for s in strats:
            ep = df[(df.model_label == m) & (df.strategy == s)]
            w = wrong[(wrong.model_label == m) & (wrong.strategy == s)]
            t = trans[(trans.model_label == m) & (trans.strategy == s)]
            rv = recov[(recov.model_label == m) & (recov.strategy == s)]
            lo, hi = bootstrap_ci(w.repeat.tolist()) if len(w) else (np.nan, np.nan)
            rec.append({"model": m, "params_b": params.get(m), "family": fams.get(m), "strategy": s,
                        "episodes": len(ep), "success": ep.success.mean(), "loop": ep.looped.mean(),
                        "n_wrong_events": len(w), "repeat_after_failure": w.repeat.mean() if len(w) else np.nan,
                        "raf_ci_lo": lo, "raf_ci_hi": hi,
                        "repeat_not_found": w[w.kind == "not_found"].repeat.mean() if len(w) else np.nan,
                        "repeat_recoverable": w[w.kind == "recoverable"].repeat.mean() if len(w) else np.nan,
                        "fix_rate_recoverable": rv.fix.mean() if len(rv) else np.nan,
                        "correct_retry_transient": t.repeat.mean() if len(t) else np.nan,
                        "success_transient": ep[ep.variant == "transient"].success.mean(),
                        "success_not_found": ep[ep.variant == "not_found"].success.mean(),
                        "success_recoverable": ep[ep.variant == "recoverable"].success.mean(),
                        "success_normal": ep[ep.variant == "normal"].success.mean(),
                        "steps": ep.steps.mean(), "calls": ep.n_model_calls.mean(), "latency": ep.latency_s.mean(),
                        "tokens": (ep.prompt_tokens + ep.completion_tokens).mean()})
    t = pd.DataFrame(rec)
    t.to_csv(out / f"{tag}_per_model.csv", index=False)

    # LaTeX: repeat-after-failure per model (rows) x condition (cols)
    lines = [r"\begin{tabular}{lr" + "r" * len(strats) + "}", r"\toprule",
             "Model & Size (B) & " + " & ".join(STRATEGY_LABEL.get(s, s) for s in strats) + r" \\", r"\midrule"]
    for m in models:
        cells = []
        for s in strats:
            r = t[(t.model == m) & (t.strategy == s)]
            cells.append(_pct(r.iloc[0].repeat_after_failure) if len(r) else "n/a")
        ps = params.get(m)
        lines.append(f"{_tex_escape(m)} & {ps if ps is not None else 'n/a'} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("\n".join(lines) + "\n", f"table_{tag}_raf_per_model.tex", out)

    # ---- pooled condition comparison vs verbatim (paired cluster bootstrap) ----
    ref = "verbatim" if "verbatim" in strats else strats[0]

    def unit_map(frame, col):
        return {(r.model_label, r["id"], r["sample"]): int(r[col]) for _, r in frame.iterrows()}

    comp = []
    ep_succ = {s: {(r.model_label, r["id"], r["sample"]): int(bool(r.success))
                   for _, r in df[df.strategy == s].iterrows()} for s in strats}
    base_cost = df[df.strategy == ref].latency_s.mean()
    pvals = []
    for s in strats:
        w = wrong[wrong.strategy == s]
        tr = trans[trans.strategy == s]
        rv = recov[recov.strategy == s]
        ep = df[df.strategy == s]
        d_raf = _cluster_boot_diff(unit_map(wrong[wrong.strategy == ref], "repeat"), unit_map(w, "repeat"))
        d_succ = _cluster_boot_diff(ep_succ[ref], ep_succ[s])
        a, b2 = ep_succ[ref], ep_succ[s]
        shared = set(a) & set(b2)
        bc = sum(1 for u in shared if a[u] and not b2[u])
        cb = sum(1 for u in shared if (not a[u]) and b2[u])
        p = mcnemar_exact(bc, cb) if s != ref else 1.0
        pvals.append(p)
        comp.append({"strategy": s, "raf": w.repeat.mean(), "d_raf": d_raf[0], "d_raf_lo": d_raf[1],
                     "d_raf_hi": d_raf[2], "correct_retry_transient": tr.repeat.mean() if len(tr) else np.nan,
                     "fix_rate_recoverable": rv.fix.mean() if len(rv) else np.nan, "success": ep.success.mean(),
                     "d_success": d_succ[0], "d_succ_lo": d_succ[1], "d_succ_hi": d_succ[2],
                     "success_transient": ep[ep.variant == "transient"].success.mean(),
                     "loop": ep.looped.mean(), "latency_ratio": ep.latency_s.mean() / base_cost if base_cost else np.nan,
                     "p_success": p})
    c = pd.DataFrame(comp)
    c["p_success_holm"] = holm(c.p_success.tolist())
    c.to_csv(out / f"{tag}_conditions.csv", index=False)
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Condition & RAF & $\Delta$RAF [95\% CI] & Retry (transient) & Fix (recov.) & Success & "
             r"$\Delta$Success & Latency $\times$ \\", r"\midrule"]
    for _, r in c.iterrows():
        dr = "n/a" if r.strategy == ref else f"{100 * r.d_raf:+.1f} [{100 * r.d_raf_lo:+.1f}, {100 * r.d_raf_hi:+.1f}]"
        star = "*" if r.strategy != ref and r.p_success_holm < 0.05 else ""
        ds = "n/a" if r.strategy == ref else f"{100 * r.d_success:+.1f}{star}"
        lines.append(f"{STRATEGY_LABEL.get(r.strategy, r.strategy)} & {_pct(r.raf)} & {dr} & "
                     f"{_pct(r.correct_retry_transient)} & {_pct(r.fix_rate_recoverable)} & {_pct(r.success)} & "
                     f"{ds} & {r.latency_ratio:.2f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("\n".join(lines) + "\n", f"table_{tag}_conditions.tex", out)

    # ---- Figure 1: repeat-after-failure vs model size (reference condition) ----
    tv = t[t.strategy == ref].copy()
    rho, p_rho = _spearman(np.log(tv.params_b.astype(float)), tv.repeat_after_failure) \
        if tv.params_b.notna().any() else (float("nan"), float("nan"))
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.axvspan(0.1, 1.8, color="#f0efec", zorder=0)
    ax.text(0.38, 0.97, "range studied by\nGumaan (2026)", transform=ax.get_xaxis_transform(), va="top",
            fontsize=6.5, color=INK2)
    fam_list = [f for f in FAMILY_ORDER if f in set(tv.family.dropna())] + \
        sorted(set(tv.family.dropna()) - set(FAMILY_ORDER))
    for fi, fam in enumerate(fam_list or [None]):
        sub = tv[tv.family == fam] if fam is not None else tv
        sub = sub.dropna(subset=["params_b"]).sort_values("params_b")
        if not len(sub):
            continue
        col = SERIES[fi % len(SERIES)]
        ax.errorbar(sub.params_b, 100 * sub.repeat_after_failure,
                    yerr=[100 * (sub.repeat_after_failure - sub.raf_ci_lo), 100 * (sub.raf_ci_hi - sub.repeat_after_failure)],
                    color=col, marker="o", markersize=5, markeredgecolor="white", linewidth=2, capsize=0,
                    elinewidth=1, label=fam or "models")
    ax.set_xscale("log")
    ax.set_xlim(0.35, 11)
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.set_xlabel("Model size (billion parameters, log scale)")
    ax.set_ylabel("Repeats the failed call (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, loc="upper right")
    _savefig(fig, f"fig_{tag}_scale.pdf", out)

    # ---- Figure 2: conditions (two panels, same scale, no dual axis) ----
    cs = c.set_index("strategy").loc[strats]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 0.32 * len(strats) + 1.2), sharey=True)
    y = np.arange(len(strats))
    for ax, col, title, colr in [(axes[0], "raf", "Repeats a failed call\n(lower is better)", SERIES[1]),
                                 (axes[1], "correct_retry_transient", "Retries after a temporary outage\n(higher is better)", SERIES[0])]:
        vals = 100 * cs[col].astype(float).values
        ax.hlines(y, 0, vals, color=GRID, linewidth=2)
        ax.plot(vals, y, "o", color=colr, markersize=7, markeredgecolor="white")
        for yi, v in zip(y, vals):
            if np.isfinite(v):
                ax.text(v + 2, yi, f"{v:.0f}", va="center", fontsize=7, color=INK2)
        ax.set_xlim(0, 108)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("% of first failures")
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([STRATEGY_LABEL.get(s, s) for s in strats])
    axes[0].invert_yaxis()
    _savefig(fig, f"fig_{tag}_conditions.pdf", out)

    # ---- next-action distribution after the first failure (verbatim), by error kind ----
    na = fe[fe.strategy == ref].groupby("kind").next_action.value_counts(normalize=True).rename("share").reset_index()
    na.to_csv(out / f"{tag}_next_action_by_kind.csv", index=False)

    summary = {
        "n_models": len(models), "n_episodes": int(len(df)), "conditions": strats,
        "first_failure_events": int(len(fe)), "wrong_to_repeat_events_ref": int(len(wrong[wrong.strategy == ref])),
        "raf_ref_pooled": float(wrong[wrong.strategy == ref].repeat.mean()),
        "spearman_logsize_vs_raf": rho, "spearman_p": p_rho,
        "per_condition": c.drop(columns=[]).to_dict(orient="records"),
    }
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    T = tag.capitalize().replace("_", "")
    mac = [f"% auto-generated ({tag})",
           rf"\newcommand{{\{T}NumModels}}{{{len(models)}}}",
           rf"\newcommand{{\{T}NumEpisodes}}{{{len(df)}}}",
           rf"\newcommand{{\{T}RAF}}{{{_pct(summary['raf_ref_pooled'])}}}",
           rf"\newcommand{{\{T}Rho}}{{{rho:.2f}}}" if np.isfinite(rho) else rf"\newcommand{{\{T}Rho}}{{n/a}}"]
    _write("\n".join(mac) + "\n", f"macros_{tag}.tex", out)
    analyze_agent(results_dir, tag=tag)  # outcome tables / figure as well
    return summary


# ---------------------------------------------------------------------------
# Extension 1: probability (corrective gain) vs behaviour
# ---------------------------------------------------------------------------

RECORD_LABEL = {"verbatim": "Verbatim", "placebo": "Placebo error", "redacted": "Redacted call"}


def analyze_logprob(results_dir: Path, tag: str = "logprob") -> dict:
    """Reads results/<name>/logprob_gain.jsonl (written by scripts/06_logprob_replay.py) and relates
    the corrective gain G to behaviour (exact repeat after the first failure, verbatim condition)."""
    from .logprob import RECORDS, auroc

    rows = load_jsonl(results_dir / "logprob_gain.jsonl")
    if not rows:
        print(f"[analyze] no logprob results in {results_dir}")
        return {}
    g = pd.DataFrame(rows).drop_duplicates(subset=["model_label", "id"], keep="last")
    out = results_dir / "summary"
    out.mkdir(exist_ok=True)
    _style()
    ms = load_jsonl(results_dir / "multistep.jsonl")
    meta = {}
    for r in ms:
        meta.setdefault(r.get("model_label", r["model"]), (r.get("params_b"), r.get("family_model")))
    # behaviour per model (all first failures, verbatim, wrong-to-repeat kinds)
    beh = {}
    if ms:
        df = dedupe(ms, ("model", "strategy", "id", "sample"))
        fe = _first_events(df[df.strategy == "verbatim"])
        if len(fe):
            w = fe[fe.kind.isin(WRONG_TO_REPEAT)]
            beh = w.groupby("model_label").apply(lambda x: (x.next_action == "exact_repeat").mean()).to_dict()
    rec = []
    for m in model_order(g.rename(columns={"model_label": "model_label"})):
        sub = g[g.model_label == m]
        wsub = sub[sub.kind.isin(WRONG_TO_REPEAT)]
        row = {"model": m, "params_b": meta.get(m, (None, None))[0], "family": meta.get(m, (None, None))[1],
               "n_probes": len(sub), "raf_behaviour": beh.get(m, np.nan)}
        for r_ in RECORDS:
            col = f"G_{r_}_per_token"
            lo, hi = bootstrap_ci(sub[col].tolist()) if len(sub) else (np.nan, np.nan)
            row[f"G_{r_}"] = sub[col].mean()
            row[f"G_{r_}_lo"], row[f"G_{r_}_hi"] = lo, hi
            row[f"share_negative_{r_}"] = (sub[f"G_{r_}"] < 0).mean()
        # per-event: does a more negative G predict an actual exact repeat?
        row["auroc_negG_predicts_repeat"] = auroc((-wsub["G_verbatim"]).tolist(), wsub["repeated"].tolist()) \
            if len(wsub) else np.nan
        rec.append(row)
    t = pd.DataFrame(rec)
    t.to_csv(out / f"{tag}_per_model.csv", index=False)
    rho, p_rho = _spearman(t.G_verbatim, t.raf_behaviour)
    rho_size, p_size = _spearman(np.log(t.params_b.astype(float)), t.G_verbatim) \
        if t.params_b.notna().any() else (float("nan"), float("nan"))
    wall = g[g.kind.isin(WRONG_TO_REPEAT)]
    pooled_auc = auroc((-wall["G_verbatim"]).tolist(), wall["repeated"].tolist()) if len(wall) else float("nan")

    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Model & Size (B) & $G$ verbatim & $G$ placebo & $G$ redacted & $G<0$ (\%) & RAF (\%) \\",
             r"\midrule"]
    for _, r in t.sort_values("params_b").iterrows():
        f = lambda v: "n/a" if not np.isfinite(v) else f"{v:+.2f}"  # noqa: E731
        lines.append(f"{_tex_escape(r.model)} & {r.params_b if r.params_b is not None else 'n/a'} & "
                     f"{f(r.G_verbatim)} & {f(r.G_placebo)} & {f(r.G_redacted)} & "
                     f"{_pct(r.share_negative_verbatim)} & {_pct(r.raf_behaviour)}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write("\n".join(lines) + "\n", f"table_{tag}.tex", out)

    # figure: G (verbatim) vs behavioural repeat rate, one dot per model
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
    ax = axes[0]
    fams = [f for f in FAMILY_ORDER if f in set(t.family.dropna())] + sorted(set(t.family.dropna()) - set(FAMILY_ORDER))
    for fi, fam in enumerate(fams or [None]):
        sub = t[t.family == fam] if fam is not None else t
        ax.plot(sub.G_verbatim, 100 * sub.raf_behaviour, "o", color=SERIES[fi % len(SERIES)], markersize=6,
                markeredgecolor="white", label=fam or "models")
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_xlabel("Corrective gain G per token (verbatim)\nnegative = record makes the repeat more likely")
    ax.set_ylabel("Agent repeats the failed call (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.5, loc="upper right")
    ax.set_title(f"Probability vs behaviour (Spearman {rho:.2f})" if np.isfinite(rho) else "Probability vs behaviour",
                 fontsize=8)
    ax = axes[1]
    ts = t.sort_values("params_b")
    x = np.arange(len(ts))
    for ri, r_ in enumerate(RECORDS):
        ax.plot(x, ts[f"G_{r_}"], marker="o", color=SERIES[ri], markersize=5, markeredgecolor="white",
                linewidth=1.5, label=RECORD_LABEL[r_])
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(p) for p in ts.params_b], fontsize=6.5)
    ax.set_xlabel("Models ordered by size (B)")
    ax.set_ylabel("G per token")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.5)
    ax.set_title("Which part of the record does the damage?", fontsize=8)
    _savefig(fig, f"fig_{tag}.pdf", out)

    summary = {"n_models": int(len(t)), "n_probes": int(len(g)),
               "spearman_G_vs_raf": rho, "spearman_G_vs_raf_p": p_rho,
               "spearman_logsize_vs_G": rho_size, "spearman_logsize_vs_G_p": p_size,
               "pooled_auroc_negG_predicts_repeat": pooled_auc,
               "share_negative_verbatim": float((g.G_verbatim < 0).mean())}
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


# ---------------------------------------------------------------------------
# Extensions 2 and 3: thinking on vs off, native tool API vs JSON in the prompt
# ---------------------------------------------------------------------------

def _ext_metrics(ep: pd.DataFrame, fe: pd.DataFrame) -> dict:
    w = fe[fe.kind.isin(WRONG_TO_REPEAT)]
    tr = fe[fe.kind == "transient"]
    rv = fe[fe.kind == "recoverable"]
    return {"episodes": len(ep), "n_wrong_events": len(w),
            "raf": (w.next_action == "exact_repeat").mean() if len(w) else np.nan,
            "correct_retry": (tr.next_action == "exact_repeat").mean() if len(tr) else np.nan,
            "fix_rate": (rv.next_action == "same_tool_new_args").mean() if len(rv) else np.nan,
            "success": ep.success.mean() if len(ep) else np.nan,
            "loop": ep.looped.mean() if len(ep) else np.nan,
            "fabricated": (ep.outcome == "fabricated_answer").mean() if len(ep) else np.nan,
            "empty_turn_rate": (ep.empty_turns.fillna(0).sum() / ep.n_model_calls.sum())
            if "empty_turns" in ep and ep.n_model_calls.sum() else np.nan,
            "fallback_rate": (ep.content_call_fallbacks.fillna(0).sum() / ep.n_model_calls.sum())
            if "content_call_fallbacks" in ep and ep.n_model_calls.sum() else np.nan,
            "thinking_chars": ep.thinking_chars.fillna(0).mean() if "thinking_chars" in ep else 0.0,
            "latency": ep.latency_s.mean() if len(ep) else np.nan}


def _shared_tasks(a: pd.DataFrame, b: pd.DataFrame):
    """Keep only the (task, sample) units present in both runs, so the comparison is paired."""
    ka = set(zip(a["id"], a["sample"]))
    kb = set(zip(b["id"], b["sample"]))
    k = ka & kb
    return (a[[u in k for u in zip(a["id"], a["sample"])]], b[[u in k for u in zip(b["id"], b["sample"])]])


def _events_of(fe: pd.DataFrame, model: str, strategy: str, ep: pd.DataFrame) -> pd.DataFrame:
    if not len(fe):
        return fe
    k = set(zip(ep["id"], ep["sample"]))
    sub = fe[(fe.model == model) & (fe.strategy == strategy)]
    return sub[[u in k for u in zip(sub["id"], sub["sample"])]]


def _paired_success(a: pd.DataFrame, b: pd.DataFrame):
    ua = {(r["id"], r.get("sample", 0)): int(bool(r.success)) for _, r in a.iterrows()}
    ub = {(r["id"], r.get("sample", 0)): int(bool(r.success)) for _, r in b.iterrows()}
    est, lo, hi = _cluster_boot_diff(ua, ub)
    shared = set(ua) & set(ub)
    bc = sum(1 for u in shared if ua[u] and not ub[u])
    cb = sum(1 for u in shared if not ua[u] and ub[u])
    return est, lo, hi, mcnemar_exact(bc, cb)


def analyze_extensions(ext_dir: Path, main_dir: Path, tag: str = "ext") -> dict:
    """Compare (a) Qwen3 with thinking ON (ext run) vs OFF (main run), and (b) the native tool API
    (ext run, condition 'native') vs JSON in the prompt (main run, condition 'verbatim')."""
    ext = load_jsonl(ext_dir / "multistep.jsonl")
    main = load_jsonl(main_dir / "multistep.jsonl") if main_dir is not None else []
    if not ext:
        print(f"[analyze] no extension results in {ext_dir}")
        return {}
    df = dedupe(ext + main, ("model", "strategy", "id", "sample"))
    df = df[df.transport_error.isna()].copy()
    for col in ("tag", "think"):
        if col not in df:
            df[col] = None
    df["tag"] = df["tag"].fillna(df["model"].str.replace("+think", "", regex=False))
    out = ext_dir / "summary"
    out.mkdir(exist_ok=True)
    _style()
    fe_all = _first_events(df)
    if len(fe_all):
        fe_all = fe_all.merge(df[["model_label", "strategy", "id", "sample", "model"]].drop_duplicates(),
                              on=["model_label", "strategy", "id", "sample"], how="left")
    summary: dict = {}

    # ---- (a) thinking ----
    think_models = sorted(set(df[df.model.str.endswith("+think")].model))
    trows = []
    for tm in think_models:
        base = tm[: -len("+think")]
        on_all, off_all = df[df.model == tm], df[df.model == base]
        for s in sorted(set(on_all.strategy) & set(off_all.strategy), key=lambda x: AGENT_ORDER.index(x)
                        if x in AGENT_ORDER else 99):
            on, off = _shared_tasks(on_all[on_all.strategy == s], off_all[off_all.strategy == s])
            m_on = _ext_metrics(on, _events_of(fe_all, tm, s, on))
            m_off = _ext_metrics(off, _events_of(fe_all, base, s, off))
            d, lo, hi, p = _paired_success(off, on)
            trows.append({"tag": base, "params_b": on.params_b.dropna().iloc[0] if on.params_b.notna().any()
                          else None, "strategy": s,
                          **{f"{k}_off": v for k, v in m_off.items()}, **{f"{k}_on": v for k, v in m_on.items()},
                          "d_success": d, "d_success_lo": lo, "d_success_hi": hi, "p_success": p})
    if trows:
        tt = pd.DataFrame(trows)
        tt["p_success_holm"] = holm(tt.p_success.tolist())
        tt.to_csv(out / f"{tag}_thinking.csv", index=False)
        lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
                 r" & & \multicolumn{2}{c}{RAF (\%)} & \multicolumn{2}{c}{Retry (\%)} & "
                 r"\multicolumn{2}{c}{Success (\%)} & \\",
                 r"Model & Condition & off & on & off & on & off & on & Empty (\%) \\", r"\midrule"]
        for _, r in tt.sort_values(["params_b", "strategy"]).iterrows():
            star = "*" if r.p_success_holm < 0.05 else ""
            lines.append(f"{_tex_escape(r.tag)} & {STRATEGY_LABEL.get(r.strategy, r.strategy)} & "
                         f"{_pct(r.raf_off)} & {_pct(r.raf_on)} & {_pct(r.correct_retry_off)} & "
                         f"{_pct(r.correct_retry_on)} & {_pct(r.success_off)} & {_pct(r.success_on)}{star} & "
                         f"{_pct(r.empty_turn_rate_on)}" + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        _write("\n".join(lines) + "\n", f"table_{tag}_thinking.tex", out)
        v = tt[tt.strategy == "verbatim"].sort_values("params_b")
        if len(v):
            fig, ax = plt.subplots(figsize=(4.2, 2.8))
            ax.plot(v.params_b, 100 * v.raf_off, marker="o", color=SERIES[0], linewidth=2, markersize=6,
                    markeredgecolor="white", label="thinking off")
            ax.plot(v.params_b, 100 * v.raf_on, marker="o", color=SERIES[1], linewidth=2, markersize=6,
                    markeredgecolor="white", label="thinking on")
            ax.set_xscale("log")
            ax.set_xticks([0.6, 1.7, 4, 8])
            ax.set_xticklabels(["0.6", "1.7", "4", "8"])
            ax.set_xlabel("Qwen3 size (billion parameters, log scale)")
            ax.set_ylabel("Repeats the failed call (%)")
            ax.set_ylim(0, 100)
            ax.yaxis.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.legend(fontsize=7)
            _savefig(fig, f"fig_{tag}_thinking.pdf", out)
        summary["thinking"] = tt.to_dict(orient="records")

    # ---- (b) native tool API vs JSON in the prompt ----
    nrows = []
    for model in sorted(set(df[df.strategy == "native"].model)):
        nat, js = _shared_tasks(df[(df.model == model) & (df.strategy == "native")],
                                df[(df.model == model) & (df.strategy == "verbatim")])
        if not len(js):
            continue
        m_n = _ext_metrics(nat, _events_of(fe_all, model, "native", nat))
        m_j = _ext_metrics(js, _events_of(fe_all, model, "verbatim", js))
        d, lo, hi, p = _paired_success(js, nat)
        nrows.append({"model": model, "model_label": nat.model_label.iloc[0],
                      "params_b": nat.params_b.dropna().iloc[0] if nat.params_b.notna().any() else None,
                      **{f"{k}_json": v for k, v in m_j.items()}, **{f"{k}_native": v for k, v in m_n.items()},
                      "d_success": d, "d_success_lo": lo, "d_success_hi": hi, "p_success": p})
    if nrows:
        nt = pd.DataFrame(nrows)
        nt["p_success_holm"] = holm(nt.p_success.tolist())
        nt.to_csv(out / f"{tag}_native.csv", index=False)
        lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
                 r" & \multicolumn{2}{c}{RAF (\%)} & \multicolumn{2}{c}{Retry (\%)} & "
                 r"\multicolumn{2}{c}{Success (\%)} & \\",
                 r"Model & JSON & native & JSON & native & JSON & native & Fallback (\%) \\", r"\midrule"]
        for _, r in nt.sort_values("params_b").iterrows():
            star = "*" if r.p_success_holm < 0.05 else ""
            lines.append(f"{_tex_escape(r.model_label)} & {_pct(r.raf_json)} & {_pct(r.raf_native)} & "
                         f"{_pct(r.correct_retry_json)} & {_pct(r.correct_retry_native)} & {_pct(r.success_json)} & "
                         f"{_pct(r.success_native)}{star} & {_pct(r.fallback_rate_native)}" + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        _write("\n".join(lines) + "\n", f"table_{tag}_native.tex", out)
        ns = nt.sort_values("params_b")
        fig, ax = plt.subplots(figsize=(4.6, 0.32 * len(ns) + 1.1))
        y = np.arange(len(ns))
        ax.hlines(y, 100 * ns.raf_json, 100 * ns.raf_native, color=GRID, linewidth=2)
        ax.plot(100 * ns.raf_json, y, "o", color=SERIES[0], markersize=7, markeredgecolor="white",
                label="JSON in prompt")
        ax.plot(100 * ns.raf_native, y, "o", color=SERIES[1], markersize=7, markeredgecolor="white",
                label="native tool API")
        ax.set_yticks(y)
        ax.set_yticklabels(ns.model_label)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Repeats the failed call (%)")
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.legend(fontsize=7, loc="lower right")
        _savefig(fig, f"fig_{tag}_native.pdf", out)
        summary["native"] = nt.to_dict(orient="records")
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary
