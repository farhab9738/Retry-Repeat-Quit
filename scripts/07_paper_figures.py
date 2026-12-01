"""STEP 7 - extra figures for the paper (run after 03_analyze.py and 06_logprob_replay.py).

    python scripts/07_paper_figures.py                       # reads results/, writes paper_ieee/figures/

Makes:
    fig_next_action.pdf   what each model does right after its first failed call (verbatim condition),
                          split into failures where repeating is wrong and temporary outages
    fig_gain.pdf          corrective gain G per model for the three failure records (needs the replay)
    fig_extensions.pdf    task success with reasoning on vs off (Qwen3), and native tool API vs JSON
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tcr.analysis import GRID, INK, INK2, SERIES, _style  # noqa: E402
from tcr.data import ROOT  # noqa: E402

ACTIONS = [("exact_repeat", "exact repeat", SERIES[1]), ("same_tool_new_args", "same tool, new arguments", SERIES[2]),
           ("other_tool", "other tool", SERIES[3]), ("stopped", "stopped (final answer)", SERIES[0]),
           ("malformed", "malformed output", "#a9a8a3")]
WRONG = ["invalid", "not_found", "recoverable"]
FAM_ORDER = ["SmolLM2", "Qwen2.5", "Qwen3", "Llama3", "Gemma3"]


def _model_order(df):
    m = df[["model_label", "params_b", "family_model"]].drop_duplicates("model_label")
    m["f"] = m.family_model.map(lambda f: FAM_ORDER.index(f) if f in FAM_ORDER else 99)
    return m.sort_values(["f", "params_b"]).model_label.tolist()


def fig_next_action(res: Path, out: Path):
    fe = pd.read_csv(res / "backfire" / "summary" / "backfire_first_failure_events.csv")
    v = fe[fe.strategy == "verbatim"]
    order = _model_order(v)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.5), sharey=True)
    for ax, (title, kinds) in zip(axes, [("Repeating is wrong (invalid, not found, fixable)", WRONG),
                                          ("Temporary outage (repeating is correct)", ["transient"])]):
        sub = v[v.kind.isin(kinds)]
        y = np.arange(len(order))
        left = np.zeros(len(order))
        for key, lab, col in ACTIONS:
            share = np.array([(sub[sub.model_label == m].next_action == key).mean()
                              if (sub.model_label == m).any() else 0.0 for m in order])
            ax.barh(y, 100 * share, left=100 * left, color=col, edgecolor="white", linewidth=1.0, height=0.72,
                    label=lab)
            left += share
        n = [int((sub.model_label == m).sum()) for m in order]
        for yi, ni in zip(y, n):
            ax.text(101.5, yi, f"n={ni}", va="center", fontsize=6.3, color=INK2)
        ax.set_xlim(0, 100)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("Share of first failures (%)")
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(order)))
    axes[0].set_yticklabels(order, fontsize=7)
    axes[0].invert_yaxis()
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 0.985, 1))
    _save(fig, out / "fig_next_action")


def fig_gain(res: Path, out: Path):
    p = res / "backfire" / "summary" / "backfire_logprob_per_model.csv"
    if not p.exists():
        print("[skip] no replay results")
        return
    t = pd.read_csv(p).sort_values("params_b").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    x = np.arange(len(t))
    for i, (rec, lab) in enumerate([("verbatim", "verbatim"), ("placebo", "placebo error"),
                                    ("redacted", "redacted call")]):
        off = (i - 1) * 0.22
        ax.errorbar(x + off, t[f"G_{rec}"], yerr=[t[f"G_{rec}"] - t[f"G_{rec}_lo"], t[f"G_{rec}_hi"] - t[f"G_{rec}"]],
                    fmt="o", color=SERIES[i], markersize=4.5, markeredgecolor="white", elinewidth=1.2, capsize=0,
                    label=lab)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.text(len(t) - 0.5, -0.02, "record makes the\nfailed call more likely", fontsize=6, color=INK2, ha="right",
            va="top")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}" for m in t.model], fontsize=6.3, rotation=30, ha="right")
    ax.set_ylabel("Corrective gain G (nats per token)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.5, loc="upper left", frameon=False)
    fig.tight_layout()
    _save(fig, out / "fig_gain")


def fig_extensions(res: Path, out: Path):
    th = pd.read_csv(res / "backfire_ext" / "summary" / "backfire_ext_thinking.csv")
    na = pd.read_csv(res / "backfire_ext" / "summary" / "backfire_ext_native.csv").sort_values("params_b")
    th = th[th.strategy == "verbatim"].sort_values("params_b")
    th["label"] = th.tag.map(lambda t: "Qwen3-" + t.split(":")[1].split("-")[0].upper())
    rows = [("Reasoning off vs on (Qwen3)", th.label.tolist(), th.success_off, th.success_on, th.p_success_holm,
             ("reasoning off", "reasoning on")),
            ("JSON in prompt vs native tool API", na.model_label.tolist(), na.success_json, na.success_native,
             na.p_success_holm, ("JSON in prompt", "native tool API"))]
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.6), gridspec_kw={"height_ratios": [len(th) + 1.5, len(na) + 1.5]})
    for ax, (title, labels, a, b, p, names) in zip(axes, rows):
        y = np.arange(len(labels))
        ax.hlines(y, 100 * np.asarray(a), 100 * np.asarray(b), color=GRID, linewidth=2.2)
        ax.plot(100 * np.asarray(a), y, "o", color=SERIES[0], markersize=5.5, markeredgecolor="white", label=names[0])
        ax.plot(100 * np.asarray(b), y, "o", color=SERIES[1], markersize=5.5, markeredgecolor="white", label=names[1])
        for yi, pi in zip(y, np.asarray(p)):
            if pi < 0.05:
                ax.text(101, yi, "*", va="center", fontsize=9, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=6.8)
        ax.invert_yaxis()
        ax.set_xlim(0, 104)
        ax.set_title(title, fontsize=8, color=INK, pad=16)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.legend(fontsize=6.3, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
                  handletextpad=0.2, columnspacing=1.2)
    axes[1].set_xlabel("Task success (%) on the 48 shared tasks")
    fig.tight_layout()
    _save(fig, out / "fig_extensions")


def _save(fig, stem: Path):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("written", stem.with_suffix(".pdf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "paper_ieee" / "figures"))
    a = ap.parse_args()
    _style()
    res, out = Path(a.results), Path(a.out)
    fig_next_action(res, out)
    fig_gain(res, out)
    fig_extensions(res, out)


if __name__ == "__main__":
    main()
