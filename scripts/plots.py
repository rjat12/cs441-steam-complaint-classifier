"""Figures for the report: PR curves per label, and macro-F1 with bootstrap CIs.

Usage:  python scripts/plots.py   -> reports/figures/*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import LABELS  # noqa: E402
from src.paths import REPORTS, SPLITS  # noqa: E402

FIGS = REPORTS / "figures"
MODELS = {"TF-IDF": ("tfidf_test_scores.csv", "tfidf_logreg.json", "#4C72B0"),
          "MiniLM": ("embed_test_scores.csv", "embed_linear.json", "#DD8452"),
          "DistilBERT": ("distilbert_test_scores.csv", "distilbert.json", "#55A868")}


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    te = pd.read_csv(SPLITS / "test.csv")
    y = te[LABELS].values.astype(int)

    scores, thr = {}, {}
    for n, (sc_f, rep_f, _) in MODELS.items():
        sc = pd.read_csv(REPORTS / sc_f).set_index("item_id")
        scores[n] = np.column_stack([sc.loc[te["item_id"], f"{l}_score"].values for l in LABELS])
        rep = json.load(open(REPORTS / rep_f))
        thr[n] = (rep.get("oof") or rep.get("selection"))["thresholds"]

    # --- figure 1: PR curves, one panel per label ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (k, lab) in zip(axes, enumerate(LABELS)):
        for n, (_, _, colour) in MODELS.items():
            p, r, t = precision_recall_curve(y[:, k], scores[n][:, k])
            ax.plot(r, p, color=colour, lw=1.8, label=n)
            op = thr[n][lab]
            j = int(np.searchsorted(t, op))
            j = min(j, len(p) - 1)
            ax.plot(r[j], p[j], "o", color=colour, ms=7, mec="white", mew=1.2)
        ax.axhline(0.80, ls="--", lw=1, color="#888")
        ax.text(0.015, 0.815, "precision floor 0.80", fontsize=8, color="#666")
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.set_title(f"`{lab}`  (n=200, {int(y[:, k].sum())} positives)", fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25, lw=0.6)
        ax.legend(loc="lower left", fontsize=9, frameon=False)
    fig.suptitle("Test precision-recall; dots are the frozen operating points", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "pr_curves.png", dpi=170)
    print(f"wrote {FIGS / 'pr_curves.png'}")

    # --- figure 2: macro-F1 with bootstrap CIs, and the ablation deltas ---
    sig = json.load(open(REPORTS / "significance.json"))
    names = list(sig["models"])
    vals = [sig["models"][n]["macro_f1"] for n in names]
    los = [vals[i] - sig["models"][n]["ci95"][0] for i, n in enumerate(names)]
    his = [sig["models"][n]["ci95"][1] - vals[i] for i, n in enumerate(names)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4),
                             gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    colours = ["#4C72B0", "#DD8452", "#55A868", "#8172B3"]
    ax.bar(names, vals, color=colours, width=0.6)
    ax.errorbar(names, vals, yerr=[los, his], fmt="none", ecolor="#333", capsize=5, lw=1.3)
    ax.axhline(0.80, ls="--", lw=1.2, color="#C44E52")
    ax.text(-0.45, 0.812, "target 0.80", fontsize=9, color="#C44E52")
    for i, v in enumerate(vals):
        ax.text(i, v + his[i] + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("test macro-F1")
    ax.set_ylim(0, 1.0)
    ax.set_title("Test macro-F1, 95% bootstrap CI (10k draws)", fontsize=11)
    ax.tick_params(axis="x", labelrotation=12, labelsize=9)
    ax.grid(axis="y", alpha=0.25, lw=0.6)

    ab = pd.read_csv(REPORTS / "ablations_tfidf.csv").iloc[1:]  # drop the chosen row
    ab = ab.sort_values("delta_vs_chosen")
    ax = axes[1]
    ax.barh(ab["setting"], ab["delta_vs_chosen"], color="#C44E52", height=0.62)
    ax.axvline(0, color="#333", lw=1)
    ax.set_xlabel("change in OOF macro-F1 vs the chosen baseline setup")
    ax.set_title("Baseline ablations (train+val, grouped OOF)", fontsize=11)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    fig.tight_layout()
    fig.savefig(FIGS / "macro_f1_and_ablations.png", dpi=170)
    print(f"wrote {FIGS / 'macro_f1_and_ablations.png'}")


if __name__ == "__main__":
    main()
