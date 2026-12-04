"""Is one model significantly better than another on the test set? (rubric 3c)

Two tests, because they answer different questions:

  * McNemar's exact test on paired per-label correctness. The two models saw the
    same 200 reviews, so the right comparison is the discordant pairs: reviews one
    got right and the other got wrong. Exact binomial, not the chi-square
    approximation, because the discordant counts here are small (5-30).
  * Bootstrap confidence intervals on macro-F1 and on the paired difference,
    resampling reviews with replacement (10,000 draws, percentile interval). F1 is
    not an average over reviews, so it has no closed-form standard error.

Both are computed at each model's frozen threshold, the same operating point used
in the results table. Nothing here is used to choose a model.

Usage:  python scripts/significance.py [--boot 10000]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import LABELS  # noqa: E402
from src.paths import REPORTS, SPLITS  # noqa: E402

# model -> (scores csv, report json for the frozen thresholds)
MODELS = {
    "TF-IDF": ("tfidf_test_scores.csv", "tfidf_logreg.json"),
    "MiniLM": ("embed_test_scores.csv", "embed_linear.json"),
    "DistilBERT": ("distilbert_test_scores.csv", "distilbert.json"),
}
PAIR = "per-label best"


def macro_f1(y, p):
    out = []
    for k in range(y.shape[1]):
        tp = int(((p[:, k] == 1) & (y[:, k] == 1)).sum())
        fp = int(((p[:, k] == 1) & (y[:, k] == 0)).sum())
        fn = int(((p[:, k] == 0) & (y[:, k] == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(out)), out


def load(te):
    preds, thr = {}, {}
    for name, (sc_f, rep_f) in MODELS.items():
        sc = pd.read_csv(REPORTS / sc_f).set_index("item_id")
        rep = json.load(open(REPORTS / rep_f))
        t = (rep.get("oof") or rep.get("selection"))["thresholds"]
        thr[name] = t
        preds[name] = np.column_stack(
            [(sc.loc[te["item_id"], f"{l}_score"].values >= t[l]).astype(int) for l in LABELS])
    # the OOF-chosen pair: MiniLM for perf, DistilBERT for story
    preds[PAIR] = np.column_stack([preds["MiniLM"][:, 0], preds["DistilBERT"][:, 1]])
    thr[PAIR] = {"perf": thr["MiniLM"]["perf"], "story": thr["DistilBERT"]["story"]}
    return preds, thr


def power_curve(y, preds, rng, a="DistilBERT", b="TF-IDF",
                sizes=(200, 300, 400, 600, 800, 1200), trials=300, inner=300):
    """How large would the test set need to be to call this difference?

    Resample `m` reviews from the 200 we have (so the simulated set has the same
    error distribution), bootstrap a 95% interval inside each trial, and count how
    often it excludes zero. This is an estimate under the assumption that more test
    reviews would look like these, not a guarantee.
    """
    rows = []
    print(f"\nPower estimate for {a} > {b} (resampled from the real test errors):")
    print(f"{'n':>6} {'P(95% CI excludes 0)':>22}")
    for m in sizes:
        wins = 0
        for _ in range(trials):
            s_ = rng.integers(0, len(y), m)
            ys, pa, pb = y[s_], preds[a][s_], preds[b][s_]
            ii = rng.integers(0, m, (inner, m))
            d = np.array([macro_f1(ys[i], pa[i])[0] - macro_f1(ys[i], pb[i])[0] for i in ii])
            lo, hi = np.percentile(d, [2.5, 97.5])
            wins += lo > 0 or hi < 0
        rows.append({"n": m, "power": wins / trials})
        print(f"{m:6} {wins / trials:21.0%}")
    return {"comparison": f"{a} vs {b}", "curve": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=441)
    ap.add_argument("--power", action="store_true",
                    help="also estimate the test-set size needed to resolve "
                         "DistilBERT vs TF-IDF")
    args = ap.parse_args()

    te = pd.read_csv(SPLITS / "test.csv")
    y = te[LABELS].values.astype(int)
    preds, thr = load(te)
    names = list(preds)
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(y), size=(args.boot, len(y)))

    out = {"n_test": int(len(y)), "boot": args.boot, "models": {}, "pairs": {}}

    print(f"Bootstrap {args.boot} draws over the {len(y)} test reviews, "
          f"percentile intervals.\n")
    print(f"{'model':16} {'macro-F1':>9}  {'95% CI':>16}   per-label F1")
    boots = {}
    for n in names:
        m, per = macro_f1(y, preds[n])
        b = np.array([macro_f1(y[i], preds[n][i])[0] for i in idx])
        boots[n] = b
        lo, hi = np.percentile(b, [2.5, 97.5])
        out["models"][n] = {"macro_f1": m, "ci95": [float(lo), float(hi)],
                            "per_label_f1": dict(zip(LABELS, per)),
                            "thresholds": thr[n]}
        print(f"{n:16} {m:9.3f}  [{lo:.3f}, {hi:.3f}]   "
              + "  ".join(f"{l} {v:.3f}" for l, v in zip(LABELS, per)))

    print(f"\nMcNemar exact test, per label (b = only A right, c = only B right):\n")
    print(f"{'A vs B':34} {'label':6} {'b':>4} {'c':>4} {'p':>8}  verdict")
    for a, b_ in itertools.combinations(names, 2):
        key = f"{a} vs {b_}"
        out["pairs"][key] = {}
        for k, lab in enumerate(LABELS):
            ca = preds[a][:, k] == y[:, k]
            cb = preds[b_][:, k] == y[:, k]
            nb = int((ca & ~cb).sum())
            nc = int((~ca & cb).sum())
            p = binomtest(nb, nb + nc, 0.5).pvalue if nb + nc else 1.0
            better = a if nb > nc else (b_ if nc > nb else "tie")
            verdict = (f"{better} (p={p:.3f})" if p < 0.05
                       else "no significant difference")
            out["pairs"][key][lab] = {"b": nb, "c": nc, "p_value": float(p),
                                      "significant": bool(p < 0.05), "favours": better}
            print(f"{key:34} {lab:6} {nb:4} {nc:4} {p:8.4f}  {verdict}")
        # paired bootstrap on the macro-F1 difference
        d = boots[a] - boots[b_]
        lo, hi = np.percentile(d, [2.5, 97.5])
        out["pairs"][key]["macro_f1_diff"] = {
            "point": out["models"][a]["macro_f1"] - out["models"][b_]["macro_f1"],
            "ci95": [float(lo), float(hi)], "excludes_zero": bool(lo > 0 or hi < 0)}
        print(f"{'':34} {'macro':6} diff {out['pairs'][key]['macro_f1_diff']['point']:+.3f} "
              f"95% CI [{lo:+.3f}, {hi:+.3f}]"
              + ("  significant" if lo > 0 or hi < 0 else "  includes 0"))
        print()

    if args.power:
        out["power"] = power_curve(y, preds, rng)

    with open(REPORTS / "significance.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {REPORTS / 'significance.json'}")


if __name__ == "__main__":
    main()
