"""Middle point between the two models (suggested in the proposal review):
frozen sentence-embedding features + one logistic regression per label.

No fine-tuning, so it isolates how much of DistilBERT's gain comes from
contextual representations versus from task-specific fine-tuning.

C and both thresholds are chosen on grouped-by-game out-of-fold predictions over
train+val, the same policy as the other two models (see docs/data_provenance.md
for why not on the val split).

Usage:  python -m src.embed_linear   (needs sentence-transformers)
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .evaluate import LABELS, evaluate, print_report, save_report, tune_thresholds
from .paths import REPORTS, SPLITS

C_GRID = [0.25, 1.0, 4.0, 16.0]


def load(name):
    df = pd.read_csv(SPLITS / f"{name}.csv")
    return df, df["review"].fillna("").tolist(), df[LABELS].values.astype(int)


def main():
    from sentence_transformers import SentenceTransformer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--min-precision", type=float, default=0.80)
    args = ap.parse_args()

    tr, tr_txt, ytr = load("train")
    va, va_txt, yva = load("val")
    te, te_txt, yte = load("test")

    enc = SentenceTransformer(args.model)
    Etr, Eva, Ete = (enc.encode(t, batch_size=64, show_progress_bar=True,
                                normalize_embeddings=True)
                     for t in (tr_txt, va_txt, te_txt))

    def fit(X, y, Xe, C):
        s = np.zeros((len(Xe), len(LABELS)))
        for k in range(len(LABELS)):
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=4000)
            clf.fit(X, y[:, k])
            s[:, k] = clf.predict_proba(Xe)[:, 1]
        return s

    full = np.vstack([Etr, Eva])
    y_full = np.vstack([ytr, yva])
    groups = np.concatenate([tr["game"].values, va["game"].values])
    strata_full = np.concatenate([tr["stratum"].values, va["stratum"].values])

    def oof(C, n_splits=5):
        s = np.zeros((len(full), len(LABELS)))
        for i, j in GroupKFold(n_splits=n_splits).split(full, y_full, groups):
            s[j] = fit(full[i], y_full[i], full[j], C)
        return s

    best = None
    for C in C_GRID:
        s = oof(C)
        thr = tune_thresholds(y_full, s, min_precision=args.min_precision)
        res = evaluate(y_full, s, thr, strata=strata_full,
                       name=f"embed+logreg C={C} [train+val OOF]",
                       min_precision=args.min_precision)
        print(f"  C={C:<6} OOF macro-F1 {res['macro_f1']:.3f}  "
              + "  ".join(f"{l} P{res['per_label'][l]['precision']:.2f}/"
                          f"R{res['per_label'][l]['recall']:.2f}" for l in LABELS))
        if best is None or res["macro_f1"] > best[0]:
            best = (res["macro_f1"], C, thr, res)

    _, C, thr, oof_res = best
    print(f"\nselected C={C}, thresholds "
          + ", ".join(f"{l}={thr[l]['threshold']}" for l in LABELS))
    print_report(oof_res)
    print_report(evaluate(yva, fit(Etr, ytr, Eva, C), thr, strata=va["stratum"].values,
                          name=f"embed+logreg C={C} [held-out val games]",
                          min_precision=args.min_precision))
    ste = fit(full, y_full, Ete, C)
    test_res = evaluate(yte, ste, thr, strata=te["stratum"].values,
                        name="MiniLM embeddings + logistic regression [test]",
                        min_precision=args.min_precision)
    print_report(test_res)
    pd.DataFrame({"item_id": te["item_id"],
                  **{f"{l}_score": ste[:, k] for k, l in enumerate(LABELS)}}
                 ).to_csv(REPORTS / "embed_test_scores.csv", index=False)
    save_report({"oof": oof_res, "test": test_res, "C": C, "encoder": args.model},
                REPORTS / "embed_linear.json")


if __name__ == "__main__":
    main()
