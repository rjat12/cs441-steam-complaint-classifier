"""Middle point between the two models (suggested in the proposal review):
frozen sentence-embedding features + one logistic regression per label.

No fine-tuning, so it isolates how much of DistilBERT's gain comes from
contextual representations versus from task-specific fine-tuning.

Usage:  python -m src.embed_linear   (needs sentence-transformers; use Colab)
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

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

    best = None
    for C in C_GRID:
        sv = fit(Etr, ytr, Eva, C)
        thr = tune_thresholds(yva, sv, min_precision=args.min_precision)
        res = evaluate(yva, sv, thr, strata=va["stratum"].values,
                       name=f"embed+logreg C={C} [val]", min_precision=args.min_precision)
        print(f"  C={C:<6} val macro-F1 {res['macro_f1']:.3f}")
        if best is None or res["macro_f1"] > best[0]:
            best = (res["macro_f1"], C, thr, res)

    _, C, thr, val_res = best
    print_report(val_res)
    ste = fit(np.vstack([Etr, Eva]), np.vstack([ytr, yva]), Ete, C)
    test_res = evaluate(yte, ste, thr, strata=te["stratum"].values,
                        name=f"MiniLM embeddings + logistic regression [test]",
                        min_precision=args.min_precision)
    print_report(test_res)
    save_report({"val": val_res, "test": test_res, "C": C, "encoder": args.model},
                REPORTS / "embed_linear.json")


if __name__ == "__main__":
    main()
