"""Baseline: TF-IDF features + one logistic regression per label (binary relevance).

Word 1-2 grams catch phrases like "frame rate", char 3-5 grams catch typos and
"unoptimised/unoptimized" spelling drift. C is selected on the validation split
by macro-F1 at precision-constrained thresholds; thresholds are then frozen and
applied unchanged to the test split.

Usage:  python -m src.baseline_tfidf
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from .evaluate import LABELS, evaluate, print_report, save_report, tune_thresholds
from .paths import MODELS, REPORTS, SPLITS

C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def features():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 strip_accents="unicode", lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                 sublinear_tf=True, lowercase=True)),
    ])


def load(name):
    df = pd.read_csv(SPLITS / f"{name}.csv")
    return df, df["review"].fillna("").values, df[LABELS].values.astype(int)


def fit_scores(X_tr, y_tr, X_ev, C):
    scores = np.zeros((X_ev.shape[0], len(LABELS)))
    models = {}
    for k, lab in enumerate(LABELS):
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000,
                                 solver="liblinear")
        clf.fit(X_tr, y_tr[:, k])
        scores[:, k] = clf.predict_proba(X_ev)[:, 1]
        models[lab] = clf
    return scores, models


def top_terms(vec, models, n=15):
    names = np.array(vec.get_feature_names_out())
    for lab, clf in models.items():
        w = clf.coef_[0]
        idx = np.argsort(w)[-n:][::-1]
        print(f"\n  top '{lab}' terms: " + ", ".join(repr(t) for t in names[idx]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-precision", type=float, default=0.80)
    args = ap.parse_args()

    tr, Xtr_txt, ytr = load("train")
    va, Xva_txt, yva = load("val")
    te, Xte_txt, yte = load("test")
    print(f"train {len(tr)} | val {len(va)} | test {len(te)}")

    vec = features()
    Xtr = vec.fit_transform(Xtr_txt)
    Xva = vec.transform(Xva_txt)
    print(f"features: {Xtr.shape[1]}")

    best = None
    for C in C_GRID:
        sv, _ = fit_scores(Xtr, ytr, Xva, C)
        thr = tune_thresholds(yva, sv, min_precision=args.min_precision)
        res = evaluate(yva, sv, thr, strata=va["stratum"].values, name=f"tfidf C={C} [val]",
                       min_precision=args.min_precision)
        print(f"  C={C:<5} val macro-F1 {res['macro_f1']:.3f}  "
              + "  ".join(f"{l} P{res['per_label'][l]['precision']:.2f}/"
                          f"R{res['per_label'][l]['recall']:.2f}" for l in LABELS))
        if best is None or res["macro_f1"] > best[0]:
            best = (res["macro_f1"], C, thr, res)

    _, C, thr, val_res = best
    print(f"\nselected C={C}, thresholds "
          + ", ".join(f"{l}={thr[l]['threshold']}" for l in LABELS))
    for l in LABELS:
        if not thr[l]["met_precision_target"]:
            print(f"  ! no threshold reached precision {args.min_precision} for '{l}' on val")
    print_report(val_res)

    # refit on train+val, then score test once
    vec = features()
    Xfull = vec.fit_transform(np.concatenate([Xtr_txt, Xva_txt]))
    yfull = np.vstack([ytr, yva])
    Xte = vec.transform(Xte_txt)
    ste, models = fit_scores(Xfull, yfull, Xte, C)

    test_res = evaluate(yte, ste, thr, strata=te["stratum"].values,
                        name="TF-IDF + logistic regression [test]",
                        min_precision=args.min_precision)
    print_report(test_res)
    top_terms(vec, models)

    joblib.dump({"vectorizer": vec, "models": models, "thresholds": thr, "C": C},
                MODELS / "tfidf_logreg.joblib")
    save_report({"val": val_res, "test": test_res}, REPORTS / "tfidf_logreg.json")

    err = te.copy()
    for k, lab in enumerate(LABELS):
        err[f"{lab}_score"] = ste[:, k].round(3)
        err[f"{lab}_pred"] = (ste[:, k] >= thr[lab]["threshold"]).astype(int)
    wrong = err[(err["perf_pred"] != err["perf"]) | (err["story_pred"] != err["story"])]
    wrong.to_csv(REPORTS / "tfidf_test_errors.csv", index=False)
    print(f"wrote {len(wrong)} test errors -> {REPORTS / 'tfidf_test_errors.csv'}")


if __name__ == "__main__":
    main()
