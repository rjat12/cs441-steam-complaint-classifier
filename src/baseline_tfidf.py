"""Baseline: TF-IDF features + one logistic regression per label (binary relevance).

Word 1-2 grams catch phrases like "frame rate", char 3-5 grams catch typos and
"unoptimised/unoptimized" spelling drift.

Thresholds are chosen under the proposal's precision floor, but *not* on the
343-row val split: with only 67 `story` positives there, the precision >= 0.80
region of the val PR curve rests on about six reviews, and the threshold it picks
(0.94) throws away almost all recall. Instead C and the two thresholds are chosen
on out-of-fold predictions over train+val, with folds grouped by game so a review
is never scored by a model that saw its own game. That gives ~500 `perf` and ~300
`story` positives to estimate precision from. The held-out val split is still
reported, as a single-fold check on the same choice. Test is scored once, with
the thresholds frozen.

Usage:  python -m src.baseline_tfidf
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion

from .evaluate import LABELS, evaluate, print_report, save_report, tune_thresholds
from .paths import MODELS, REPORTS, SPLITS

C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]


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


def oof_scores(texts, y, groups, C, n_splits=5):
    """Out-of-fold probabilities with folds grouped by game."""
    out = np.zeros((len(texts), len(LABELS)))
    for tr_i, ev_i in GroupKFold(n_splits=n_splits).split(texts, y, groups):
        vec = features()
        Xtr = vec.fit_transform(texts[tr_i])
        Xev = vec.transform(texts[ev_i])
        out[ev_i], _ = fit_scores(Xtr, y[tr_i], Xev, C)
    return out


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

    # --- model + threshold selection: grouped-by-game OOF over train+val ---
    txt_full = np.concatenate([Xtr_txt, Xva_txt])
    y_full = np.vstack([ytr, yva])
    groups = np.concatenate([tr["game"].values, va["game"].values])
    strata_full = np.concatenate([tr["stratum"].values, va["stratum"].values])
    print(f"selection: {len(txt_full)} rows, {len(set(groups))} games, grouped 5-fold OOF")

    best = None
    for C in C_GRID:
        s = oof_scores(txt_full, y_full, groups, C)
        thr = tune_thresholds(y_full, s, min_precision=args.min_precision)
        res = evaluate(y_full, s, thr, strata=strata_full,
                       name=f"tfidf C={C} [train+val OOF]", min_precision=args.min_precision)
        print(f"  C={C:<5} OOF macro-F1 {res['macro_f1']:.3f}  "
              + "  ".join(f"{l} P{res['per_label'][l]['precision']:.2f}/"
                          f"R{res['per_label'][l]['recall']:.2f}" for l in LABELS))
        if best is None or res["macro_f1"] > best[0]:
            best = (res["macro_f1"], C, thr, res)

    _, C, thr, oof_res = best
    print(f"\nselected C={C}, thresholds "
          + ", ".join(f"{l}={thr[l]['threshold']}" for l in LABELS))
    for l in LABELS:
        if not thr[l]["met_precision_target"]:
            print(f"  ! no threshold reached precision {args.min_precision} for '{l}' in OOF")
    print_report(oof_res)

    # single-fold check: train only -> held-out val games, same C and thresholds
    vec = features()
    Xtr = vec.fit_transform(Xtr_txt)
    sv, _ = fit_scores(Xtr, ytr, vec.transform(Xva_txt), C)
    print_report(evaluate(yva, sv, thr, strata=va["stratum"].values,
                          name=f"tfidf C={C} [held-out val games]",
                          min_precision=args.min_precision))

    # refit on train+val, then score test once
    vec = features()
    Xfull = vec.fit_transform(txt_full)
    ste, models = fit_scores(Xfull, y_full, vec.transform(Xte_txt), C)
    test_res = evaluate(yte, ste, thr, strata=te["stratum"].values,
                        name="TF-IDF + logistic regression [test]",
                        min_precision=args.min_precision)
    print_report(test_res)
    top_terms(vec, models)

    joblib.dump({"vectorizer": vec, "models": models, "thresholds": thr, "C": C},
                MODELS / "tfidf_logreg.joblib")
    save_report({"oof": oof_res, "test": test_res}, REPORTS / "tfidf_logreg.json")

    pd.DataFrame({"item_id": te["item_id"],
                  **{f"{l}_score": ste[:, k] for k, l in enumerate(LABELS)}}
                 ).to_csv(REPORTS / "tfidf_test_scores.csv", index=False)

    err = te.copy()
    for k, lab in enumerate(LABELS):
        err[f"{lab}_score"] = ste[:, k].round(3)
        err[f"{lab}_pred"] = (ste[:, k] >= thr[lab]["threshold"]).astype(int)
    wrong = err[(err["perf_pred"] != err["perf"]) | (err["story_pred"] != err["story"])]
    wrong.to_csv(REPORTS / "tfidf_test_errors.csv", index=False)
    print(f"wrote {len(wrong)} test errors -> {REPORTS / 'tfidf_test_errors.csv'}")


if __name__ == "__main__":
    main()
