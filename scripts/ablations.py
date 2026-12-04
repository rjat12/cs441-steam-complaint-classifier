"""Vary the baseline's key design decisions and measure each one (rubric 3b).

Everything is scored on grouped-by-game out-of-fold predictions over train+val,
the same protocol used to pick the deployed configuration, so no ablation touches
the test split. Each row changes one thing from the chosen setup.

Usage:  python scripts/ablations.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import LABELS, evaluate, tune_thresholds  # noqa: E402
from src.paths import REPORTS, SPLITS  # noqa: E402

WORD = dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
            strip_accents="unicode", lowercase=True)
CHAR = dict(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
            sublinear_tf=True, lowercase=True)


def feats(word=True, char=True, word_over=None, char_over=None):
    parts = []
    if word:
        parts.append(("word", TfidfVectorizer(**{**WORD, **(word_over or {})})))
    if char:
        parts.append(("char", TfidfVectorizer(**{**CHAR, **(char_over or {})})))
    return FeatureUnion(parts)


def run(texts, y, groups, make_vec, C, balanced=True, n_splits=5):
    s = np.zeros((len(texts), len(LABELS)))
    for tr_i, ev_i in GroupKFold(n_splits=n_splits).split(texts, y, groups):
        vec = make_vec()
        Xtr, Xev = vec.fit_transform(texts[tr_i]), vec.transform(texts[ev_i])
        for k in range(len(LABELS)):
            clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear",
                                     class_weight="balanced" if balanced else None)
            clf.fit(Xtr, y[tr_i][:, k])
            s[ev_i, k] = clf.predict_proba(Xev)[:, 1]
    thr = tune_thresholds(y, s, min_precision=0.80)
    return evaluate(y, s, thr, name="ablation", min_precision=0.80)


def main():
    tr = pd.read_csv(SPLITS / "train.csv")
    va = pd.read_csv(SPLITS / "val.csv")
    d = pd.concat([tr, va], ignore_index=True)
    texts = d["review"].fillna("").values
    y = d[LABELS].values.astype(int)
    groups = d["game"].values

    rows = []
    settings = [
        ("chosen: word 1-2 + char_wb 3-5, C=4, balanced", lambda: feats(), 4.0, True),
        ("word n-grams only", lambda: feats(char=False), 4.0, True),
        ("char n-grams only", lambda: feats(word=False), 4.0, True),
        ("word unigrams only (no bigrams, no char)",
         lambda: feats(char=False, word_over={"ngram_range": (1, 1)}), 4.0, True),
        ("no sublinear tf",
         lambda: feats(word_over={"sublinear_tf": False},
                       char_over={"sublinear_tf": False}), 4.0, True),
        ("min_df=1 (keep hapax terms)",
         lambda: feats(word_over={"min_df": 1}, char_over={"min_df": 1}), 4.0, True),
        ("char 2-6 grams instead of 3-5",
         lambda: feats(char_over={"ngram_range": (2, 6)}), 4.0, True),
        ("no class weighting", lambda: feats(), 4.0, False),
        ("C=0.5 (stronger regularisation)", lambda: feats(), 0.5, True),
        ("C=16 (weaker regularisation)", lambda: feats(), 16.0, True),
    ]
    print(f"{'setting':46} {'OOF macro-F1':>12}  {'perf F1':>8} {'story F1':>9}  delta")
    base = None
    for name, mk, C, bal in settings:
        r = run(texts, y, groups, mk, C, bal)
        m = r["macro_f1"]
        base = m if base is None else base
        rows.append({"setting": name, "macro_f1": round(m, 4),
                     "perf_f1": round(r["per_label"]["perf"]["f1"], 4),
                     "story_f1": round(r["per_label"]["story"]["f1"], 4),
                     "perf_precision": round(r["per_label"]["perf"]["precision"], 4),
                     "story_precision": round(r["per_label"]["story"]["precision"], 4),
                     "delta_vs_chosen": round(m - base, 4),
                     "thresholds": r["thresholds"]})
        print(f"{name:46} {m:12.3f}  {rows[-1]['perf_f1']:8.3f} {rows[-1]['story_f1']:9.3f}  "
              f"{m - base:+.3f}")

    pd.DataFrame(rows).drop(columns=["thresholds"]).to_csv(
        REPORTS / "ablations_tfidf.csv", index=False)
    with open(REPORTS / "ablations_tfidf.json", "w") as fh:
        json.dump(rows, fh, indent=2)
    print(f"\nwrote {REPORTS / 'ablations_tfidf.csv'}")


if __name__ == "__main__":
    main()
