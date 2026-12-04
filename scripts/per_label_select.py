"""Pick the best model per label on OOF, then score that combination on test once.

`perf` and `story` are independent classifiers, so nothing requires one model to
serve both. Which model wins each label is decided on the out-of-fold numbers
(never on test), and only the resulting combination is scored on test.

Usage:  python scripts/per_label_select.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import LABELS, evaluate, print_report, save_report  # noqa: E402
from src.paths import REPORTS, SPLITS  # noqa: E402

SOURCES = {
    "TF-IDF": ("tfidf_logreg.json", "tfidf_test_scores.csv"),
    "MiniLM": ("embed_linear.json", "embed_test_scores.csv"),
    "DistilBERT": ("distilbert.json", "distilbert_test_scores.csv"),
}


def oof_block(rep):
    """Reports name the selection block 'oof' (linear models) or 'selection'."""
    return rep.get("oof") or rep.get("selection")


def main():
    have = {}
    for name, (rep_f, sc_f) in SOURCES.items():
        rp, sp = REPORTS / rep_f, REPORTS / sc_f
        if not (rp.exists() and sp.exists()):
            print(f"  (skipping {name}: need both {rep_f} and {sc_f})", file=sys.stderr)
            continue
        rep = json.load(open(rp))
        if oof_block(rep) is None:
            print(f"  (skipping {name}: no OOF block in {rep_f})", file=sys.stderr)
            continue
        have[name] = (rep, pd.read_csv(sp).set_index("item_id"))
    if len(have) < 2:
        raise SystemExit("need at least two models with OOF reports and test scores")

    te = pd.read_csv(SPLITS / "test.csv")
    y = te[LABELS].values.astype(int)

    print("OOF F1 per label (the basis for the choice):")
    chosen, scores, thr = {}, np.zeros((len(te), len(LABELS))), {}
    for k, lab in enumerate(LABELS):
        table = {n: oof_block(r)["per_label"][lab]["f1"] for n, (r, _) in have.items()}
        print(f"  {lab:6} " + "  ".join(f"{n} {v:.3f}" for n, v in table.items()))
        pick = max(table, key=table.get)
        chosen[lab] = pick
        rep, sc = have[pick]
        scores[:, k] = sc.loc[te["item_id"], f"{lab}_score"].values
        thr[lab] = {"threshold": oof_block(rep)["thresholds"][lab]}
    print("\nchosen: " + ", ".join(f"{l} -> {m}" for l, m in chosen.items()))

    res = evaluate(y, scores, thr, strata=te["stratum"].values,
                   name="per-label best (chosen on OOF) [test]")
    print_report(res)
    save_report({"chosen": chosen, "test": res}, REPORTS / "per_label_best.json")


if __name__ == "__main__":
    main()
