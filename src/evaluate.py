"""One metric harness used by every model (baseline, embeddings, DistilBERT) so
the numbers in the write-up are comparable.

Primary metric: macro-F1 over the two labels.
Also: per-label precision/recall/F1/support, exact-match accuracy, and the same
figures restricted to the stratum=='random' subset (the keyword-seeded strata
inflate label prevalence, so the random subset is the honest prevalence view).
"""
import json

import numpy as np

LABELS = ["perf", "story"]


def _prf(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "support": int(y_true.sum()),
            "n": int(len(y_true))}


def tune_thresholds(y_true, y_score, min_precision=0.80, grid=None):
    """Per-label threshold: maximise F1 subject to precision >= min_precision.

    The application needs high precision (calling a neutral review a complaint
    misleads the user), so the constraint comes first; if no threshold reaches
    it, fall back to the best-F1 threshold and flag it.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    grid = np.arange(0.05, 0.96, 0.01) if grid is None else np.asarray(grid)
    out = {}
    for k, lab in enumerate(LABELS):
        best, best_uncon = None, None
        for t in grid:
            m = _prf(y_true[:, k], y_score[:, k] >= t)
            cand = (m["f1"], m["precision"], float(t))
            if best_uncon is None or cand[0] > best_uncon[0]:
                best_uncon = cand
            if m["precision"] >= min_precision and (best is None or cand[0] > best[0]):
                best = cand
        if best is not None:
            out[lab] = {"threshold": round(best[2], 3), "met_precision_target": True}
        else:
            out[lab] = {"threshold": round(best_uncon[2], 3), "met_precision_target": False}
    return out


def evaluate(y_true, y_score, thresholds, strata=None, name="model", min_precision=0.80):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    thr = np.array([thresholds[lab]["threshold"] if isinstance(thresholds[lab], dict)
                    else thresholds[lab] for lab in LABELS])
    y_pred = (y_score >= thr).astype(int)

    per_label = {lab: _prf(y_true[:, k], y_pred[:, k]) for k, lab in enumerate(LABELS)}
    macro_f1 = float(np.mean([per_label[lab]["f1"] for lab in LABELS]))
    exact = float((y_pred == y_true).all(axis=1).mean())

    res = {
        "name": name,
        "n": int(len(y_true)),
        "thresholds": {lab: float(thr[k]) for k, lab in enumerate(LABELS)},
        "macro_f1": macro_f1,
        "exact_match_accuracy": exact,
        "per_label": per_label,
        "meets_target": bool(macro_f1 >= 0.80
                             and all(per_label[lab]["precision"] >= min_precision
                                     for lab in LABELS)),
    }

    if strata is not None:
        strata = np.asarray(strata)
        mask = strata == "random"
        if mask.sum() > 0:
            rl = {lab: _prf(y_true[mask, k], y_pred[mask, k]) for k, lab in enumerate(LABELS)}
            res["random_stratum_only"] = {
                "n": int(mask.sum()),
                "macro_f1": float(np.mean([rl[lab]["f1"] for lab in LABELS])),
                "exact_match_accuracy": float((y_pred[mask] == y_true[mask]).all(axis=1).mean()),
                "per_label": rl,
            }
    return res


def print_report(res):
    print(f"\n=== {res['name']}  (n={res['n']}) ===")
    print(f"macro-F1              {res['macro_f1']:.3f}")
    print(f"exact-match accuracy  {res['exact_match_accuracy']:.3f}")
    print(f"{'label':8s} {'thr':>5} {'prec':>6} {'rec':>6} {'F1':>6} {'supp':>5} "
          f"{'tp':>4} {'fp':>4} {'fn':>4}")
    for lab in LABELS:
        m = res["per_label"][lab]
        print(f"{lab:8s} {res['thresholds'][lab]:5.2f} {m['precision']:6.3f} {m['recall']:6.3f} "
              f"{m['f1']:6.3f} {m['support']:5d} {m['tp']:4d} {m['fp']:4d} {m['fn']:4d}")
    print(f"target (macro-F1>=0.80 and both precisions>=0.80): "
          f"{'MET' if res['meets_target'] else 'not met'}")
    if "random_stratum_only" in res:
        r = res["random_stratum_only"]
        print(f"\n  random stratum only (n={r['n']}): macro-F1 {r['macro_f1']:.3f}, "
              f"exact-match {r['exact_match_accuracy']:.3f}")
        for lab in LABELS:
            m = r["per_label"][lab]
            print(f"    {lab:8s} P {m['precision']:.3f}  R {m['recall']:.3f}  "
                  f"F1 {m['f1']:.3f}  supp {m['support']}")


def save_report(res, path):
    with open(path, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {path}")
