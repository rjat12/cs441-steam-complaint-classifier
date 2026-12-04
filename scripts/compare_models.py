"""Collect every model's test report into one table for the write-up.

Reads whatever reports exist, so it can be run after the baseline alone and
again once the neural models have finished.

Usage:  python scripts/compare_models.py
        -> reports/model_comparison.csv  (+ markdown on stdout)
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
LABELS = ["perf", "story"]

MODELS = [
    ("TF-IDF + logreg", "tfidf_logreg.json"),
    ("MiniLM embeddings + logreg", "embed_linear.json"),
    ("DistilBERT fine-tuned", "distilbert.json"),
    ("per-label best (OOF-chosen)", "per_label_best.json"),
]
TARGET_F1, TARGET_P = 0.80, 0.80


def row(label, rep):
    t = rep["test"]
    r = t.get("random_stratum_only", {})
    out = {"model": label, "n_test": t["n"],
           "macro_f1": round(t["macro_f1"], 3),
           "exact_match": round(t["exact_match_accuracy"], 3)}
    for lab in LABELS:
        m = t["per_label"][lab]
        out[f"{lab}_thr"] = t["thresholds"][lab]
        out[f"{lab}_p"] = round(m["precision"], 3)
        out[f"{lab}_r"] = round(m["recall"], 3)
        out[f"{lab}_f1"] = round(m["f1"], 3)
    out["macro_f1_random"] = round(r.get("macro_f1", float("nan")), 3) if r else ""
    out["meets_target"] = "yes" if t["meets_target"] else "no"
    return out


def main():
    rows = []
    for label, fname in MODELS:
        p = REPORTS / fname
        if not p.exists():
            print(f"  (skipping {label}: {p.name} not found)", file=sys.stderr)
            continue
        rows.append(row(label, json.load(open(p))))
    if not rows:
        raise SystemExit("no reports found -- run a model first")

    out = REPORTS / "model_comparison.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    hdr = ["model", "macro-F1", "exact", "perf P/R/F1", "story P/R/F1",
           "macro-F1 (random)", f"target (F1>={TARGET_F1}, P>={TARGET_P})"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "|".join(["---"] * len(hdr)) + "|")
    for r in rows:
        print(f"| {r['model']} | {r['macro_f1']:.3f} | {r['exact_match']:.3f} "
              f"| {r['perf_p']:.2f} / {r['perf_r']:.2f} / {r['perf_f1']:.2f} "
              f"| {r['story_p']:.2f} / {r['story_r']:.2f} / {r['story_f1']:.2f} "
              f"| {r['macro_f1_random']} | {r['meets_target']} |")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
