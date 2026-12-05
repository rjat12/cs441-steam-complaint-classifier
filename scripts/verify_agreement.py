"""Compare a second annotator's labels against the LLM drafts, and re-score the models.

Works for any second pass that writes the standard store format -- the blind
human pass (`scripts/verify_labels.py`, annotator HUMAN-verify) or the blind
second-model pass (`scripts/second_annotator.py`, annotator SONNET-blind).
Point --other at its jsonl and name it with --other-name.

Two questions, which are not the same question:

  1. Do the two passes agree?  Per-label percent agreement and Cohen's kappa
     with a bootstrap CI, plus the 2x2 confusion, so a systematic bias (one pass
     over-calling a label) is visible rather than averaged away.

  2. Would the reported results change if the second pass were ground truth?
     Every model's frozen thresholds and saved test scores are re-scored twice
     on the *same* rows -- once against the drafts, once against the second pass.
     Restricting to a subset moves the metrics on its own, so only the delta on
     identical rows is informative. Nothing is re-tuned.

Usage:
  python scripts/verify_agreement.py                                  # human pass
  python scripts/verify_agreement.py --other reports/second_labels.jsonl \
                                     --other-name SONNET-blind
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import LABELS, evaluate  # noqa: E402
from src.paths import POOL, REPORTS  # noqa: E402

DRAFT = REPORTS / "draft_labels.jsonl"

# (report json, saved per-item scores). Thresholds come from the report and are
# never re-tuned here: the point is to re-score the frozen models.
MODELS = {
    "TF-IDF": ("tfidf_logreg.json", "tfidf_test_scores.csv"),
    "MiniLM": ("embed_linear.json", "embed_test_scores.csv"),
    "DistilBERT": ("distilbert.json", "distilbert_test_scores.csv"),
}


def read_jsonl(path, split):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"missing {path}")
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return {r["item_id"]: r for r in rows if r.get("split") == split}


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    n = len(a)
    if n == 0:
        return float("nan")
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def boot_ci(fn, n, rng, boot, *arrays):
    vals = []
    for _ in range(boot):
        idx = rng.integers(0, n, n)
        v = fn(*[a[idx] for a in arrays])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def load_scores(name):
    rep_path, csv_path = MODELS[name]
    rep = json.loads((REPORTS / rep_path).read_text())
    thr = rep["test"]["thresholds"]
    sc = {}
    for line in open(REPORTS / csv_path).read().splitlines()[1:]:
        if not line.strip():
            continue
        item, p, s = line.split(",")
        sc[item] = (float(p), float(s))
    return thr, sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--other", default=str(REPORTS / "verify_labels.jsonl"))
    ap.add_argument("--other-name", default="HUMAN-verify")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=441)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    bname = a.other_name
    short = bname.split("-")[0][:7]
    out_path = Path(a.out) if a.out else REPORTS / f"agreement_{bname}.json"

    draft = read_jsonl(DRAFT, a.split)
    other = read_jsonl(a.other, a.split)
    if not other:
        raise SystemExit(f"no {bname} labels for split '{a.split}' in {a.other}")
    shared = [i for i in other if i in draft]
    if not shared:
        raise SystemExit("no overlap between the two label sets")
    pool = {r["item_id"]: r for r in
            (json.loads(l) for l in open(POOL / f"{a.split}_pool.jsonl") if l.strip())}
    rng = np.random.default_rng(a.seed)
    n, n_total = len(shared), len(draft)

    yd = np.array([[draft[i][lab] for lab in LABELS] for i in shared], int)
    yo = np.array([[other[i][lab] for lab in LABELS] for i in shared], int)
    strata = np.array([pool[i]["stratum"] for i in shared])
    borderline = np.array(["BORDERLINE" in str(draft[i].get("note", "")) for i in shared])

    res = {"split": a.split, "annotator_a": "CLAUDE-draft", "annotator_b": bname,
           "n_compared": n, "n_split": n_total, "coverage": round(n / n_total, 3),
           "bootstrap": a.boot, "per_label": {}}

    print(f"\nAGREEMENT: CLAUDE-draft vs {bname} -- {a.split}")
    print(f"{n} of {n_total} reviews labelled independently by both "
          f"({n / n_total:.0%} of the split)\n")
    print(f"{'label':8s} {'agree':>7s} {'kappa':>7s} {'95% CI':>18s}   "
          f"{'draft+':>7s} {short + '+':>8s}   confusion (d/o: 1/1 1/0 0/1 0/0)")
    for k, lab in enumerate(LABELS):
        d, o = yd[:, k], yo[:, k]
        ag = float((d == o).mean())
        kp = kappa(d, o)
        lo, hi = boot_ci(kappa, n, rng, a.boot, d, o)
        c11 = int(((d == 1) & (o == 1)).sum()); c10 = int(((d == 1) & (o == 0)).sum())
        c01 = int(((d == 0) & (o == 1)).sum()); c00 = int(((d == 0) & (o == 0)).sum())
        print(f"{lab:8s} {ag:7.3f} {kp:7.3f} [{lo:+.3f}, {hi:+.3f}]   "
              f"{d.mean():7.3f} {o.mean():8.3f}   {c11:4d} {c10:4d} {c01:4d} {c00:4d}")
        res["per_label"][lab] = {
            "n": n, "pct_agree": round(ag, 4), "kappa": round(kp, 4),
            "kappa_ci95": [round(lo, 4), round(hi, 4)],
            "draft_pos_rate": round(float(d.mean()), 4),
            "other_pos_rate": round(float(o.mean()), 4),
            "confusion": {"both_1": c11, "draft_only": c10,
                          "other_only": c01, "both_0": c00},
        }

    exact = float((yd == yo).all(axis=1).mean())
    res["exact_match_agreement"] = round(exact, 4)
    print(f"\nboth labels identical on {exact:.1%} of the {n} reviews "
          f"({int(round(exact * n))}/{n})")

    off_d = np.array([draft[i].get("offtopic", 0) for i in shared], int)
    off_o = np.array([other[i].get("offtopic", 0) for i in shared], int)
    res["offtopic"] = {"draft": int(off_d.sum()), "other": int(off_o.sum()),
                       "both": int((off_d & off_o).sum())}
    print(f"off-topic flags: draft {off_d.sum()}, {bname} {off_o.sum()}, "
          f"agreed {int((off_d & off_o).sum())}")

    # Diagnostic subsets. NOT the headline: BORDERLINE items were flagged by the
    # draft pass precisely because they were hard, so their kappa is expected to
    # be lower and must not be mixed into the overall estimate.
    res["subsets"] = {}
    for tag, mask in [("borderline-flagged", borderline), ("not-flagged", ~borderline),
                      ("stratum=random", strata == "random"),
                      ("stratum=seeded", strata != "random")]:
        if mask.sum() < 5:
            continue
        sub = {"n": int(mask.sum())}
        for k, lab in enumerate(LABELS):
            sub[lab] = {"pct_agree": round(float((yd[mask, k] == yo[mask, k]).mean()), 3),
                        "kappa": round(kappa(yd[mask, k], yo[mask, k]), 3)}
        res["subsets"][tag] = sub
    print("\ndiagnostic subsets (not the headline estimate):")
    for tag, sub in res["subsets"].items():
        print(f"  {tag:20s} n={sub['n']:<4} " + "  ".join(
            f"{lab} agree={sub[lab]['pct_agree']:.2f} k={sub[lab]['kappa']:+.2f}"
            for lab in LABELS))

    # ---- would the reported results change? ----
    print(f"\nRE-SCORING THE FROZEN MODELS ON THESE {n} REVIEWS")
    print("same rows, same thresholds, only the ground truth differs\n")
    print(f"{'model':14s} {'macroF1(draft)':>15s} {'macroF1(' + short + ')':>15s} "
          f"{'delta':>8s} {'95% CI of delta':>20s}")

    scores = {}
    for name in MODELS:
        thr, sc = load_scores(name)
        if [i for i in shared if i not in sc]:
            print(f"  ({name}: some items have no saved score, skipped)")
            continue
        scores[name] = (thr, np.array([sc[i] for i in shared], float))

    chosen = json.loads((REPORTS / "per_label_best.json").read_text())["chosen"]
    res_chosen = None
    if all(m in scores for m in chosen.values()):
        thr_pl = {lab: scores[chosen[lab]][0][lab] for lab in LABELS}
        s_pl = np.column_stack([scores[chosen[lab]][1][:, k]
                                for k, lab in enumerate(LABELS)])
        scores["per-label"] = (thr_pl, s_pl)
        res_chosen = dict(chosen)

    res["rescoring"] = {}
    for name, (thr, s) in scores.items():
        rd = evaluate(yd, s, thr, strata=strata, name=name)
        ro = evaluate(yo, s, thr, strata=strata, name=name)
        delta = ro["macro_f1"] - rd["macro_f1"]
        vals = []
        for _ in range(min(a.boot, 2000)):
            idx = rng.integers(0, n, n)
            vals.append(evaluate(yo[idx], s[idx], thr, name="b")["macro_f1"]
                        - evaluate(yd[idx], s[idx], thr, name="b")["macro_f1"])
        lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        print(f"{name:14s} {rd['macro_f1']:15.3f} {ro['macro_f1']:15.3f} "
              f"{delta:+8.3f} {f'[{lo:+.3f}, {hi:+.3f}]':>20s}")
        res["rescoring"][name] = {
            "thresholds": thr,
            "draft_truth": {"macro_f1": round(rd["macro_f1"], 4),
                            "exact_match": round(rd["exact_match_accuracy"], 4),
                            "per_label": {l: {m: round(rd["per_label"][l][m], 4)
                                              for m in ("precision", "recall", "f1")}
                                          for l in LABELS}},
            "other_truth": {"macro_f1": round(ro["macro_f1"], 4),
                            "exact_match": round(ro["exact_match_accuracy"], 4),
                            "per_label": {l: {m: round(ro["per_label"][l][m], 4)
                                              for m in ("precision", "recall", "f1")}
                                          for l in LABELS}},
            "delta_macro_f1": round(delta, 4),
            "delta_ci95": [round(lo, 4), round(hi, 4)],
        }

    rank_d = sorted(res["rescoring"],
                    key=lambda m: -res["rescoring"][m]["draft_truth"]["macro_f1"])
    rank_o = sorted(res["rescoring"],
                    key=lambda m: -res["rescoring"][m]["other_truth"]["macro_f1"])
    res["per_label_models"] = res_chosen
    res["ranking_draft_truth"] = rank_d
    res["ranking_other_truth"] = rank_o
    res["ranking_stable"] = rank_d == rank_o
    print(f"\nranking under draft labels: {' > '.join(rank_d)}")
    print(f"ranking under {bname}: {' > '.join(rank_o)}")
    print("ranking is UNCHANGED" if rank_d == rank_o else
          "*** ranking CHANGES -- say so in the report ***")

    out_path.write_text(json.dumps(res, indent=1))
    print(f"\n-> {out_path}")


if __name__ == "__main__":
    main()
