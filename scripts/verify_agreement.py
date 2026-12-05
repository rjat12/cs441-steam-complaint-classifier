"""Compare the blind human labels against the LLM drafts, and re-score the models.

Two questions, which are not the same question:

  1. Do the human and draft passes agree?  Per-label percent agreement and
     Cohen's kappa with a bootstrap CI, plus the 2x2 confusion so a systematic
     bias (drafts over-calling one label) is visible rather than averaged away.

  2. Would the reported results change if the human labels were ground truth?
     Every model's frozen thresholds and saved test scores are re-scored twice
     on the *same* verified subset -- once against the drafts, once against the
     human labels. Restricting to a subset moves the metrics on its own, so only
     the draft-vs-human delta on identical rows is informative.

Usage:  python scripts/verify_agreement.py [--split test] [--boot 10000]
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
HUMAN = REPORTS / "verify_labels.jsonl"
OUT = REPORTS / "verify_agreement.json"

# (report json, saved per-item scores) -- thresholds come from the report, never
# re-tuned here: the point is to re-score the frozen models, not to refit them.
MODELS = {
    "TF-IDF": ("tfidf_logreg.json", "tfidf_test_scores.csv"),
    "MiniLM": ("embed_linear.json", "embed_test_scores.csv"),
    "DistilBERT": ("distilbert.json", "distilbert_test_scores.csv"),
}


def read_jsonl(path, split):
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
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=441)
    a = ap.parse_args()

    draft = read_jsonl(DRAFT, a.split)
    human = read_jsonl(HUMAN, a.split)
    if not human:
        raise SystemExit(f"no human labels for split '{a.split}' yet -- run "
                         "scripts/verify_labels.py label")
    shared = [i for i in human if i in draft]
    if not shared:
        raise SystemExit("no overlap between the human and draft labels")
    pool = {r["item_id"]: r for r in
            (json.loads(l) for l in open(POOL / f"{a.split}_pool.jsonl") if l.strip())}
    rng = np.random.default_rng(a.seed)
    n = len(shared)
    n_total = len(draft)

    yd = np.array([[draft[i][lab] for lab in LABELS] for i in shared], int)
    yh = np.array([[human[i][lab] for lab in LABELS] for i in shared], int)
    strata = np.array([pool[i]["stratum"] for i in shared])
    borderline = np.array(["BORDERLINE" in str(draft[i].get("note", "")) for i in shared])

    res = {"split": a.split, "n_verified": n, "n_split": n_total,
           "coverage": round(n / n_total, 3), "bootstrap": a.boot, "per_label": {}}

    print(f"\nBLIND LABEL VERIFICATION -- {a.split}")
    print(f"{n} of {n_total} reviews re-labelled by a human without seeing the drafts "
          f"({n / n_total:.0%} of the split)\n")

    print(f"{'label':8s} {'agree':>7s} {'kappa':>7s} {'95% CI':>18s}   "
          f"{'draft+':>7s} {'human+':>7s}   confusion (d/h: 1/1 1/0 0/1 0/0)")
    for k, lab in enumerate(LABELS):
        d, h = yd[:, k], yh[:, k]
        ag = float((d == h).mean())
        kp = kappa(d, h)
        lo, hi = boot_ci(kappa, n, rng, a.boot, d, h)
        c11 = int(((d == 1) & (h == 1)).sum()); c10 = int(((d == 1) & (h == 0)).sum())
        c01 = int(((d == 0) & (h == 1)).sum()); c00 = int(((d == 0) & (h == 0)).sum())
        print(f"{lab:8s} {ag:7.3f} {kp:7.3f} [{lo:+.3f}, {hi:+.3f}]   "
              f"{d.mean():7.3f} {h.mean():7.3f}   {c11:4d} {c10:4d} {c01:4d} {c00:4d}")
        res["per_label"][lab] = {
            "n": n, "pct_agree": round(ag, 4), "kappa": round(kp, 4),
            "kappa_ci95": [round(lo, 4), round(hi, 4)],
            "draft_pos_rate": round(float(d.mean()), 4),
            "human_pos_rate": round(float(h.mean()), 4),
            "confusion": {"draft1_human1": c11, "draft1_human0": c10,
                          "draft0_human1": c01, "draft0_human0": c00},
            "draft_over_calls": c10, "draft_under_calls": c01,
        }

    exact = float((yd == yh).all(axis=1).mean())
    res["exact_match_agreement"] = round(exact, 4)
    print(f"\nboth labels identical on {exact:.1%} of the {n} reviews "
          f"({int(exact * n)}/{n})")

    off_d = np.array([draft[i].get("offtopic", 0) for i in shared], int)
    off_h = np.array([human[i].get("offtopic", 0) for i in shared], int)
    res["offtopic"] = {"draft": int(off_d.sum()), "human": int(off_h.sum()),
                       "both": int((off_d & off_h).sum())}
    print(f"off-topic flags: draft {off_d.sum()}, human {off_h.sum()}, "
          f"agreed {int((off_d & off_h).sum())}")

    # Diagnostic subsets. These are NOT the headline -- borderline items were
    # flagged by the draft pass precisely because they were hard, so their kappa
    # is expected to be lower and must not be mixed into the overall estimate.
    res["subsets"] = {}
    for tag, mask in [("borderline-flagged", borderline), ("not-flagged", ~borderline),
                      ("stratum=random", strata == "random"),
                      ("stratum=seeded", strata != "random")]:
        if mask.sum() < 5:
            continue
        sub = {"n": int(mask.sum())}
        for k, lab in enumerate(LABELS):
            sub[lab] = {"pct_agree": round(float((yd[mask, k] == yh[mask, k]).mean()), 3),
                        "kappa": round(kappa(yd[mask, k], yh[mask, k]), 3)}
        res["subsets"][tag] = sub
    print("\ndiagnostic subsets (not the headline estimate):")
    for tag, sub in res["subsets"].items():
        print(f"  {tag:20s} n={sub['n']:<4} " + "  ".join(
            f"{lab} agree={sub[lab]['pct_agree']:.2f} k={sub[lab]['kappa']:+.2f}"
            for lab in LABELS))

    # ---- would the reported results change? ----
    print(f"\nRE-SCORING THE FROZEN MODELS ON THESE {n} REVIEWS")
    print("same rows, same thresholds, only the ground truth differs\n")
    res_chosen = None
    print(f"{'model':14s} {'macroF1(draft)':>15s} {'macroF1(human)':>15s} "
          f"{'delta':>8s} {'95% CI of delta':>20s}")

    scores = {}
    for name in MODELS:
        thr, sc = load_scores(name)
        missing = [i for i in shared if i not in sc]
        if missing:
            print(f"  ({name}: {len(missing)} of {n} items have no saved score, skipped)")
            continue
        scores[name] = (thr, np.array([sc[i] for i in shared], float))

    per_label_best = json.loads((REPORTS / "per_label_best.json").read_text())
    chosen = per_label_best["chosen"]
    if all(m in scores for m in chosen.values()):
        thr_pl = {lab: scores[chosen[lab]][0][lab] for lab in LABELS}
        s_pl = np.column_stack([scores[chosen[lab]][1][:, k] for k, lab in enumerate(LABELS)])
        scores["per-label"] = (thr_pl, s_pl)
        res_chosen = dict(chosen)

    res["rescoring"] = {}
    for name, (thr, s) in scores.items():
        rd = evaluate(yd, s, thr, strata=strata, name=name)
        rh = evaluate(yh, s, thr, strata=strata, name=name)
        delta = rh["macro_f1"] - rd["macro_f1"]

        def dmacro(idx_d, idx_h, idx_s):
            a_ = evaluate(idx_d, idx_s, thr, name="b")["macro_f1"]
            b_ = evaluate(idx_h, idx_s, thr, name="b")["macro_f1"]
            return b_ - a_

        vals = []
        for _ in range(min(a.boot, 2000)):
            idx = rng.integers(0, n, n)
            vals.append(dmacro(yd[idx], yh[idx], s[idx]))
        lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        print(f"{name:14s} {rd['macro_f1']:15.3f} {rh['macro_f1']:15.3f} "
              f"{delta:+8.3f} {f'[{lo:+.3f}, {hi:+.3f}]':>20s}")
        res["rescoring"][name] = {
            "thresholds": thr,
            "draft_truth": {"macro_f1": round(rd["macro_f1"], 4),
                            "exact_match": round(rd["exact_match_accuracy"], 4),
                            "per_label": {l: {m: round(rd["per_label"][l][m], 4)
                                              for m in ("precision", "recall", "f1")}
                                          for l in LABELS}},
            "human_truth": {"macro_f1": round(rh["macro_f1"], 4),
                            "exact_match": round(rh["exact_match_accuracy"], 4),
                            "per_label": {l: {m: round(rh["per_label"][l][m], 4)
                                              for m in ("precision", "recall", "f1")}
                                          for l in LABELS}},
            "delta_macro_f1": round(delta, 4),
            "delta_ci95": [round(lo, 4), round(hi, 4)],
        }

    ranked_d = sorted(res["rescoring"], key=lambda m: -res["rescoring"][m]["draft_truth"]["macro_f1"])
    ranked_h = sorted(res["rescoring"], key=lambda m: -res["rescoring"][m]["human_truth"]["macro_f1"])
    res["per_label_models"] = res_chosen
    res["ranking_draft_truth"] = ranked_d
    res["ranking_human_truth"] = ranked_h
    res["ranking_stable"] = ranked_d == ranked_h
    print(f"\nmodel ranking under draft labels: {' > '.join(ranked_d)}")
    print(f"model ranking under human labels: {' > '.join(ranked_h)}")
    print("ranking is UNCHANGED" if ranked_d == ranked_h else
          "*** ranking CHANGES -- say so in the report ***")

    OUT.write_text(json.dumps(res, indent=1))
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
