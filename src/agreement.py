"""Inter-annotator agreement on the doubly-labelled subset.

Reads every data/annotations/annotations_*.csv, finds items labelled by more
than one annotator, and reports per-label Cohen's kappa + percent agreement.
Disagreements are written to reports/disagreements.csv for adjudication.

Usage:  python -m src.agreement
"""
import glob

import pandas as pd

from .labels import LABELS
from .paths import ANNOTATIONS, REPORTS


def load_annotations():
    files = sorted(glob.glob(str(ANNOTATIONS / "annotations_*.csv")))
    if not files:
        raise SystemExit(f"no annotation files in {ANNOTATIONS} "
                         "(export from annotate/index.html and drop them there)")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        if "annotator" not in df.columns:
            raise SystemExit(f"{f} has no 'annotator' column")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for c in LABELS + ["unsure", "offtopic"]:
        if c in df.columns:
            df[c] = df[c].fillna(0).astype(int)
    # last export per (annotator, item) wins
    return df.drop_duplicates(["annotator", "item_id"], keep="last")


def cohens_kappa(a, b):
    a, b = list(a), list(b)
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa1, pb1 = sum(a) / n, sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def main():
    df = load_annotations()
    annotators = sorted(df["annotator"].unique())
    print(f"annotators: {annotators}")
    print(df.groupby("annotator")["item_id"].count().to_string(), "\n")

    counts = df.groupby("item_id")["annotator"].nunique()
    shared = counts[counts > 1].index
    if len(shared) == 0:
        print("no doubly-labelled items yet -- have a second annotator label the "
              "first N items of the same pool file (the UI's 'limit to first N' box).")
        return

    sub = df[df["item_id"].isin(shared)]
    print(f"doubly-labelled items: {len(shared)}\n")

    rows = []
    for i in range(len(annotators)):
        for j in range(i + 1, len(annotators)):
            a_id, b_id = annotators[i], annotators[j]
            a = sub[sub["annotator"] == a_id].set_index("item_id")
            b = sub[sub["annotator"] == b_id].set_index("item_id")
            common = a.index.intersection(b.index)
            if len(common) == 0:
                continue
            for lab in LABELS:
                ya, yb = a.loc[common, lab], b.loc[common, lab]
                rows.append({
                    "pair": f"{a_id} vs {b_id}", "label": lab, "n": len(common),
                    "pct_agree": round(float((ya.values == yb.values).mean()), 3),
                    "kappa": round(cohens_kappa(ya, yb), 3),
                    "pos_rate_" + a_id: round(float(ya.mean()), 3),
                    "pos_rate_" + b_id: round(float(yb.mean()), 3),
                })
    print(pd.DataFrame(rows).to_string(index=False))

    piv = sub.pivot_table(index="item_id", columns="annotator", values=LABELS + ["unsure"],
                          aggfunc="last")
    bad = []
    for item in piv.index:
        for lab in LABELS:
            vals = piv.loc[item, lab].dropna().unique()
            if len(vals) > 1:
                bad.append({"item_id": item, "label": lab,
                            "values": ",".join(str(int(v)) for v in piv.loc[item, lab].dropna())})
    uns = sub[sub.get("unsure", 0) == 1]["item_id"].unique() if "unsure" in sub else []
    out = REPORTS / "disagreements.csv"
    dis = pd.DataFrame(bad)
    if len(uns):
        dis = pd.concat([dis, pd.DataFrame({"item_id": uns, "label": "unsure", "values": ""})],
                        ignore_index=True)
    dis.to_csv(out, index=False)
    print(f"\n{len(bad)} label disagreements + {len(uns)} unsure flags -> {out}")
    print("Adjudicate them into data/annotations/adjudicated.csv "
          "with columns: item_id,perf,story")


if __name__ == "__main__":
    main()
