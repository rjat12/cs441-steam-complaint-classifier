"""Merge annotations into gold labels and write game-disjoint train/val/test CSVs.

  data/annotations/annotations_*.csv  (+ optional adjudicated.csv)
  data/pool/{train_val,test}_pool.csv
        -> data/splits/{train,val,test}.csv

Rules
  * one annotator on an item      -> that label is gold
  * several annotators, all agree -> gold
  * several annotators, disagree  -> gold only if adjudicated.csv resolves it,
                                     otherwise held out and reported
  * 'unsure' with no adjudication -> held out and reported
  * train / val are split by GAME, never by review

Usage:  python -m src.build_splits [--val-frac 0.2]
"""
import argparse
import itertools

import pandas as pd

from .agreement import load_annotations
from .labels import LABELS
from .paths import ANNOTATIONS, POOL, SPLITS, load_config


def gold_labels():
    df = load_annotations()
    adj_path = ANNOTATIONS / "adjudicated.csv"
    adj = pd.read_csv(adj_path).set_index("item_id") if adj_path.exists() else None

    gold, held = [], []
    for item_id, grp in df.groupby("item_id"):
        row = {"item_id": item_id, "n_annotators": grp["annotator"].nunique(),
               "annotators": "+".join(sorted(grp["annotator"].astype(str).unique()))}
        conflict = any(grp[lab].nunique() > 1 for lab in LABELS)
        unsure = bool(grp.get("unsure", pd.Series([0])).max())
        row["offtopic"] = int(grp["offtopic"].max()) if "offtopic" in grp else 0
        if (conflict or unsure) and adj is not None and item_id in adj.index:
            for lab in LABELS:
                row[lab] = int(adj.loc[item_id, lab])
            row["source"] = "adjudicated"
        elif conflict or unsure:
            held.append({"item_id": item_id,
                         "reason": "disagreement" if conflict else "unsure"})
            continue
        else:
            for lab in LABELS:
                row[lab] = int(grp[lab].iloc[0])
            row["source"] = "single" if row["n_annotators"] == 1 else "consensus"
        gold.append(row)
    return pd.DataFrame(gold), pd.DataFrame(held)


def pool_frame():
    frames = []
    for split in ("train_val", "test"):
        p = POOL / f"{split}_pool.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        raise SystemExit("no pool files -- run src.sample first")
    return pd.concat(frames, ignore_index=True)


def select_val_games(trainval, val_frac, min_games=3, max_games=5):
    """Choose held-out val games by exhaustive search over game subsets.

    A greedy by-volume split put the two largest games in val, which happened to
    be the two most lopsided titles in the corpus (Cities: Skylines II is almost
    pure `perf`, Dragon Age: The Veilguard almost pure `story`). Val then had one
    story-positive game and one perf-positive game, so thresholds tuned on it were
    tuned on two games' idiosyncrasies rather than on the task. Instead, score every
    subset of games on how close it lands to the target size *and* to the corpus
    label prevalence, and require several games so no single title dominates.
    """
    counts = trainval.groupby("game")["item_id"].count()
    games = sorted(counts.index)
    n_all = len(trainval)
    rate_all = {lab: trainval[lab].mean() for lab in LABELS}

    best, best_cost = None, float("inf")
    for r in range(min_games, max_games + 1):
        for combo in itertools.combinations(games, r):
            part = trainval[trainval["game"].isin(combo)]
            n = len(part)
            if not n:
                continue
            cost = 2 * abs(n / n_all - val_frac)
            # relative, so a 7-point miss on the 20%-prevalence label costs as much
            # as a 12-point miss on the 34% one
            cost += sum(abs(part[lab].mean() - rate_all[lab]) / rate_all[lab]
                        for lab in LABELS)
            # keep every label measurable on both sides
            if min(part[lab].sum() for lab in LABELS) < 25:
                continue
            rest = trainval[~trainval["game"].isin(combo)]
            if min(rest[lab].sum() for lab in LABELS) < 100:
                continue
            if cost < best_cost:
                best, best_cost = set(combo), cost
    if best is None:
        raise SystemExit("could not find a val game subset meeting the constraints")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()
    cfg = load_config()

    gold, held = gold_labels()
    pool = pool_frame()
    df = pool.merge(gold, on="item_id", how="inner")

    test_games = {g["name"] for g in cfg["test"]}
    test = df[df["split_pool"] == "test"].copy()
    trainval = df[df["split_pool"] == "train_val"].copy()

    leak = set(trainval["game"]) & test_games
    if leak:
        raise SystemExit(f"game leakage between train/val and test: {sorted(leak)}")

    val_games = select_val_games(trainval, args.val_frac)
    trainval["split"] = ["val" if g in val_games else "train" for g in trainval["game"]]
    test["split"] = "test"

    cols = ["item_id", "appid", "game", "review", "voted_up", "posted_date", "stratum",
            "n_chars"] + LABELS + ["offtopic", "n_annotators", "annotators", "source", "split"]
    out = {}
    for name, part in (("train", trainval[trainval["split"] == "train"]),
                       ("val", trainval[trainval["split"] == "val"]),
                       ("test", test)):
        part = part[cols]
        path = SPLITS / f"{name}.csv"
        part.to_csv(path, index=False)
        out[name] = part
        print(f"{name:6s} n={len(part):<5} games={part['game'].nunique():<3} "
              + "  ".join(f"{lab}={int(part[lab].sum()):<4}({part[lab].mean():.0%})"
                          for lab in LABELS)
              + f"  neither={int(((part[LABELS].sum(axis=1)) == 0).sum())}"
              + f"  both={int(((part[LABELS].sum(axis=1)) == 2).sum())}")

    off = int(df["offtopic"].sum()) if "offtopic" in df else 0
    if off:
        print(f"\n{off} of {len(df)} labelled items ({off / len(df):.1%}) are flagged "
              f"off-topic; they are kept with their labels, the flag is for the write-up")

    if len(held):
        held.to_csv(SPLITS / "held_out_unresolved.csv", index=False)
        print(f"\n{len(held)} items held out unresolved "
              f"-> {SPLITS / 'held_out_unresolved.csv'} (adjudicate to recover them)")

    print(f"\nval games: {sorted(val_games)}")
    for name, part in out.items():
        if len(part) == 0:
            continue
        print(f"\n[{name}] by stratum:")
        print(part.groupby("stratum")[LABELS].agg(["count", "sum"]).to_string())


if __name__ == "__main__":
    main()
