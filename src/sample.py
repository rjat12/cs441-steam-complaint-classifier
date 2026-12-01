"""Turn raw reviews into annotation pools.

Pipeline per split:
  load raw jsonl for that split's games
    -> length + language filter
    -> exact dedupe -> near-dup dedupe (within and across games)
    -> assign sampling stratum (random / perf_seed / story_seed)
    -> stratified sample, balanced across games and across voted_up
    -> write data/pool/<split>_pool.csv  (+ .jsonl for the annotation UI)

Usage:
    python -m src.sample --split train_val
    python -m src.sample --split test
"""
import argparse
import hashlib
import json

import pandas as pd

from .dedupe import exact_key, find_near_duplicates
from .labels import seed_hits
from .paths import POOL, RAW, load_config


def load_split(cfg, split):
    rows = []
    for g in cfg[split]:
        path = RAW / f"{g['appid']}.jsonl"
        if not path.exists():
            print(f"  ! no raw file for {g['name']} ({g['appid']}) -- run src.scrape first")
            continue
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return pd.DataFrame(rows)


def item_id(row):
    return hashlib.sha1(f"{row['appid']}:{row['recommendationid']}".encode()).hexdigest()[:12]


def build(split, cfg):
    sc, pc = cfg["scrape"], cfg["pools"][split]
    seed = cfg["pools"]["seed"]

    df = load_split(cfg, split)
    if df.empty:
        raise SystemExit(f"no raw reviews for split {split}")
    start = len(df)

    df = df[df["language"] == sc["language"]]
    df["review"] = df["review"].fillna("").str.strip()
    df["n_chars"] = df["review"].str.len()
    df = df[(df["n_chars"] >= sc["min_chars"]) & (df["n_chars"] <= sc["max_chars"])]
    after_len = len(df)

    df["_exact"] = df["review"].map(exact_key)
    df = df.drop_duplicates("_exact")
    after_exact = len(df)

    df = df.reset_index(drop=True)
    drop = find_near_duplicates(df["review"].tolist(), threshold=0.7, seed=seed)
    df = df.drop(index=sorted(drop)).reset_index(drop=True)
    after_near = len(df)

    hits = df["review"].map(seed_hits)
    df["seed_perf"] = [h["perf"] for h in hits]
    df["seed_story"] = [h["story"] for h in hits]
    df["item_id"] = df.apply(item_id, axis=1)

    # Stratified draw. story_seed is taken first because it is the scarcest
    # stratum; perf_seed next; the remainder fills the unbiased random stratum.
    rng_state = seed
    taken, frames = set(), []

    def draw(mask, n, stratum):
        nonlocal rng_state
        cand = df[mask & ~df["item_id"].isin(taken)]
        if cand.empty or n <= 0:
            return
        # balance across games, then across recommended / not-recommended
        per = []
        groups = list(cand.groupby(["game", "voted_up"]))
        if not groups:
            return
        quota = max(1, n // len(groups))
        for _, grp in groups:
            per.append(grp.sample(min(len(grp), quota), random_state=rng_state))
        picked = pd.concat(per)
        if len(picked) > n:
            picked = picked.sample(n, random_state=rng_state)
        elif len(picked) < n:
            rest = cand[~cand["item_id"].isin(set(picked["item_id"]) | taken)]
            if not rest.empty:
                picked = pd.concat(
                    [picked, rest.sample(min(len(rest), n - len(picked)), random_state=rng_state)]
                )
        picked = picked.copy()
        picked["stratum"] = stratum
        taken.update(picked["item_id"])
        frames.append(picked)
        rng_state += 1

    draw(df["seed_story"], pc.get("story_seed", 0), "story_seed")
    draw(df["seed_perf"], pc.get("perf_seed", 0), "perf_seed")
    draw(pd.Series(True, index=df.index), pc.get("random", 0), "random")

    pool = pd.concat(frames).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    pool["split_pool"] = split
    pool["posted_date"] = pd.to_datetime(pool["timestamp_created"], unit="s", utc=True).dt.date

    cols = [
        "item_id", "appid", "game", "review", "voted_up", "posted_date",
        "playtime_at_review_min", "n_chars", "stratum", "seed_perf", "seed_story",
        "split_pool", "recommendationid",
    ]
    pool = pool[cols]

    csv_path = POOL / f"{split}_pool.csv"
    jsonl_path = POOL / f"{split}_pool.jsonl"
    pool.to_csv(csv_path, index=False)
    with open(jsonl_path, "w") as fh:
        for rec in pool.to_dict("records"):
            rec["posted_date"] = str(rec["posted_date"])
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n[{split}] {start} raw -> {after_len} length-ok -> {after_exact} exact-dedup "
          f"-> {after_near} near-dedup -> {len(pool)} sampled")
    print(pool["stratum"].value_counts().to_string())
    print("\nper game:")
    print(pool.groupby("game")["item_id"].count().to_string())
    print(f"\nrecommended split: {pool['voted_up'].value_counts(normalize=True).round(3).to_dict()}")
    print(f"\nwrote {csv_path}\n      {jsonl_path}")
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train_val", "test"], required=True)
    args = ap.parse_args()
    build(args.split, load_config())


if __name__ == "__main__":
    main()
