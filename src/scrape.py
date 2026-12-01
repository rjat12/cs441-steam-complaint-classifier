"""Pull raw English reviews for every configured game into data/raw/<appid>.jsonl

Usage:
    python -m src.scrape                 # all games
    python -m src.scrape --split test
    python -m src.scrape --appid 1091500 --max 300
"""
import argparse
import json

from .paths import RAW, load_config
from .steam_api import fetch_reviews

KEEP = (
    "recommendationid", "language", "voted_up", "votes_up", "votes_funny",
    "weighted_vote_score", "comment_count", "steam_purchase",
    "received_for_free", "written_during_early_access",
    "timestamp_created", "timestamp_updated",
)


def flatten(rev, appid, game):
    out = {k: rev.get(k) for k in KEEP}
    out["appid"] = appid
    out["game"] = game
    out["review"] = (rev.get("review") or "").strip()
    author = rev.get("author") or {}
    out["playtime_forever_min"] = author.get("playtime_forever")
    out["playtime_at_review_min"] = author.get("playtime_at_review")
    out["num_reviews_by_author"] = author.get("num_reviews")
    return out


def scrape_game(appid, game, sc, max_reviews, append=False):
    path = RAW / f"{appid}.jsonl"
    existing = set()
    if append and path.exists():
        with open(path) as fh:
            for line in fh:
                try:
                    existing.add(json.loads(line)["recommendationid"])
                except Exception:
                    pass
    mode = "a" if (append and path.exists()) else "w"
    n = 0
    with open(path, mode) as fh:
        for rev in fetch_reviews(
            appid,
            language=sc["language"],
            review_type=sc["review_type"],
            filter_=sc["filter"],
            max_reviews=max_reviews,
        ):
            if rev.get("recommendationid") in existing:
                continue
            fh.write(json.dumps(flatten(rev, appid, game), ensure_ascii=False) + "\n")
            n += 1
    return n, path


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train_val", "test", "all"], default="all")
    ap.add_argument("--appid", type=int)
    ap.add_argument("--max", type=int, default=cfg["scrape"]["per_game"])
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    games = []
    for split in (["train_val", "test"] if args.split == "all" else [args.split]):
        for g in cfg[split]:
            games.append((g["appid"], g["name"], split))
    if args.appid:
        games = [g for g in games if g[0] == args.appid]
        if not games:
            games = [(args.appid, f"appid-{args.appid}", "adhoc")]

    total = 0
    for appid, name, split in games:
        n, path = scrape_game(appid, name, cfg["scrape"], args.max, append=args.append)
        total += n
        print(f"{split:10s} {appid:<9} {name[:34]:<36} {n:>5} reviews -> {path.name}")
    print(f"\n{total} reviews written to {RAW}")


if __name__ == "__main__":
    main()
