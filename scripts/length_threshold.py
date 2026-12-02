"""How much signal does the min_chars filter throw away?

config/games.yaml drops reviews under `scrape.min_chars`. Set it too high and the
corpus loses exactly the terse complaints the app would meet in production
("unoptimised garbage, crashes constantly"); set it too low and annotators burn
time on "good game". This prints, per length bucket, how many reviews there are
and what share touch the perf/story seed vocabulary, so the threshold is a
documented choice rather than a guess.

Usage:  python scripts/length_threshold.py
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.labels import seed_hits
from src.paths import RAW

BUCKETS = [(0, 40), (40, 60), (60, 90), (90, 120), (120, 200), (200, 400),
           (400, 1000), (1000, 10 ** 9)]


def main():
    files = sorted(glob.glob(str(RAW / "*.jsonl")))
    if not files:
        raise SystemExit(f"no raw files in {RAW}")
    rows = []
    for f in files:
        with open(f) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    rows.append((len((r.get("review") or "")), r.get("review") or ""))
    print(f"{len(rows)} reviews across {len(files)} games\n")
    print(f"{'chars':>14} {'n':>7} {'share':>7} {'perf seed':>10} {'story seed':>11} "
          f"{'either':>8}")
    total = len(rows)
    cum_kept = total
    for lo, hi in BUCKETS:
        sub = [t for n, t in rows if lo <= n < hi]
        if not sub:
            continue
        h = [seed_hits(t) for t in sub]
        p = sum(x["perf"] for x in h) / len(sub)
        s = sum(x["story"] for x in h) / len(sub)
        e = sum(x["perf"] or x["story"] for x in h) / len(sub)
        label = f"{lo}-{hi if hi < 10**9 else '+'}"
        print(f"{label:>14} {len(sub):>7} {len(sub)/total:>6.1%} {p:>9.1%} {s:>10.1%} {e:>7.1%}")

    print("\ncorpus retained at each candidate threshold:")
    for thr in (0, 40, 60, 90, 120, 200):
        kept = [t for n, t in rows if n >= thr]
        h = [seed_hits(t) for t in kept]
        e = sum(x["perf"] or x["story"] for x in h) / max(len(kept), 1)
        print(f"  min_chars={thr:<4} keeps {len(kept):>6} ({len(kept)/total:>5.1%}), "
              f"{e:.1%} touch a seed")

    print("\nshortest reviews that touch a perf seed (the ones a high threshold loses):")
    short = sorted((n, t) for n, t in rows if seed_hits(t)["perf"] and n < 120)[:8]
    for n, t in short:
        print(f"  {n:>4}ch: {t[:100]!r}")


if __name__ == "__main__":
    main()
