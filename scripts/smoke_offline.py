"""Offline end-to-end smoke test: synthesises a fake review corpus, then runs
sample -> annotate (simulated) -> agreement -> build_splits -> baseline.

Proves the pipeline wiring without touching the network or data/. Everything
lands in a throwaway directory. The numbers it prints are meaningless as
results -- the data is synthetic.

Usage:  python scripts/smoke_offline.py /tmp/smoke
"""
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

PERF = [
    "the frame rate tanks to 20 fps the moment combat starts",
    "it stutters constantly even on a 4080, shader compilation is broken",
    "crashed to desktop four times in one evening",
    "load times are close to two minutes on an nvme drive",
    "completely unoptimised, turns into a slideshow in the city",
    "freezes for half a second every time it streams in a new area",
    "memory leak means I have to restart it every ninety minutes",
]
NOT_PERF = [
    "runs perfectly smooth at 144 fps on my old 1070",
    "I have not had a single crash in sixty hours",
    "performance was rough at launch but the patches fixed it for me",
    "zero stutter, zero frame drops, they clearly optimised this well",
]
STORY = [
    "the plot falls apart completely in the third act",
    "the dialogue is painful and no character has a believable motivation",
    "the ending is rushed and undoes everything the game built up",
    "writing feels like a first draft, the villain has no arc at all",
    "pacing is a mess, forty hours of filler quests with no narrative payoff",
    "they retconned the lore and the protagonist is unbearable",
]
NOT_STORY = [
    "the story is genuinely the best thing about it, the ending wrecked me",
    "fantastic writing and the side characters are better than the mains",
    "narrative pacing is tight and the dialogue is sharp throughout",
]
FILLER = [
    "put about eighty hours in so far.",
    "bought it on sale and do not regret it.",
    "the art direction is lovely.",
    "combat feels weighty once you get used to it.",
    "controller support works fine.",
    "the soundtrack is excellent.",
    "worth it at a discount, maybe not at full price.",
    "the map is enormous and there is plenty to do.",
]


def make_review(rng, perf, story):
    parts = [rng.choice(FILLER)]
    parts.append(rng.choice(PERF) if perf else rng.choice(NOT_PERF))
    parts.append(rng.choice(STORY) if story else rng.choice(NOT_STORY))
    parts.append(rng.choice(FILLER))
    rng.shuffle(parts)
    body = " ".join(parts)
    while len(body) < 140:
        body += " " + rng.choice(FILLER)
    return body


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/cs441_smoke").resolve()
    for sub in ("raw", "pool", "annotations", "splits"):
        (out / "data" / sub).mkdir(parents=True, exist_ok=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(parents=True, exist_ok=True)

    import yaml
    cfg = yaml.safe_load((HERE / "config" / "games.yaml").read_text())
    cfg["pools"] = {"train_val": {"random": 220, "perf_seed": 90, "story_seed": 90},
                    "test": {"random": 60, "perf_seed": 30, "story_seed": 30},
                    "seed": 441}
    cfg_path = out / "games.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))

    rng = random.Random(441)
    truth = {}
    per_game = 90
    for split in ("train_val", "test"):
        for g in cfg[split]:
            appid, name = g["appid"], g["name"]
            with open(out / "data" / "raw" / f"{appid}.jsonl", "w") as fh:
                for i in range(per_game):
                    perf = rng.random() < 0.40
                    story = rng.random() < 0.28
                    recid = f"{appid}{i:05d}"
                    item = hashlib.sha1(f"{appid}:{recid}".encode()).hexdigest()[:12]
                    truth[item] = (int(perf), int(story))
                    fh.write(json.dumps({
                        "recommendationid": recid, "language": "english",
                        "voted_up": rng.random() < 0.5, "votes_up": rng.randint(0, 40),
                        "votes_funny": 0, "weighted_vote_score": "0.5", "comment_count": 0,
                        "steam_purchase": True, "received_for_free": False,
                        "written_during_early_access": False,
                        "timestamp_created": 1760000000 + i * 3600,
                        "timestamp_updated": 1760000000 + i * 3600,
                        "appid": appid, "game": name,
                        "review": make_review(rng, perf, story),
                        "playtime_forever_min": rng.randint(60, 9000),
                        "playtime_at_review_min": rng.randint(60, 9000),
                        "num_reviews_by_author": rng.randint(1, 30),
                    }) + "\n")

    env = dict(os.environ, CS441_DATA=str(out / "data"), CS441_CONFIG=str(cfg_path),
               PYTHONPATH=str(HERE))
    py = str(HERE / ".venv" / "bin" / "python")

    def run(*cmd):
        print(f"\n$ {' '.join(cmd[1:])}")
        r = subprocess.run(cmd, env=env, cwd=HERE, capture_output=True, text=True)
        sys.stdout.write(r.stdout[-3000:])
        if r.returncode != 0:
            sys.stdout.write(r.stderr[-3000:])
            raise SystemExit(f"FAILED: {' '.join(cmd[1:])}")

    run(py, "-m", "src.sample", "--split", "train_val")
    run(py, "-m", "src.sample", "--split", "test")

    # simulate two annotators; A2 disagrees on ~7% of items (and is unsure on 2%)
    import csv
    for split in ("train_val", "test"):
        with open(out / "data" / "pool" / f"{split}_pool.csv") as fh:
            rows = list(csv.DictReader(fh))
        for ann, noise in (("A1", 0.0), ("A2", 0.07)):
            limit = len(rows) if ann == "A1" else min(200, len(rows))
            path = out / "data" / "annotations" / f"annotations_{ann}_{split}.csv"
            with open(path, "w", newline="") as fh:
                w = csv.writer(fh)
                head = ["annotator", "item_id", "appid", "game", "stratum",
                        "perf", "story", "unsure", "notes", "labeled_at"]
                if ann == "A1":           # new schema
                    head.insert(8, "offtopic")
                w.writerow(head)
                for r in rows[:limit]:
                    p, s = truth[r["item_id"]]
                    if rng.random() < noise:
                        if rng.random() < 0.5:
                            p = 1 - p
                        else:
                            s = 1 - s
                    uns = 1 if (ann == "A2" and rng.random() < 0.02) else 0
                    vals = [ann, r["item_id"], r["appid"], r["game"], r["stratum"],
                            p, s, uns, "", "2026-11-30T00:00:00Z"]
                    if ann == "A1":
                        vals.insert(8, 1 if rng.random() < 0.03 else 0)
                    w.writerow(vals)
            print(f"  simulated {limit} labels for {ann} on {split}")

    run(py, "-m", "src.agreement")
    run(py, "-m", "src.build_splits")
    run(py, "-m", "src.baseline_tfidf")
    print(f"\nSMOKE TEST PASSED -- artefacts in {out}")
    print("(synthetic data: the metric values above are not results)")


if __name__ == "__main__":
    main()
