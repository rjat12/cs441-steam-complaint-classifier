"""Blind human re-labelling of an already-drafted split, to validate the draft labels.

Every label in reports/draft_labels.jsonl was produced by an LLM (annotator id
CLAUDE-draft). This tool lets a human re-label the same reviews without seeing
those drafts, so the two passes can be compared as independent annotators and a
kappa reported for the data section.

  queue   -- fix a seeded random order over the split (written once, then reused)
  label   -- blind interactive labelling, resumable, one review at a time
  status  -- progress and running prevalence
  build   -- export to data/annotations/ (guarded: it would change the splits)

Blindness. `queue` and `label` never open the draft store, and the prompt hides
the sampling stratum -- the keyword-seed family a review matched -- which the
draft pass *did* see. The human pass therefore labels under strictly less
information than the drafts did, so the agreement it yields is a lower bound.

Stopping early is fine. The queue is a uniform random permutation of the split,
so any prefix of it is a uniform random sample and the agreement estimate stays
unbiased at whatever point labelling stops.
"""
import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.paths import ANNOTATIONS, POOL, REPORTS  # noqa: E402

ANNOTATOR = "HUMAN-verify"
STORE = REPORTS / "verify_labels.jsonl"
QUEUE = REPORTS / "verify_queue.json"
CODEBOOK = ROOT / "docs" / "annotation_codebook.md"

CHEATSHEET = """
perf = 1  the reviewer says the game ran badly or was technically unstable:
          fps drops, stutter, crashes, freezes, hangs, broken/endless loading,
          VRAM or memory exhaustion, "unplayable" in a technical sense,
          progression-blocking bugs (softlock, quest flag never fires).
perf = 0  performance praised or denied ("not one crash", "runs great"),
          bad only at launch / only for others and fine for them now,
          design complaints (UI, controls, difficulty, price, DRM),
          purely cosmetic bugs that do not stop play.

story = 1 dissatisfaction with the narrative: plot incoherent/predictable/
          unfinished, bad writing or dialogue, flat or wasted characters, a
          rushed or unearned ending, narrative padding, quest *writing*,
          lore and worldbuilding contradictions.
story = 0 story praised or called the good part, plot only summarised, story
          skipped or not cared about, complaints about systems/graphics/price,
          or only generic negativity ("boring", "terrible") naming no
          narrative element. Gameplay repetition is not a story complaint.

Judge only what the reviewer asserts about *this* game. The two labels are
independent: neither, one, or both.
"""

PROMPT = """
  <perf> <story>          e.g.  1 0      0 1      1 1      0 0
  add  off                marks the review off-topic (not about the game)
  anything after that     free-text note, optional
  ?   cheat sheet     ??  full codebook     u  undo last     s  skip     q  quit
"""


def pool(split):
    path = POOL / f"{split}_pool.jsonl"
    if not path.exists():
        raise SystemExit(f"no pool file at {path}")
    return [json.loads(l) for l in open(path) if l.strip()]


def load_store():
    if not STORE.exists():
        return {}
    return {r["item_id"]: r for r in (json.loads(l) for l in open(STORE) if l.strip())}


def save_store(d, order):
    rank = {k: i for i, k in enumerate(order)}
    with open(STORE, "w") as fh:
        for r in sorted(d.values(), key=lambda r: rank.get(r["item_id"], 1 << 30)):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_queue(split):
    if not QUEUE.exists():
        raise SystemExit("no queue yet -- run:  python scripts/verify_labels.py queue")
    q = json.loads(QUEUE.read_text())
    if q["split"] != split:
        raise SystemExit(f"queue was built for split '{q['split']}', not '{split}'")
    return q


def cmd_queue(a):
    if QUEUE.exists() and not a.force:
        q = json.loads(QUEUE.read_text())
        print(f"queue already exists: {len(q['order'])} items, split {q['split']}, "
              f"seed {q['seed']}\nleaving it alone (--force to rebuild, which would "
              "invalidate the random-prefix property of anything already labelled)")
        return
    items = pool(a.split)
    order = [r["item_id"] for r in items]
    random.Random(a.seed).shuffle(order)
    QUEUE.write_text(json.dumps(
        {"split": a.split, "seed": a.seed, "n": len(order), "order": order,
         "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "note": "uniform random permutation; any prefix is a uniform random sample"},
        indent=1))
    print(f"queue: {len(order)} items from {a.split}, seed {a.seed} -> {QUEUE}")


def show(r, pos, total, done):
    body = " ".join((r["review"] or "").split())
    print("\n" + "=" * 78)
    # stratum deliberately omitted: it names the keyword family the review matched
    print(f"[#{pos} of {total} in queue | {done} done, {total - done} left]  "
          f"{r['game']}  |  "
          f"{'recommended' if str(r['voted_up']) == 'True' else 'NOT recommended'}  |  "
          f"{r['n_chars']}ch  |  {int(r['playtime_at_review_min']) // 60}h played")
    print("-" * 78)
    print(body)
    print("=" * 78)


def parse(line):
    """-> (perf, story, offtopic, note) or a command string."""
    t = line.strip()
    if t in ("q", "s", "u", "?", "??", ""):
        return t or "s"
    parts = t.split()
    if len(parts) < 2 or parts[0] not in "01" or parts[1] not in "01":
        return None
    rest = parts[2:]
    off = 0
    if rest and rest[0].lower() in ("off", "offtopic"):
        off, rest = 1, rest[1:]
    return int(parts[0]), int(parts[1]), off, " ".join(rest).strip()


def cmd_label(a):
    q = load_queue(a.split)
    order, by_id = q["order"], {r["item_id"]: r for r in pool(a.split)}
    store = load_store()
    todo = [i for i in order if i not in store]
    if a.limit:
        todo = todo[:a.limit]
    if not todo:
        print(f"nothing left to label ({len(store)} of {len(order)} done)")
        return
    print(f"{len(store)} of {len(order)} labelled; {len(todo)} queued this session.")
    print("Blind pass: the draft labels are never read or shown here.")
    print(PROMPT)
    last = None
    for item_id in todo:
        r = by_id[item_id]
        pos = order.index(item_id) + 1
        show(r, pos, len(order), len(store))
        t0 = time.monotonic()
        while True:
            try:
                ans = parse(input("perf story > "))
            except EOFError:
                print("\n(end of input)")
                save_store(store, order)
                return
            if ans is None:
                print("  need two 0/1 values first, e.g. '1 0'. ? for the cheat sheet.")
                continue
            if ans == "?":
                print(CHEATSHEET)
                continue
            if ans == "??":
                print(CODEBOOK.read_text() if CODEBOOK.exists() else "codebook not found")
                continue
            if ans == "q":
                save_store(store, order)
                print(f"\nstopped. {len(store)} of {len(order)} labelled.")
                return
            if ans == "s":
                print("  skipped (stays unlabelled; it will come back next session)")
                break
            if ans == "u":
                if last and last in store:
                    del store[last]
                    save_store(store, order)
                    print(f"  undid {last}; re-run to see it again")
                    last = None
                else:
                    print("  nothing to undo in this session")
                continue
            perf, story, off, note = ans
            store[item_id] = {
                "item_id": item_id, "perf": perf, "story": story, "offtopic": off,
                "note": note, "split": a.split, "annotator": ANNOTATOR,
                "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "elapsed_s": round(time.monotonic() - t0, 1),
            }
            save_store(store, order)
            last = item_id
            break
    save_store(store, order)
    print(f"\ndone for now. {len(store)} of {len(order)} labelled.")


def cmd_status(a):
    q = load_queue(a.split)
    store = load_store()
    n, total = len(store), len(q["order"])
    print(f"{n} of {total} labelled ({n / total:.0%})")
    if not n:
        return
    labs = list(store.values())
    p = sum(x["perf"] for x in labs)
    s = sum(x["story"] for x in labs)
    print(f"  perf {p} ({p / n:.0%})   story {s} ({s / n:.0%})   "
          f"both {sum(1 for x in labs if x['perf'] and x['story'])}   "
          f"neither {sum(1 for x in labs if not x['perf'] and not x['story'])}   "
          f"off-topic {sum(x['offtopic'] for x in labs)}")
    times = [x["elapsed_s"] for x in labs if x.get("elapsed_s")]
    if times:
        times.sort()
        print(f"  median {times[len(times) // 2]:.0f}s per review; "
              f"{sum(times) / 60:.0f} min spent, "
              f"~{(total - n) * times[len(times) // 2] / 60:.0f} min left at that pace")


def cmd_build(a):
    """Export to data/annotations/ -- GUARDED, see the warning below."""
    if not a.allow_split_change:
        raise SystemExit(
            "refusing to write into data/annotations/.\n\n"
            "src/build_splits.py treats an item two annotators label differently as a\n"
            "disagreement and holds it out of the gold labels until adjudicated.csv\n"
            "resolves it. Dropping this file in and re-running `make splits` would\n"
            "therefore shrink the test set below the 200 rows every reported number in\n"
            "the report was computed on, and the results would no longer reproduce.\n\n"
            "The agreement figures do not need this file: scripts/verify_agreement.py\n"
            "reads reports/verify_labels.jsonl directly. Only pass\n"
            "--allow-split-change if you intend to rebuild the splits and re-run every\n"
            "model, and adjudicate the disagreements first.")
    store = load_store()
    if not store:
        raise SystemExit("no human labels recorded yet")
    items = {r["item_id"]: r for r in pool(a.split)}
    out = ANNOTATIONS / f"annotations_{ANNOTATOR}_{a.split}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["annotator", "item_id", "appid", "game", "stratum", "perf", "story",
                    "unsure", "offtopic", "notes", "labeled_at"])
        for item_id, lab in store.items():
            r = items[item_id]
            w.writerow([ANNOTATOR, item_id, r["appid"], r["game"], r["stratum"],
                        lab["perf"], lab["story"], 0, lab["offtopic"],
                        lab["note"], lab["labeled_at"]])
    print(f"{out}: {len(store)} items")
    print("now run:  python scripts/verify_agreement.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("queue", cmd_queue), ("label", cmd_label),
                     ("status", cmd_status), ("build", cmd_build)):
        q = sub.add_parser(name)
        q.set_defaults(fn=fn)
        q.add_argument("--split", default="test")
        if name == "queue":
            q.add_argument("--seed", type=int, default=441)
            q.add_argument("--force", action="store_true")
        if name == "label":
            q.add_argument("--limit", type=int, default=0,
                           help="stop after this many new labels this session")
        if name == "build":
            q.add_argument("--allow-split-change", action="store_true",
                           help="write into data/annotations/, which changes what "
                                "`make splits` produces -- read the refusal message first")
    a = ap.parse_args()
    a.fn(a)
