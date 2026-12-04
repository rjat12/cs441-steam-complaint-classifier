"""Helpers for producing and recording the LLM draft labels.

  print  -- emit a batch of pool items for labelling
  add    -- record labels for a batch (idempotent; re-running a batch overwrites it)
  build  -- turn the recorded labels into an annotator CSV the UI/pipeline can read
  stats  -- distribution check

The draft file is data/annotations/annotations_CLAUDE-draft_<split>.csv, with
annotator id CLAUDE-draft, so the provenance is visible in every downstream
artefact (build_splits copies the annotator ids into each split row).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.paths import ANNOTATIONS, POOL  # noqa: E402

STORE = ROOT / "reports" / "draft_labels.jsonl"
CAP = 100000  # read reviews in full; truncation was hiding late criticism


def pool(split):
    return [json.loads(l) for l in open(POOL / f"{split}_pool.jsonl") if l.strip()]


def load_store():
    if not STORE.exists():
        return {}
    return {r["item_id"]: r for r in (json.loads(l) for l in open(STORE) if l.strip())}


def save_store(d):
    with open(STORE, "w") as fh:
        for r in d.values():
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def cmd_print(a):
    items = pool(a.split)[a.start:a.start + a.count]
    done = load_store()
    for n, r in enumerate(items, a.start + 1):
        if r["item_id"] in done and not a.redo:
            continue
        body = " ".join((r["review"] or "").split())
        trunc = ""
        if len(body) > CAP:
            body, trunc = body[:CAP], f"  …[{r['n_chars']}ch total, truncated]"
        print(f"#{n} {r['item_id']} | {r['game']} | "
              f"{'REC' if r['voted_up'] else 'NOT-REC'} | {r['stratum']}")
        print(f"   {body}{trunc}\n")
    print(f"-- batch {a.start}..{a.start + len(items)} of {len(pool(a.split))} ({a.split})")


def cmd_add(a):
    """stdin: one 'item_id perf story [offtopic] [note]' per line, or JSON list."""
    d = load_store()
    raw = sys.stdin.read().strip()
    rows = json.loads(raw) if raw.startswith("[") else [
        dict(zip(("item_id", "perf", "story", "offtopic", "note"),
                 (ln.split(None, 4) + ["0", ""])[:5]))
        for ln in raw.splitlines() if ln.strip() and not ln.startswith("#")
    ]
    for r in rows:
        d[r["item_id"]] = {"item_id": r["item_id"], "perf": int(r["perf"]),
                           "story": int(r["story"]), "offtopic": int(r.get("offtopic", 0) or 0),
                           "note": (r.get("note") or "").strip(), "split": a.split}
    save_store(d)
    print(f"recorded {len(rows)}; store now holds {len(d)}")


def cmd_build(a):
    d = load_store()
    for split in ("train_val", "test"):
        items = pool(split)
        have = [r for r in items if r["item_id"] in d]
        if not have:
            continue
        out = ANNOTATIONS / f"annotations_CLAUDE-draft_{split}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["annotator", "item_id", "appid", "game", "stratum", "perf", "story",
                        "unsure", "offtopic", "notes", "labeled_at"])
            for r in have:
                lab = d[r["item_id"]]
                w.writerow(["CLAUDE-draft", r["item_id"], r["appid"], r["game"], r["stratum"],
                            lab["perf"], lab["story"], 0, lab["offtopic"],
                            lab["note"], "2026-12-02T00:00:00Z"])
        print(f"{out.name}: {len(have)} of {len(items)} items")


def cmd_stats(a):
    d = load_store()
    for split in ("train_val", "test"):
        items = [r for r in pool(split) if r["item_id"] in d]
        if not items:
            continue
        labs = [d[r["item_id"]] for r in items]
        n = len(labs)
        p = sum(x["perf"] for x in labs)
        s = sum(x["story"] for x in labs)
        both = sum(1 for x in labs if x["perf"] and x["story"])
        off = sum(x["offtopic"] for x in labs)
        print(f"\n[{split}] {n} labelled  perf {p} ({p/n:.0%})  story {s} ({s/n:.0%})  "
              f"both {both}  neither {sum(1 for x in labs if not x['perf'] and not x['story'])}  "
              f"off-topic {off}")
        by = {}
        for r, x in zip(items, labs):
            k = r["stratum"]
            b = by.setdefault(k, [0, 0, 0])
            b[0] += 1; b[1] += x["perf"]; b[2] += x["story"]
        for k, (c, pp, ss) in sorted(by.items()):
            print(f"   {k:11s} n={c:<5} perf={pp:<4}({pp/c:.0%})  story={ss:<4}({ss/c:.0%})")
        g = {}
        for r, x in zip(items, labs):
            b = g.setdefault(r["game"], [0, 0, 0])
            b[0] += 1; b[1] += x["perf"]; b[2] += x["story"]
        print("   per game:")
        for k, (c, pp, ss) in sorted(g.items()):
            print(f"     {k[:30]:32s} n={c:<4} perf={pp:<4} story={ss}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("print", cmd_print), ("add", cmd_add), ("build", cmd_build),
                     ("stats", cmd_stats)):
        q = sub.add_parser(name)
        q.set_defaults(fn=fn)
        q.add_argument("--split", default="train_val")
        if name == "print":
            q.add_argument("--start", type=int, default=0)
            q.add_argument("--count", type=int, default=100)
            q.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    a.fn(a)
