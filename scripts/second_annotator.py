"""Blind labelling pass by a second LLM annotator, independent of the drafts.

The 1,700 draft labels all came from one annotator (`CLAUDE-draft`), so no
inter-annotator agreement could be reported. This runs a genuinely separate
annotator over the same test set: a different model, reading the same codebook,
with no access to the drafts.

  export  -- write review text batches for the annotator (no labels, no stratum)
  add     -- ingest returned labels, validating against the batch manifest
  status  -- coverage and prevalence
  build   -- export to data/annotations/ (guarded: it would change the splits)

What this is and is not. It measures whether two independent labellers converge
on the codebook, which bounds how much of the label set is arbitrary. It is NOT
human verification: both annotators are LLMs and may share a failure mode, so
the §2b caveat about the model and the labeller failing together still stands.

Blindness is structural, not promised. `export` writes item id, game, whether
the review was recommended, and the review text -- nothing else. The sampling
stratum is withheld (it names the keyword family the review matched, which the
draft pass did see) and so is every draft label. The annotator is run on the
batch files alone.
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.paths import ANNOTATIONS, POOL, REPORTS  # noqa: E402

ANNOTATOR = "SONNET-blind"
STORE = REPORTS / "second_labels.jsonl"


def pool(split):
    path = POOL / f"{split}_pool.jsonl"
    if not path.exists():
        raise SystemExit(f"no pool file at {path}")
    return [json.loads(l) for l in open(path) if l.strip()]


def load_store():
    if not STORE.exists():
        return {}
    return {r["item_id"]: r for r in (json.loads(l) for l in open(STORE) if l.strip())}


def save_store(d):
    with open(STORE, "w") as fh:
        for r in d.values():
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def cmd_export(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    items = pool(a.split)
    batches, manifest = [], {}
    for n in range(0, len(items), a.batch):
        batches.append(items[n:n + a.batch])
    for bi, batch in enumerate(batches, 1):
        path = out / f"batch_{bi:02d}.txt"
        with open(path, "w") as fh:
            fh.write(f"# {len(batch)} Steam reviews to label. One block per review.\n")
            fh.write("# Fields given: item id, game, whether the reviewer recommended "
                     "the game, review text.\n\n")
            for r in batch:
                body = " ".join((r["review"] or "").split())
                fh.write(f"### {r['item_id']}\n")
                fh.write(f"game: {r['game']}\n")
                fh.write(f"recommended: {'yes' if str(r['voted_up']) == 'True' else 'no'}\n")
                fh.write(f"review: {body}\n\n")
        manifest[f"batch_{bi:02d}"] = [r["item_id"] for r in batch]
        print(f"{path}  {len(batch)} reviews")
    (out / "manifest.json").write_text(json.dumps(
        {"split": a.split, "annotator": ANNOTATOR, "batches": manifest,
         "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=1))
    print(f"{out / 'manifest.json'}  {len(items)} reviews in {len(batches)} batches")


def cmd_add(a):
    """Ingest 'item_id perf story [off] [note]' lines; validate against the manifest."""
    out = Path(a.out).resolve()
    manifest = json.loads((out / "manifest.json").read_text())
    expected = {i for ids in manifest["batches"].values() for i in ids}
    store = load_store()
    seen, bad = {}, []
    for path in sorted(out.glob(a.glob)):
        for ln in path.read_text().splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split(None, 4)
            if len(parts) < 3 or parts[1] not in ("0", "1") or parts[2] not in ("0", "1"):
                bad.append((path.name, ln[:70]))
                continue
            item = parts[0].lstrip("#").strip()
            if item not in expected:
                bad.append((path.name, f"unknown item_id {item}"))
                continue
            rest = parts[3:]
            off = 0
            if rest and rest[0].lower() in ("off", "offtopic"):
                off, rest = 1, rest[1:]
            seen[item] = {
                "item_id": item, "perf": int(parts[1]), "story": int(parts[2]),
                "offtopic": off, "note": (rest[0] if rest else "").strip(),
                "split": manifest["split"], "annotator": ANNOTATOR,
                "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source_file": path.name,
            }
    store.update(seen)
    save_store(store)
    missing = sorted(expected - set(store))
    print(f"ingested {len(seen)}; store holds {len(store)} of {len(expected)}")
    if bad:
        print(f"{len(bad)} unparsable or unknown lines:")
        for f, ln in bad[:10]:
            print(f"  {f}: {ln}")
    if missing:
        print(f"{len(missing)} items still unlabelled:")
        print("  " + " ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""))
    else:
        print("every item in the manifest is labelled")


def cmd_status(a):
    store = load_store()
    items = [r for r in pool(a.split) if r["item_id"] in store]
    n = len(items)
    if not n:
        print("no labels recorded yet")
        return
    labs = [store[r["item_id"]] for r in items]
    p = sum(x["perf"] for x in labs)
    s = sum(x["story"] for x in labs)
    print(f"{n} of {len(pool(a.split))} labelled by {ANNOTATOR}")
    print(f"  perf {p} ({p / n:.0%})   story {s} ({s / n:.0%})   "
          f"both {sum(1 for x in labs if x['perf'] and x['story'])}   "
          f"neither {sum(1 for x in labs if not x['perf'] and not x['story'])}   "
          f"off-topic {sum(x['offtopic'] for x in labs)}")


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
            "reads reports/second_labels.jsonl directly. Only pass\n"
            "--allow-split-change if you intend to rebuild the splits and re-run every\n"
            "model, and adjudicate the disagreements first.")
    store = load_store()
    if not store:
        raise SystemExit("no labels recorded yet")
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("export", cmd_export), ("add", cmd_add),
                     ("status", cmd_status), ("build", cmd_build)):
        q = sub.add_parser(name)
        q.set_defaults(fn=fn)
        q.add_argument("--split", default="test")
        if name in ("export", "add"):
            q.add_argument("--out", required=True, help="batch directory")
        if name == "export":
            q.add_argument("--batch", type=int, default=40)
        if name == "add":
            q.add_argument("--glob", default="out_*.txt")
        if name == "build":
            q.add_argument("--allow-split-change", action="store_true",
                           help="write into data/annotations/, which changes what "
                                "`make splits` produces -- read the refusal message first")
    a = ap.parse_args()
    a.fn(a)
