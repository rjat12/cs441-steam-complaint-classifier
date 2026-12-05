# Data provenance and labelling disclosure

This file exists so the write-up can state exactly where the labels came from. The
proposal said the dataset would be **manually annotated**. It was not: every label in
`data/splits/` was drafted by an LLM (Claude) reading the review text, under a codebook
written for this project, and is pending human review. That is a material departure
from the graded proposal and it is reported here rather than buried.

## What was actually done

| | |
|---|---|
| Reviews scraped | 28,500 English Steam reviews, 19 games, Steam's public `ajaxappreviews` endpoint with `filter_offtopic_activity=1` |
| Sampled for annotation | 1,500 train/val (12 games) + 200 test (7 disjoint games) |
| Labels | 1,700 items, 2 binary labels each, drafted in one pass by Claude |
| Annotator id in the data | `CLAUDE-draft` (column `annotators` in every split row) |
| Independent *human* second annotator | **none** |
| Independent second annotator (LLM, test set only) | `SONNET-blind`, 200 reviews |
| Items flagged `BORDERLINE` by the drafter | 51 (40 train/val, 11 test) |
| Cohen's kappa, drafts vs `SONNET-blind` | 0.964 (`perf`), 0.976 (`story`); 195/200 identical |
| Caveat on that kappa | both annotators are Claude models — not human verification |
| Items flagged `off-topic` | 6 of 1,700 (0.4%), kept with their labels |
| Free-text note recorded | 1,525 of 1,700 items |

Label counts: train `perf` 395 / `story` 234 of 1,157; val 110 / 67 of 343;
test 61 / 57 of 200.

## Why this matters for the reported numbers

1. **Human agreement cannot be reported as planned.** The proposal and the TA's feedback
   both asked for two people labelling a shared subset with kappa reported. One LLM
   drafter produced all 1,700 labels. A second *model* annotator (`SONNET-blind`) was
   later run blind over the 200-review test set and agrees with the drafts at kappa
   0.964 / 0.976, but both annotators are Claude models, so that figure does not stand
   in for human agreement — see `docs/label_verification.md`. No human has re-labelled
   any of it. The train/val labels have no second pass at all.
2. **Model and labeller share a failure mode.** The labels encode one reader's
   interpretation of the codebook. A transformer that reads text the same way can agree
   with the labels for the same wrong reason, which inflates measured accuracy relative
   to a human-labelled gold set. The honest reading of the test numbers is "agreement
   with a drafted label set", not "accuracy against ground truth".
3. **The hard cases are the ones the labels are least trustworthy on.** The 49
   `BORDERLINE` items are exactly the reviews where the codebook could be read either
   way (sarcastic hardware complaints, "too much story" vs story pacing, a launcher
   failing vs an account being locked out). They are flagged, not resolved, and they are
   the first thing a human reviewer should look at.

## How to repair it

The annotation tool pre-fills the drafted label and records whether the human changed
it, so a review pass produces a diff rather than a fresh set of labels:

1. Open `annotate/index.html`, which loads the draft CSV and shows each drafted label
   with its note.
2. Correct what is wrong. The export carries `draft_perf`, `draft_story` and a
   `changed` flag alongside the final labels.
3. Save as `data/annotations/annotations_<your-id>_<split>.csv`.
4. `python -m src.build_splits` then treats the two files as two annotators: items where
   they agree become gold, items where they disagree are held out until listed in
   `data/annotations/adjudicated.csv`, and `held_out_unresolved.csv` reports anything
   left over. Nothing is silently dropped.
5. `python -m src.agreement` reports kappa per label — but note that kappa between a
   drafted set and its own review is **not** inter-annotator agreement, because the
   reviewer saw the draft. To get a real figure, one annotator must label a subset from
   scratch with the drafts hidden.

## Codebook

`docs/annotation_codebook.md` (199 lines) was not fixed in advance. It started from the
pilot in `docs/codebook_pilot.md` (30 items) and gained a rule each time the corpus
forced a decision the existing rules did not cover — hedged negatives, a bare "it's
buggy", voice acting as delivery rather than writing, quests by content not form, "too
much story" vs the story's own pacing, NPCs stupid vs NPCs broken, a launcher failing vs
an account locked out, "too short" vs "A to B to C", and demanding hardware vs badly
running. Each rule names roughly how many reviews turned on it. Because the rules
arrived mid-pass, items labelled before a rule existed were not systematically
re-labelled; the codebook records where each split was applied from.

## Keyword seeds are a sampling device, not a label source

Two thirds of each pool was drawn by keyword seed (`perf_seed`, `story_seed`) so that
both labels have enough positives to pin precision down; the rest is a `random` stratum
that carries the honest prevalence. The seeds never became features and never became
labels. The draft pass is the evidence: 28% of `perf_seed` items are not `perf`
complaints and 61% of `story_seed` items are not `story` complaints. Every metric is
therefore reported twice — over the whole split, and over the `random` stratum alone.

## Splits

Train and val are **game-disjoint**, and test comes from 7 games that appear in neither.
This is not a formality: in the drafted labels, 88 of 143 Dragon Age: The Veilguard
reviews carry `story` against 1 of 137 for Cities: Skylines II, and 73 of those 137
Cities reviews carry `perf` against 8 of 74 for ELDEN RING. A random row split would let
a model score well by recognising the game.

Val games are chosen by `select_val_games` in `src/build_splits.py`, which searches game
subsets for one that is close to 20% of the rows *and* close to corpus label prevalence,
with at least three games so no single title dominates. It picked Cyberpunk 2077, ELDEN
RING and Starfield (343 rows, `perf` 32% / `story` 20% against the corpus 34% / 20%).
The earlier greedy by-volume rule put the two largest games in val, which happened to be
the two most lopsided titles, and thresholds tuned there did not transfer.

## Thresholds

Operating thresholds are tuned under the proposal's precision >= 0.80 floor, but on
out-of-fold predictions over train+val with folds grouped by game, not on the 343-row
val split. With 67 `story` positives in val, the precision >= 0.80 region of that PR
curve rests on about six reviews; tuning there picked 0.94 and cost almost all recall
(test `story` F1 0.24). Tuning on ~1,500 OOF rows picked 0.74 and holds up on test
(`story` F1 0.50). Test is scored once, with the thresholds frozen.
