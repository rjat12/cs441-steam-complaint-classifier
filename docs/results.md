# Results

All models are scored by `src/evaluate.py`. Hyperparameters, epoch count and both
thresholds come from grouped-by-game out-of-fold predictions over train+val; the 200-row
test split (7 games held out of training entirely) was scored once with those frozen.
Labels are LLM-drafted and pending human review — see `docs/data_provenance.md`.

## Test set (n=200)

> **Read §4.2 of `docs/report.md` before quoting any gap below.** Paired McNemar tests
> and 10,000-draw bootstrap intervals (`scripts/significance.py`) show that most of the
> differences in this table are **not statistically significant at n=200**. In
> particular the DistilBERT-over-TF-IDF gain of +0.085 has a 95% interval of
> [−0.018, +0.190]. What is significant: the per-label pair over TF-IDF (+0.144) and
> over MiniLM (+0.196), and DistilBERT over MiniLM on `story` (p=0.012).


| model | macro-F1 | exact match | perf P / R / F1 | story P / R / F1 | macro-F1 (random stratum) |
|---|---|---|---|---|---|
| TF-IDF + logreg (C=4) | 0.583 | 0.670 | 0.83 / 0.56 / 0.67 | 0.78 / 0.37 / 0.50 | 0.636 |
| frozen MiniLM + logreg (C=1) | 0.531 | 0.640 | 0.75 / 0.71 / **0.73** | 0.80 / 0.21 / 0.33 | 0.543 |
| DistilBERT (4 epochs) | 0.668 | 0.720 | **0.85** / 0.47 / 0.61 | 0.73 / 0.72 / **0.73** | 0.676 |
| per-label best (chosen on OOF) | **0.727** | **0.730** | 0.75 / 0.71 / **0.73** | 0.73 / 0.72 / **0.73** | **0.755** |

Target was macro-F1 >= 0.80 with precision >= 0.80 on both labels. **No model meets it.**
The best configuration reaches macro-F1 0.727, 0.07 short, and neither of its precisions
clears 0.80 (0.75 and 0.73). DistilBERT alone is the only model that clears the floor on
a label (`perf`, 0.85), and it does so by giving up half the recall.

## The two labels want different models

`perf` and `story` are independent classifiers, so nothing requires one model to serve
both — and on the out-of-fold numbers they disagree about which model is best:

| OOF F1 | TF-IDF | MiniLM | DistilBERT |
|---|---|---|---|
| `perf` | 0.671 | **0.697** | 0.626 |
| `story` | 0.512 | 0.475 | **0.683** |

Taking each label's OOF winner — MiniLM for `perf`, DistilBERT for `story` — gives test
macro-F1 **0.727** and exact-match 0.730, better than any single model, and 0.755 on the
`random` stratum. The choice was made on OOF and only the resulting pair was scored on
test, so this is a selection decision rather than test-set fishing
(`scripts/per_label_select.py` reproduces it and prints the OOF table it used).

That split is not arbitrary. `perf` is a label about vocabulary — crashes, fps, stutter,
loading — and a frozen sentence embedding plus a well-calibrated linear head handles it
better than a fine-tune that has to spend capacity on both labels at once. `story`
requires reading what a sentence does with the word "story", which only fine-tuning
delivers. One model per label costs one extra forward pass and buys 0.06 macro-F1.

## The middle point answers the TA's question

The proposal review asked whether a linear classifier on fixed embeddings would get most
of the way there, which would make fine-tuning unnecessary. It does not — and it fails in
a way that locates the gain precisely:

* on `perf`, frozen MiniLM is the **best** of the three (F1 0.73, recall 0.71): the label
  is semantically marked, so a sentence embedding already separates it, and the small
  logistic head stays well calibrated (threshold 0.61, versus DistilBERT's 0.81) so its
  threshold transfers to test without the recall loss described below.
* on `story`, it is the **worst** (F1 0.33, recall 0.21) — well below even TF-IDF, and
  less than half of DistilBERT's 0.73.

So contextual representations on their own do not buy the story gain; **task-specific
fine-tuning does.** MiniLM's `story` ranking is also the weakest of the three (AP 0.652,
AUC 0.824), which means this is a representation limit, not a threshold artefact: a
mean-pooled sentence vector records that a review discusses the story, not whether it is
faulting it. That is exactly the distinction the label needs, and it is also why the
mid-point model is a useful thing to report rather than a formality.

## What the fine-tune bought, and what it didn't

**All of the gain is on `story`: F1 0.50 → 0.73, recall 0.37 → 0.72 at comparable
precision.** That is the proposal's §2d argument holding up. The reviews DistilBERT
newly catches are mixed ones where a short verdict sits inside a long body of other
material — "the characters are one dimensional cliches stolen from a variety of sci fi
movies" in a review mostly about combat mechanics, "the writing is a bit
off/cringe/annoying" inside a "would I say this is a 10/10 — absolutely not" verdict, "dlc just sucks cuz of the ending added is
just pointless" in a sentence that opens by calling the story good.

The difficulty is not that story complaints lack story words — 54 of the 57 test
positives contain `story`, `plot`, `writing` or `dialogue`. It is that **44 of the 143
test reviews that are *not* story complaints contain those same words** (31%): they
praise the story, summarise it, say they skipped it, or complain that there is too much
of it. Keyword presence is therefore nearly useless on its own, which is the proposal's
§2d argument in one number; what separates the classes is what the sentence does with
the word, and that is what the fine-tune picks up.

**`perf` got slightly worse by F1 (0.67 → 0.61) while getting better as a model.** Ranking
quality on test, which does not depend on where the threshold lands:

| label | TF-IDF | frozen MiniLM | DistilBERT |
|---|---|---|---|
| `perf` AP | 0.815 | 0.819 | **0.819** |
| `perf` AUC | 0.889 | 0.874 | **0.906** |
| `story` AP | 0.748 | 0.652 | **0.842** |
| `story` AUC | 0.894 | 0.824 | **0.915** |

DistilBERT ranks best on both labels. Its `perf` F1 drop is a threshold-transfer loss:
the threshold that satisfies precision >= 0.80 out-of-fold (0.81) sits too high for the
refit model's score distribution, so it fires `perf` on only 34 of 200 test reviews and
misses lexically obvious cases ("this is a stuttery mess. It's unplayable for me",
"TERRIBLE PERFORMANCE YEARS LATER"). MiniLM's linear head does not have this problem —
its OOF threshold of 0.61 transfers, and it keeps `perf` recall at 0.71 — but it pays
with precision below the floor (0.75 on test against 0.805 out-of-fold). Either way the
binding constraint on `perf` is the precision floor interacting with a threshold
estimated on 1,500 rows, not the encoder.

**Quantile-matching the threshold does not fix it.** Mapping the OOF threshold to the
positive rate it implies, then re-reading that rate off the final model's scores, makes
both labels worse (test `perf` F1 0.667 → 0.475), because the final model's scores on its
own training rows are in-sample and pushed to the extremes. The raw threshold transfer is
kept, and the loss is reported rather than tuned away.

## Error overlap

Of 200 test reviews, TF-IDF gets 66 wrong and DistilBERT 56, with 32 wrong in both. The
two models fail differently rather than one strictly dominating:

| | TF-IDF | DistilBERT |
|---|---|---|
| `perf` wrong | 34 (27 missed, 7 false alarms) | 37 (32 missed, 5 false alarms) |
| `story` wrong | 42 (36 missed, 6 false alarms) | 31 (16 missed, 15 false alarms) |

Both are recall-limited by construction — the precision >= 0.80 constraint buys precision
with recall, and on `story` TF-IDF pays for it almost entirely in missed complaints.

## Epoch selection

OOF macro-F1 by epoch: 0.033 → 0.548 → 0.651 → 0.655. One epoch is useless (the
precision floor cannot be met at any threshold, so it falls back to best-F1 and
predicts almost nothing); the curve is flat between 3 and 4, so 4 is a plateau rather
than a peak, and more epochs are unlikely to help much.

## Honest limits

1. **1,500 training rows.** The precision floor is hard to satisfy mainly because
   precision near the top of the ranking is estimated from a few dozen reviews. More
   labelled data is the single most likely way to reach the target.
2. **Drafted labels.** The ceiling here is agreement with one labeller's reading of the
   codebook, not ground truth.
3. **`story` prevalence.** 20% in train, 28% in test. The test set's higher rate comes
   from its games (Forspoken, Lies of P, Gotham Knights), which is why metrics are also
   reported on the `random` stratum.
4. **Not reported as an operating point:** tuning thresholds on the test set itself would
   give `perf` F1 0.660 and `story` F1 0.729 for DistilBERT. Those are an upper bound on
   what better threshold selection could recover, not results.
