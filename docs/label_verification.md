# Blind human verification of the draft labels

## Why this exists

Every one of the 1,700 labels in `reports/draft_labels.jsonl` was produced by an
LLM working from `docs/annotation_codebook.md`, under annotator id
`CLAUDE-draft`. The proposal said the labels would be annotated by hand. That
gap is disclosed in the report, but disclosure alone does not tell a reader
whether the labels are *any good* — and every number in the results section
rests on them.

This protocol measures that. A human re-labels the 200-review test set blind,
and the two passes are compared as independent annotators. The test set is the
right place to spend the effort: it is where every reported metric comes from,
so a label problem there is a problem with the results, not just with training
data the model could have absorbed anyway.

## Design

**Blind.** `scripts/verify_labels.py` never opens the draft store in its
`queue` or `label` commands. The prompt also hides the sampling stratum — the
keyword-seed family a review matched — which the draft pass *did* see. The human
pass therefore works from strictly less information than the drafts did, so the
agreement it produces is a lower bound rather than a flattering one.

**Stoppable at any point.** The queue is a uniform random permutation of the
test set (seed 441, fixed once in `reports/verify_queue.json`). Any prefix of a
uniform permutation is a uniform random sample, so labelling can stop at 50, 120
or 200 reviews and the agreement estimate stays unbiased. Rebuilding the queue
with a different seed after labelling has started would destroy this property,
which is why `queue` refuses to overwrite without `--force`.

**Order fixed before any labelling.** The permutation is committed to the repo,
so the sample cannot be chosen after seeing which reviews would agree.

**One source of truth for the rules.** The `?` key prints a cheat sheet and `??`
prints `docs/annotation_codebook.md` itself, so the human pass is judged against
the same written rules the draft pass used, not a remembered version of them.

## Running it

```
make vqueue     # once; already committed, so normally a no-op
make vlabel     # blind labelling, resumable, ^C-safe
make vstatus    # progress, running prevalence, pace estimate
make vagree     # agreement + re-scoring against the human pass
```

At the prompt: `1 0` means perf=1, story=0. Add `off` for an off-topic review,
then any free text as a note. `u` undoes the previous item, `s` skips one for
later, `q` stops. Every answer is written to disk immediately, so quitting or
crashing loses nothing.

Labels land in `reports/verify_labels.jsonl` under annotator id `HUMAN-verify`,
kept in a separate file from the drafts so neither pass can overwrite the other.

**They are deliberately *not* written into `data/annotations/`.** `build_splits.py`
treats an item two annotators label differently as a disagreement and holds it
out of the gold labels until `adjudicated.csv` resolves it, so dropping a second
annotator's CSV in there and re-running `make splits` would shrink the test set
below the 200 rows every reported number was computed on. Both `build`
subcommands refuse unless given `--allow-split-change`, and the agreement
figures do not need the export: `verify_agreement.py` reads the jsonl directly.

## What `make vagree` reports

**Agreement.** Per label: percent agreement, Cohen's kappa with a 10,000-draw
bootstrap CI, positive rates for both passes, and the full 2×2 confusion. The
confusion matters more than the kappa here: it separates *the drafts call this
label too often* from *the drafts miss it*, which a single agreement number
hides. Exact-match agreement over both labels jointly is reported too.

**Diagnostic subsets**, explicitly not the headline: the 11 test reviews the
draft pass flagged `BORDERLINE`, the unflagged remainder, and the random vs
keyword-seeded strata. Borderline items were flagged *because* they were hard,
so their kappa is expected to be lower; mixing them into the overall estimate
would understate the labels, and reporting only the unflagged ones would
overstate them. Both are shown separately.

**Whether the results change.** This is the part that decides whether anything
in the report needs rewriting. Each model's saved per-item test scores and
frozen thresholds are re-scored twice on the *same* verified rows — once against
the drafts, once against the human labels — and the difference is reported with
a bootstrap CI. Restricting to a subset moves the metrics on its own, so only
the draft-vs-human delta on identical rows says anything. Nothing is re-tuned:
the thresholds come out of the existing model reports, because the question is
how the frozen models score under corrected truth, not how well they could be
made to score.

The script ends by printing the model ranking under each set of labels and
whether it changed. That is the claim the report actually depends on.

## How to read the outcome

Nothing here is a pass/fail gate, and the numbers should be reported whatever
they are.

- **High kappa, ranking unchanged.** The data section gets stronger: the drafts
  were validated against a human pass on the set that produces every reported
  number, and the conclusions stand as written.
- **Moderate kappa, ranking unchanged.** Report the kappa plainly and treat it
  as a ceiling on measurable model performance — a model cannot be scored above
  the noise in its own test labels. This is worth saying explicitly next to the
  0.80 target the project missed.
- **Low kappa, or the ranking moves.** Then the results section needs to say so,
  and the human labels should become the reported ground truth for the test set.
  Finding this before a grader does is the entire point of running it.

A systematic skew in the confusion (one pass consistently over-calling a label)
is more informative than the kappa and should be quoted directly, because it
points at a specific codebook rule rather than at vague noise.


---

# The second-annotator variant (what was actually run)

The human pass above is built but was not run. The same protocol was run instead
with a **different model** as the second annotator: `scripts/second_annotator.py`
exports the test reviews as plain text batches carrying only item id, game,
whether the review was recommended, and the review text — no labels, no stratum —
and a separate model instance labels each batch from the codebook alone.

```
make sexport SOUT=/tmp/cs441_second_pass    # write the blind batches
# run a second model over each batch_NN.txt -> out_NN.txt
make sadd    SOUT=/tmp/cs441_second_pass    # ingest, validated against the manifest
make sagree                                  # agreement + re-scoring
```

`sadd` validates every line against the batch manifest and refuses to silently
accept a partial pass: it reports unparsable lines, unknown item ids, and any
manifest item still missing.

## Result (annotator `SONNET-blind`, all 200 test reviews)

| label | % agreement | Cohen's kappa | 95% CI | draft positives | second-pass positives |
|---|---|---|---|---|---|
| `perf` | 98.5% | 0.964 | [0.919, 1.000] | 61 | 60 |
| `story` | 99.0% | 0.976 | [0.938, 1.000] | 57 | 59 |

Both labels identical on 195/200. Re-scoring every frozen model under each label
set moves macro-F1 by less than 0.01 with every CI containing zero, and the model
ranking is unchanged. Full output in `reports/agreement_SONNET-blind.json`.

## How much this is worth

Less than the numbers suggest, and the report says so. Both annotators are Claude
models, so agreement this high is equally consistent with *the codebook is
explicit* and with *the two models share priors*, and this design cannot
distinguish them. It is **not** human verification and does not retire the
caveat that the model and the labeller may fail together.

What it does support: the labels are reproducible from the written codebook by a
labeller that never saw them, which is a checkable property of the documentation;
the `BORDERLINE` flags mark real contested items (`story` kappa 0.74 on those 11
reviews against 0.99 on the rest); and the conclusions in §4 do not depend on
which annotator is believed.

Running the human pass would still be worth 25 minutes, because it is the only
version that breaks the shared-prior confound. Nothing about the second pass
blocks it — the two stores are separate files and `verify_agreement.py` takes
either one.
