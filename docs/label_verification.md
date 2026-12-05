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
make vagree     # export + agreement + re-scoring
```

At the prompt: `1 0` means perf=1, story=0. Add `off` for an off-topic review,
then any free text as a note. `u` undoes the previous item, `s` skips one for
later, `q` stops. Every answer is written to disk immediately, so quitting or
crashing loses nothing.

Labels land in `reports/verify_labels.jsonl` under annotator id `HUMAN-verify`,
kept in a separate file from the drafts so neither pass can overwrite the other.
`make vagree` also exports
`data/annotations/annotations_HUMAN-verify_test.csv` in the standard schema,
which means the pre-existing `src/agreement.py` picks the pass up with no
changes and reports it alongside any other annotator.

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
