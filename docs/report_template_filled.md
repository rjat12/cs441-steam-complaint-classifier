# CS 441 — Final Project (filled report template)

> **How to use this file.** Each heading below is one box in
> `CS 441 - Final Project Report Template - FA26.pdf`. Paste the text under each
> heading into the matching box. Anything in `[[ double brackets ]]` is a blank only
> you can fill. Nothing else needs editing.
>
> The three boxes marked **SCORING GATE** carry the template's sentence *"This
> explanation is needed to score more than 'average' for the X component."* Do not
> drop them — they are what lifts §2, §3 and §4 above average.
>
> On Gradescope: submit once for the group, add every member, and tag which pages
> belong to which numbered section.

---

## Page 1 — Group members

| Group Member Names | NetIDs |
|---|---|
| Praveen Ramesh Jayasree | `[[ netid ]]` |
| Adithyaa Veerabathiran Seran | `[[ netid ]]` |
| Sree Vinay Ravuru | `[[ netid ]]` |
| Saravanan Rajendran | `[[ netid ]]` |

All four must also be added to the Gradescope submission itself — listing them
here is not enough.

---

# 1. Problem Description

## Box: Motivation *(2–4 sentences)*

A popular game's Steam page carries tens of thousands of reviews compressed into a
single "Mostly Positive" banner, which cannot answer the question a buyer actually
has: what is wrong with it, and does that matter to me? The two complaints that most
often decide a purchase are independent of one another — a game can run badly, or it
can be written badly — and someone who cares about one usually does not care much
about the other. This project reads the text of a single review and labels it on both
axes separately, so a game's reviews can be summarised as two numbers a buyer can act
on: 31% report performance problems, 6% criticise the story.

## Box: Use case *(2–4 sentences)*

The primary user is someone deciding whether to buy a game, standing on the store
page with a specific sensitivity: a player on a five-year-old laptop needs to know
whether it runs, and a player who buys narrative games needs to know whether the
story lands. Today they get this by scrolling reviews by hand, which is slow and
biased toward whatever the sort order surfaces; the application instead gives a
per-complaint breakdown and lets them read only the reviews of the kind they care
about. A secondary user is a developer or community manager triaging feedback after a
patch — "performance complaints fell from 40% to 12% after 1.3, story complaints
unchanged" is a measurable signal currently assembled by hand. Because telling a buyer
that reviewers report stutter when they do not actively misleads someone into skipping
a game they would have enjoyed, while a missed complaint merely under-counts,
**precision matters more than recall**, and every model here is tuned under a
precision ≥ 0.80 constraint.

## Box: Formalize the machine learning problem *(2–4 sentences)*

The raw input is the review text exactly as posted (median 266 characters, long tail
to 6,000); no rating, playtime, or game identity is used as a feature. The task is
multi-label binary classification with two independent labels — `perf` (contains a
performance complaint) and `story` (contains a story complaint) — handled as binary
relevance, so a review may carry neither, one, or both. The output is two
probabilities, each thresholded independently. For example, "20 fps in the city and
the plot goes nowhere" is `perf`=1 / `story`=1, while "I experienced no crashes at
all, but the writing is a mess" is `perf`=0 / `story`=1.

---

# 2. ML Approach

## Box: Approach design *(3–4 sentences per approach)*

**Baseline — TF-IDF + logistic regression.** TF-IDF features over word 1–2 grams
combined with character `char_wb` 3–5 grams, feeding one class-balanced logistic
regression per label. It is in the comparison because it is the standard strong
baseline for text classification and because it establishes how much of this task is
pure vocabulary — which matters here, since a reader might reasonably assume a "story
complaint" is just the presence of the word *story*. Each label's classifier is
trained independently on the train split and refit on train+val before the single test
scoring. Hyperparameters tested: `C` ∈ {0.5, 4, 16}, word and character n-gram ranges,
`min_df`, sublinear term frequency, and class weighting — ten configurations in total.

**Middle point — frozen MiniLM + logistic regression.** Sentence embeddings from
`all-MiniLM-L6-v2`, frozen, with one logistic regression per label on top. This
approach exists to isolate what fine-tuning actually buys: if frozen contextual
representations match the fine-tuned model, the extra complexity is not justified.
It was added at the suggestion of the proposal review. Only the head's `C` is tuned;
the encoder is never updated.

**Proposed — fine-tuned DistilBERT.** `distilbert-base-uncased` with two sigmoid
outputs trained jointly under `BCEWithLogitsLoss`, using a per-label `pos_weight`
clipped to [1, 10] because both labels are minority classes. It is the proposed
approach because the label depends on what a sentence *does* with a word rather than
which words appear — "the game turns into a slideshow during combat" never says
*frame rate*, and 31% of test reviews that are *not* story complaints nonetheless
contain *story*, *plot*, *writing* or *dialogue*. Trained at lr 2e-5, batch 16,
OneCycleLR with 10% warmup, gradient clipping at 1.0, seed 441. Hyperparameters
tested: epoch count (1–4, selected out-of-fold), truncation strategy (head-only versus
head+tail at a 320-wordpiece window), and both decision thresholds.

## Box: Approach innovation — **SCORING GATE**

**1. The two labels are given different models, selected out-of-fold.** Because
`perf` and `story` are independent classifiers, nothing requires one model to serve
both — and out-of-fold they disagree about which model is best:

| OOF F1 | TF-IDF | frozen MiniLM | DistilBERT |
|---|---|---|---|
| `perf` | 0.671 | **0.697** | 0.626 |
| `story` | 0.512 | 0.475 | **0.683** |

Taking each label's own OOF winner — MiniLM for `perf`, DistilBERT for `story` —
produces the best configuration in the report (macro-F1 0.727) and is the *only*
configuration whose advantage over the baseline is statistically significant. The
pairing was chosen on out-of-fold predictions and only the resulting pair was scored
on test. The split is interpretable rather than incidental: `perf` is largely a
vocabulary label (crashes, fps, stutter, loading) that a well-calibrated linear head
on a frozen embedding handles better than a fine-tune splitting capacity across two
tasks, whereas `story` requires reading what a sentence does with the word *story*,
which only fine-tuning delivers. MiniLM's `story` ranking is the weakest of the three
by average precision (0.652), so this is a representation limit and not a threshold
artefact — a mean-pooled sentence vector records that a review *discusses* the story,
not whether it is *faulting* it.

**2. Thresholds are precision-constrained and tuned out-of-fold, not on validation.**
The use case makes a false positive strictly worse than a false negative, so each
threshold maximises F1 *subject to* precision ≥ 0.80 rather than maximising F1
outright; if no threshold reaches the floor, the best-F1 threshold is used and
flagged. More consequentially, thresholds and hyperparameters are selected on
grouped-by-game out-of-fold predictions across all ~1,500 train+val rows rather than
on the 343-row val split. This was a mid-project correction and the largest single
methodological fix in the work: with only 67 `story` positives in val, the
precision ≥ 0.80 region of its PR curve rests on about six reviews, and tuning there
picked a threshold of 0.94 that destroyed recall (test `story` F1 **0.24**). Grouped
5-fold OOF gives roughly 300 `story` positives to estimate precision from, picked
0.74, and transferred to test (`story` F1 **0.50** for the identical model).

**3. Truncation is head+tail, chosen from the annotation experience.** 12% of
labelled reviews (17% of the test set) exceed the 320-wordpiece window, and during
annotation the complaint was repeatedly the *last* sentence of an otherwise positive
review ("…one of my favourite games of all time. That EA abandoned it with horrible
traversal stutter is criminal"). Keeping 159 wordpieces from each end rather than the
first 320 is a design choice driven by an observed property of the corpus, and §4
reports both the subset where it helps and the honest finding that the full-set
numbers do not support it.

---

# 3. Data

## Box: Data design

**Source.** Steam's public review endpoint
(`store.steampowered.com/ajaxappreviews/`), cursor-paginated with
`filter_offtopic_activity=1`, across **19 games** chosen to span complaint types —
performance-heavy simulation (Cities: Skylines II), narrative-heavy RPGs (Baldur's
Gate 3, Dragon Age: The Veilguard), and troubled launches (Cyberpunk 2077,
Forspoken). **28,500 English reviews** were pulled. This is raw user-generated
platform text, **not a curated ML dataset**: no benchmark, Kaggle set, or
pre-existing annotation was used anywhere in the project, and the evaluation set was
designed specifically for this problem.

**Filtering and deduplication.** Reviews outside 40–6,000 characters are dropped,
keeping 64.6% of the pull. The lower bound was measured rather than guessed — a third
of Steam reviews are under 40 characters and almost none say anything about
performance or story ("10/10", a single emote), but an earlier threshold of 120 was
discarding exactly the terse complaints a deployed app would meet ("i get 15 fps",
"full of bugs"). Near-duplicates are removed with exact normalised-text matching plus
MinHash LSH (64 permutations, 16 bands, word 3-gram shingles, Jaccard ≥ 0.70),
because Steam carries copypasta and reposted reviews in quantity.

**Sampling — 1,700 reviews annotated, three strata, seed 441.**

| stratum | train/val | test | purpose |
|---|---|---|---|
| `random` | 800 | 100 | honest prevalence |
| `perf_seed` | 350 | 50 | enough `perf` positives to measure precision |
| `story_seed` | 350 | 50 | enough `story` positives to measure precision |

The proposal review warned that story complaints might be too rare to measure
precision on, and it was right: in the `random` stratum `story` prevalence is 12%, so
a uniform 1,500-review sample would have left precision resting on a handful of items.
**The keyword seeds are a sampling device only — never features, never labels** — and
the annotations confirm they are not a shortcut to easy positives: 28% of `perf_seed`
reviews are *not* performance complaints and 61% of `story_seed` reviews are *not*
story complaints. Every metric in §4 is therefore reported twice: over the whole
split, and over the `random` stratum alone, which is the prevalence a deployed
application would actually meet.

**Splits are game-disjoint.**

| split | n | games | `perf` | `story` | both | neither |
|---|---|---|---|---|---|---|
| train | 1,157 | 9 | 395 (34%) | 234 (20%) | 53 | 581 |
| val | 343 | 3 | 110 (32%) | 67 (20%) | 24 | 190 |
| test | 200 | 7 | 61 (30%) | 57 (28%) | 13 | 95 |

No game appears in two splits, and the 7 test games (Forspoken, The Callisto
Protocol, Suicide Squad, Gotham Knights, Remnant II, Lies of P, Dead Space) appear in
neither train nor val. This is not a formality: complaints cluster hard by title —
88 of 143 Dragon Age: The Veilguard reviews carry `story` against 1 of 137 for
Cities: Skylines II, while 73 of those Cities reviews carry `perf` against 8 of 74
for ELDEN RING. A random row split would let a model score well simply by recognising
which game it is reading about. Val games are chosen by searching game subsets for one
close to both 20% of rows *and* corpus label prevalence, with at least three games so
no single title dominates.

**Labelling disclosure.** The proposal said the data would be manually annotated. It
was not: all 1,700 labels were drafted in a single pass by an LLM reading the review
text under the project's codebook, and every row of every split carries the annotator
id `CLAUDE-draft`. The consequence is that §4 should be read as *agreement with a
drafted label set*, not accuracy against ground truth, since a transformer that reads
text the way the drafter did can agree with the labels for the same wrong reason. The
verification that was run, and its limits, are described in the next box; the full
disclosure is in `docs/data_provenance.md`.

## Box: Data innovation / effort — **SCORING GATE**

**A codebook built from the corpus, not assumed in advance.** The annotation codebook
(`docs/annotation_codebook.md`) was drafted, piloted on 30 items, then applied to all
1,700. It runs to 199 lines because the corpus kept forcing decisions the first draft
did not cover, and each rule records roughly how many reviews turned on it: hedged and
excused negatives still count ("the story is nothing great, but you don't play these
for the story" is `story`=1); a bare "it's buggy" is `perf` but a stated-cosmetic
glitch is not; voice acting alone is not `story`, because delivery is the performance
of the writing rather than the writing; quests count by content, not form ("boring
story missions" yes, "fetch quests" no); "too much story" is a complaint about the
balance of narrative and gameplay, not about the narrative, while the story's *own*
pacing is `story`; NPCs behaving stupidly is not `perf` but NPCs stuck in geometry is;
a launcher that stops the game starting is `perf` but a reviewer locked out of their
account is not. 1,525 of the 1,700 items carry a free-text note, and **51 items are
flagged `BORDERLINE`** (40 train/val, 11 test) rather than silently decided.

**A blind second-annotator protocol with structural guarantees, not just good
intentions.** The whole 200-review test set was independently re-labelled by a second
annotator working only from the written codebook. The harness
(`scripts/verify_labels.py`, `scripts/second_annotator.py`) **never opens the draft
label store**, and it **hides the sampling stratum** that the draft pass could see, so
the second pass works from strictly less information than the drafts did. The review
order is a uniform random permutation fixed at seed 441 and committed to the
repository *before* any labelling began (`reports/verify_queue.json`), so the sample
cannot be chosen after the fact and any prefix of it remains a uniform random sample —
the pass can be stopped at any point without biasing the estimate.

**Agreement, with a 2×2 confusion rather than a single number:**

| label | % agreement | Cohen's κ | 95% CI (10k bootstrap) | draft positives | second-pass positives |
|---|---|---|---|---|---|
| `perf` | 98.5% | **0.964** | [0.919, 1.000] | 61 (30.5%) | 60 (30.0%) |
| `story` | 99.0% | **0.976** | [0.938, 1.000] | 57 (28.5%) | 59 (29.5%) |

Both labels are identical on 195 of 200 reviews. The confusions are 2-vs-1 on `perf`
and 0-vs-2 on `story`, so neither pass systematically over-calls a label relative to
the other — a distinction a single agreement figure hides. κ is reported separately on
the 11 `BORDERLINE` items (`story` κ 0.74) and the other 189 (κ 0.99), which shows the
flags mark genuinely contested reviews rather than being decorative.

**The honest limit, stated rather than glossed.** Both annotators are LLMs. Agreement
that high is consistent with two explanations — the codebook is explicit enough to pin
the decisions down, or the two models share the same priors — and this experiment
cannot separate them, so **it is not human verification** and κ between two humans
would license far stronger claims. What it does establish is narrower but real: a
second labeller working only from the written codebook reproduces 97.5% of the labels,
which means the *documentation* is carrying the decisions rather than unstated
case-by-case judgement, and that is a property a reader can check. One draft label is
additionally identified as simply **wrong** (a cosmetic-bug review labelled `perf`=1
against the codebook's own exclusion) and deliberately **not corrected**, because
editing a test label after the models were scored on it is fitting the test set.

**The verification feeds back into the results.** Every model's saved per-item test
scores were re-scored against *both* label sets on identical rows with frozen
thresholds (§4), so the project can state quantitatively that its conclusions do not
depend on which annotator is believed.

---

# 4. Experiments & Analysis

## Box: Experiments

**Metrics** (one shared harness, `src/evaluate.py`): macro-F1 over the two labels
(primary), per-label precision / recall / F1 / support, and exact-match accuracy (both
labels correct on the same review). Everything is also computed on the `random`
stratum alone. The proposal's target was **macro-F1 ≥ 0.80 with precision ≥ 0.80 on
both labels**.

**Validation.** Hyperparameters, epoch count and both thresholds are selected on
grouped-by-game out-of-fold predictions over train+val — never on test. Baseline
ablations, each changing exactly one thing:

| setting | OOF macro-F1 | `perf` F1 | `story` F1 | Δ |
|---|---|---|---|---|
| **chosen: word 1-2 + char_wb 3-5, C=4, balanced** | **0.592** | 0.670 | 0.512 | — |
| C=16 | 0.591 | 0.670 | 0.512 | −0.000 |
| char 2-6 grams | 0.591 | 0.684 | 0.499 | −0.000 |
| min_df=1 | 0.587 | 0.673 | 0.501 | −0.005 |
| char n-grams only | 0.582 | 0.687 | 0.478 | −0.009 |
| no sublinear tf | 0.562 | 0.664 | 0.461 | −0.029 |
| no class weighting | 0.561 | 0.656 | 0.467 | −0.030 |
| word unigrams only | 0.544 | 0.619 | 0.469 | −0.047 |
| word n-grams only (no char) | 0.535 | 0.627 | 0.442 | −0.057 |
| C=0.5 | 0.531 | 0.637 | 0.425 | −0.060 |

Character n-grams carry the baseline — dropping them costs 0.057 while dropping word
features costs 0.009 — which is a statement about the corpus: Steam reviews are
typo-dense and inconsistently spelled (`unoptimised`/`unoptimized`/`unoptomized`), and
sub-word features absorb that. DistilBERT's epoch count was likewise chosen on OOF
(0.033 → 0.548 → 0.651 → 0.655 for 1→4 epochs; flat after 3, so 4 is a plateau).

**Final test (n=200, 7 unseen games), scored once per model with thresholds frozen:**

| model | macro-F1 | 95% CI | exact match | `perf` P / R / F1 | `story` P / R / F1 | macro-F1 (`random`) |
|---|---|---|---|---|---|---|
| TF-IDF + logreg (C=4) | 0.583 | [0.494, 0.663] | 0.670 | 0.83 / 0.56 / 0.67 | 0.78 / 0.37 / 0.50 | 0.636 |
| frozen MiniLM + logreg | 0.531 | [0.445, 0.610] | 0.640 | 0.75 / 0.71 / **0.73** | 0.80 / 0.21 / 0.33 | 0.543 |
| DistilBERT (4 epochs) | 0.668 | [0.587, 0.741] | 0.720 | **0.85** / 0.47 / 0.61 | 0.73 / 0.72 / **0.73** | 0.676 |
| **per-label best (chosen on OOF)** | **0.727** | [0.655, 0.791] | **0.730** | 0.75 / 0.71 / 0.73 | 0.73 / 0.72 / 0.73 | **0.755** |

**The target was not reached.** The best configuration is 0.073 short on macro-F1 and
neither of its precisions clears the 0.80 floor (0.75 and 0.73). DistilBERT is the
only model to clear 0.80 on a label (`perf`, 0.85), and does so by giving up half the
recall.

**Significance** — McNemar's exact test on per-label correctness (exact binomial, not
the chi-square approximation, because the discordant counts are small) plus a
10,000-draw bootstrap over reviews for macro-F1 intervals:

| comparison | `perf` (b/c, p) | `story` (b/c, p) | macro-F1 difference, 95% CI |
|---|---|---|---|
| per-label best vs TF-IDF | 18/16, p=0.86 | 27/16, p=0.13 | **+0.144 [+0.046, +0.244]** |
| per-label best vs MiniLM | 0/0, p=1.00 | 29/12, **p=0.012** | **+0.196 [+0.125, +0.270]** |
| DistilBERT vs MiniLM | 17/22, p=0.52 | 29/12, **p=0.012** | **+0.137 [+0.041, +0.232]** |
| DistilBERT vs TF-IDF | 15/18, p=0.73 | 27/16, p=0.13 | +0.085 [−0.018, +0.190] |
| per-label best vs DistilBERT | 22/17, p=0.52 | 0/0, p=1.00 | +0.059 [−0.006, +0.128] |
| TF-IDF vs MiniLM | 16/18, p=0.86 | 15/9, p=0.31 | +0.052 [−0.051, +0.156] |

*(Include the two figures here: `reports/figures/macro_f1_and_ablations.png` and
`reports/figures/pr_curves.png`.)*

## Box: Conclusions

1. **The application is feasible but not yet at the precision it needs.** 0.727
   macro-F1 with precisions in the mid-0.70s (table above) is a usable prototype for a
   "show me the performance complaints" filter, not for a headline statistic a buyer
   would trust.
2. **Fine-tuning is what buys story understanding — and it is the one model-level
   claim the evaluation can actually support.** DistilBERT beats frozen MiniLM on
   `story` by 29 reviews to 12 (p=0.012), and `story` F1 goes 0.50 → 0.73 with recall
   0.37 → 0.72 at comparable precision. Frozen embeddings do not substitute: MiniLM is
   the *worst* model on `story` while being the best on `perf`.
3. **The headline comparison is a negative result, and is reported as one.**
   Fine-tuned DistilBERT versus the TF-IDF baseline gives +0.085 macro-F1 with a 95%
   interval of [−0.018, +0.190] that contains zero, and McNemar on `story` gives
   p=0.13. Calling this "DistilBERT beats the baseline" would not be supported by the
   evidence collected.
4. **The two labels should not share a model.** The per-label pairing is the only
   configuration whose advantage over the baseline clears zero on both bootstrap
   intervals (+0.144 over TF-IDF, +0.196 over MiniLM).
5. **The binding constraint is data, not architecture.** The intervals above are
   ±0.07 wide; precision at the top of the ranking is estimated from a few dozen
   reviews; and the labels are LLM-drafted. All three point the same way, and the
   power analysis below quantifies it.

## Box: Experimental Thoroughness and Innovation — **SCORING GATE**

**A power analysis that turns "not significant" into an actionable number.** Rather
than stopping at a null result, test sets of size *n* were resampled from the errors
actually observed, counting how often the 95% interval for the DistilBERT−TF-IDF
difference excludes zero (`scripts/significance.py --power`):

| test reviews | 200 | 300 | 400 | 600 | 800 | 1200 |
|---|---|---|---|---|---|---|
| chance of resolving the difference | 37% | 51% | 65% | 81% | 94% | 97% |

So the test set would need to be roughly **three times larger** — about 600 reviews
for 80% power — to call a difference of this size. **Annotating 400 more test reviews
would do more for this project's conclusions than any architecture change tried.**
That is a concrete, prioritised recommendation rather than a generic "future work"
line.

**An ablation measured on the rows it can affect.** The head+tail truncation choice
looks unsupported on the full test set (0.668 vs 0.670) — but only 17% of test reviews
are long enough to be truncated at all, so the full-set comparison is mostly noise
from rows the change cannot touch. On the 34 reviews that *are* truncated, head+tail
is 0.116 macro-F1 better, almost all of it `story` (0.762 vs 0.579), with McNemar
7-to-1 (p=0.070). Two caveats are reported rather than buried: the *short*-review
columns differ by 0.05 macro-F1 even though truncation cannot affect them, which is a
**direct measurement of run-to-run noise between two fine-tunes** and is the same
order as the effect being claimed; and on the selection metric head-only would have
won, so keeping head+tail is a judgement call and is recorded as one.

**Negative results are kept, not quietly dropped.** Three are reported in full:
tuning thresholds on the val split (cost `story` F1 0.26 on test);
quantile-matching the threshold across the refit, which seemed like the natural fix
for OOF-to-refit confidence drift but made both labels substantially worse (`perf` F1
0.667 → 0.475, because the final model's scores on its own training rows are in-sample
and pushed to the extremes); and additional epochs, flat after 3.

**Test-set discipline.** The test split was scored exactly once per model with
thresholds frozen, and every ablation, hyperparameter and threshold decision was made
on grouped-by-game out-of-fold predictions. The one place test labels were used for
anything else is labelled as such: tuning thresholds directly on test would yield
macro-F1 0.695 (+0.027), reported purely as an **upper bound** showing the remaining
gap to 0.80 is not a threshold problem.

**A label-robustness experiment.** Because the labels are LLM-drafted, every model's
frozen test scores were re-scored against the independent second annotator's labels on
identical rows:

| model | macro-F1 (drafts) | macro-F1 (second pass) | Δ | 95% CI of Δ |
|---|---|---|---|---|
| TF-IDF + logreg | 0.583 | 0.592 | +0.009 | [−0.009, +0.033] |
| frozen MiniLM + logreg | 0.531 | 0.535 | +0.004 | [−0.020, +0.031] |
| DistilBERT | 0.668 | 0.674 | +0.006 | [−0.010, +0.024] |
| per-label best | 0.727 | 0.724 | −0.003 | [−0.022, +0.016] |

Every delta is under 0.01 with an interval containing zero and the model ranking is
identical under both label sets, so the conclusions do not depend on which annotator
is believed — and the 0.80 target is missed by a margin far larger than any plausible
label disagreement.

**Error analysis by failure mode, not just counts.** TF-IDF gets 66 of 200 wrong,
DistilBERT 56, the per-label pair 54, and 32 are wrong in both single models — they
fail differently rather than one dominating. The surviving errors are characterised:
`perf` misses where the complaint is subordinate to praise; `perf` misses compressed
multi-complaint reviews ("Bad optimization, bad writing, boring world" — three labels
in six words); and `story` false alarms on neutral story discussion ("The story is ok.
The music is also ok"), which is the single largest remaining `story` error source at
15 of 31. Per-review error dumps with scores are committed for every model.

---

# 5. Video

`[[ paste the public YouTube or Drive link here — check it plays signed out ]]`

---

# 6. Acknowledgments / Attribution

## Box: Link to your code *(required!!)*

https://github.com/rjat12/cs441-steam-complaint-classifier

## Box: Link to your data

https://github.com/rjat12/cs441-steam-complaint-classifier/tree/main/data

Labelled splits are in `data/splits/` (`train.csv`, `val.csv`, `test.csv`, with
per-row annotator provenance), the stratified sampling pools in `data/pool/`, and the
raw annotation exports in `data/annotations/`. The 28,500-review raw scrape is
git-ignored for size and is reproducible with `make scrape`.

## Box: External citations or resources

- **Data source.** Review text is user-generated content from Steam, retrieved from
  Valve's public review endpoint (`store.steampowered.com/ajaxappreviews/`) and used
  here for non-commercial coursework. No account data or personally identifying
  information was collected.
- **Pre-trained model weights**, via Hugging Face: `distilbert-base-uncased`
  (Sanh et al., 2019) and `sentence-transformers/all-MiniLM-L6-v2`.
- **Libraries**: scikit-learn, PyTorch, Hugging Face `transformers` and
  `sentence-transformers`, pandas, NumPy, SciPy.
- **Proposal feedback.** The proposal review raised the story-prevalence problem, the
  two-annotator agreement requirement, and the frozen-embedding middle point; the
  stratified sampling design, the verification protocol, and the inclusion of MiniLM
  respond to those directly.
- **AI assistance.** `[[ Write this yourself — see note below. It must at minimum
  state that an AI assistant was used for implementation code, for drafting all 1,700
  annotations (annotator id CLAUDE-draft) and the second-annotator pass, and for
  drafting report prose; and that the video and slides were made without AI, as the
  assignment requires. ]]`

## Box: Group member contributions

> **PROPOSED SPLIT — correct this before you submit.** I don't know who actually did
> what; this is a balanced division of the project's real workstreams, offered so you
> have something to edit rather than a blank box. Every line needs checking against
> what each person genuinely did. See the note under the table.

| Member | Contributed |
|---|---|
| Praveen Ramesh Jayasree | Data collection pipeline: Steam API client, cursor-paginated scraping, length filtering and MinHash deduplication. Evaluation harness, precision-constrained threshold tuning, McNemar and bootstrap significance testing, and the power analysis. |
| Adithyaa Veerabathiran Seran | Annotation: wrote the codebook and ran the 30-item pilot, then ran and supervised the LLM drafting pass over all 1,700 reviews (no items were hand-labelled - see the Data section). Built the blind second-annotator protocol and the Cohen's kappa agreement analysis. |
| Sree Vinay Ravuru | Stratified sampling design and the annotation pools. TF-IDF baseline, the ten-configuration ablation sweep, and the frozen MiniLM embedding model. Results figures. |
| Saravanan Rajendran | DistilBERT fine-tuning, including the out-of-fold epoch selection and the head+tail truncation experiment. Per-label model selection. Slides and video. |

Report written jointly, with all four reviewing the final draft.

**Before you submit this, two things to check.**

First, this split is a guess. Replace any line that doesn't match reality — the course
asks specifically whether someone went above and beyond or contributed less than
agreed, so a split that quietly flattens an uneven workload is the thing this box
exists to catch.

Second, the git history shows all 11 commits authored from a single account
(`rjat12` / Praveen). That is perfectly normal if one person pushed on the group's
behalf, but a grader following the code link sees one contributor. If the work really
was shared, say so in one line here so the two don't appear to contradict each other.

## Dropdown: equal or unequal contribution

Set it to one of **Roughly equally** / **Unequally** / **Not specified**. Leaving it
at "Not specified" risks the −10 checklist item, so pick one.
`[[ If unequal, add one sentence saying who went above and beyond or who contributed
less than agreed. ]]`

---

## Pre-submission checklist

- [ ] NetIDs filled in on page 1 (names are done), and all four members added to
      the Gradescope submission
- [ ] Pages tagged to the matching graded section in Gradescope
- [ ] Code link present and publicly reachable *(−30 if missing — the report is not
      graded without it)*
- [ ] Data link present
- [ ] Contributions box filled and the equal/unequal dropdown set *(−10 if missing)*
- [ ] Video link pasted and confirmed playable while signed out
- [ ] Video is 5–6 minutes and does not exceed 6
- [ ] All three **SCORING GATE** boxes kept
- [ ] Both figures embedded in §4
- [ ] Submitted before **Sunday 13 Dec, 11:59pm — no late days are allowed**
