# Performance or story? Classifying what Steam reviewers complain about

**CS 441 final project report — Fall 2026**

> **Before submitting, fill in the three bracketed items in §5:** the group member
> list and contributions, the public link to this repository, and the data link.
> A report without a valid code link is not graded (−30), and missing group
> attribution is −10.

---

## 1. Application

### 1a. What it does and what problem it addresses

A game's Steam page can carry tens of thousands of reviews, and the single
"Mostly Positive" summary at the top compresses all of them into one word. That
summary cannot answer the question a buyer actually has, which is *what is wrong with
it, and does that matter to me?* The two complaints that most often decide a purchase
are unrelated to each other: a game can run badly, or it can be written badly, and a
buyer who cares about one usually does not care much about the other.

This application reads the text of a Steam review and labels it on two independent
axes — does it contain a **performance complaint** (`perf`), and does it contain a
**story complaint** (`story`)? A review gets neither, one, or both. Run over a game's
reviews, it turns an undifferentiated wall of text into two numbers a buyer can act
on: *31% of recent reviews report performance problems, 6% criticise the story.*

Input and output, concretely:

| review text | `perf` | `story` | shown as |
|---|---|---|---|
| "20 fps in the city and the plot goes nowhere." | 1 | 1 | both |
| "I experienced no crashes at all, but the writing is a mess." | 0 | 1 | story |
| "Still stutters after three patches. Loved the ending though." | 1 | 0 | performance |
| "Great game, played 200 hours." | 0 | 0 | neither |

### 1b. Intended user and use case

The primary user is **someone deciding whether to buy a game**, on the store page,
before buying. They have a specific sensitivity: a player on a five-year-old laptop
needs to know whether the game runs; a player who buys narrative games needs to know
whether the story lands. Today they get this by scrolling reviews manually, which is
slow and biased toward whatever the sorting algorithm surfaces. The application gives
them a per-complaint breakdown and lets them read only the reviews of the type they
care about.

A secondary user is a **developer or community manager** triaging feedback after a
patch. "Performance complaints fell from 40% to 12% of reviews after the 1.3 patch,
story complaints unchanged" is a measurable signal that is currently assembled by hand.

The design consequence of the primary use case is that **precision matters more than
recall**. If the application tells a buyer that reviewers report stutter and they do
not, it has actively misled someone into skipping a game they would have enjoyed. A
missed complaint is a smaller harm: the breakdown under-counts, and the user is no worse
off than with no tool. Every model here is therefore tuned under a **precision >= 0.80**
constraint, and that constraint is the single most important thing shaping the results
in §4.

## 2. The machine learning problem

### 2a. Formulation, inputs and outputs

**Multi-label binary text classification** with two labels, handled as binary relevance:
two independent classifiers, so a review can carry both labels or neither. Input is raw
review text (median 266 characters, long tail to 6,000). Output is two probabilities,
thresholded independently.

Three approaches are compared, chosen to isolate *where* any gain comes from:

| | what it is | why it is in the comparison |
|---|---|---|
| **baseline** | TF-IDF (word 1-2 grams + `char_wb` 3-5 grams) → one logistic regression per label, class-balanced | the standard strong baseline for text classification; establishes how much of the task is pure vocabulary |
| **middle point** | frozen MiniLM (`all-MiniLM-L6-v2`) sentence embeddings → logistic regression per label | contextual representations *without* fine-tuning. If this matches the fine-tune, fine-tuning is not worth the complexity (suggested in the proposal review) |
| **proposed** | fine-tuned DistilBERT, two sigmoid outputs, `BCEWithLogitsLoss` with `pos_weight`, OneCycleLR | task-specific contextual representations |

**Why this needs learning at all.** A keyword rule fails in both directions. It fires
when it should not: in the test set, **44 of the 143 reviews that are *not* story
complaints contain `story`, `plot`, `writing` or `dialogue`** (31%) — they praise the
story, summarise it, say they skipped it, or complain there is *too much* of it. And it
misses: "the game turns into a slideshow during combat" never says *frame rate*, and
"companions get stuck floating in the air and block the door" never says *bug*. What
decides the label is not which words are present but what the sentence does with them.

### 2b. Data collection and annotation

**Source.** Steam's public review endpoint (`store.steampowered.com/ajaxappreviews/`),
cursor-paginated with `filter_offtopic_activity=1`, across 19 games chosen to span
complaint types (performance-heavy simulation, narrative-heavy RPGs, troubled launches).
**28,500 English reviews** pulled. This is raw platform text, not a curated ML dataset —
no benchmark, Kaggle set, or existing annotation was used anywhere in this project, and
the evaluation set was built specifically for it.

**Filtering.** Reviews outside 40–6,000 characters are dropped, keeping 64.6% of the
pull. The lower bound was measured, not guessed: a third of Steam reviews are under 40
characters and almost none say anything about performance or story ("10/10", a single
emote), but an earlier threshold of 120 was discarding the terse complaints the deployed
app would actually meet ("i get 15 fps", "full of bugs"). See `docs/sampling.md`.

**Deduplication.** Exact normalised-text matching plus MinHash LSH (64 permutations, 16
bands, word 3-gram shingles, Jaccard >= 0.70) for copypasta and near-identical reposts,
which Steam has in quantity (`src/dedupe.py`).

**Sampling (1,700 reviews annotated).** Three strata, seed 441:

| stratum | train/val | test | purpose |
|---|---|---|---|
| `random` | 800 | 100 | honest prevalence |
| `perf_seed` | 350 | 50 | enough `perf` positives to measure precision |
| `story_seed` | 350 | 50 | enough `story` positives to measure precision |

The proposal review warned that story complaints might be too rare to measure precision
on. They are: in the `random` stratum, `story` prevalence is 12%, so a uniform 1,500
sample would have left precision resting on a handful of reviews. **The keyword seeds
are a sampling device only — never features, never labels.** The annotations confirm
they are not a shortcut to easy positives: 28% of `perf_seed` reviews are not
performance complaints, and 61% of `story_seed` reviews are not story complaints. Every
metric below is therefore reported twice: over the whole split, and over the `random`
stratum alone, which is the prevalence the deployed application would meet.

**Annotation.** A codebook (`docs/annotation_codebook.md`) was drafted, piloted on 30
items, and then applied to all 1,700. It is 199 lines because the corpus kept forcing
decisions the first draft did not cover. The rules that recurred:

- Hedged and excused negatives still count — "the story is nothing great, but you don't
  play these for the story" is `story` = 1.
- A bare "it's buggy" is `perf`; a stated-cosmetic glitch is not.
- Voice acting alone is not `story` — delivery is the performance of the writing, not
  the writing.
- Quests count by content, not form: "boring story missions" is `story`, "fetch quests
  you run back and forth for" is not.
- "Too much story" is a complaint about the balance of narrative and gameplay, not about
  the narrative; the story's *own* pacing is `story`.
- NPCs behaving stupidly is not `perf`; NPCs stuck in geometry is.
- A launcher that stops the game starting is `perf`; a reviewer locked out of their own
  account is not.
- "You need a good PC" states a requirement; "10/10 if you have the specs — you won't"
  asserts the requirement is absurd, and only the second is `perf`.

> ### Annotation disclosure — please read before the results
>
> **The proposal said the data would be manually annotated. It was not.** All 1,700
> labels were drafted in a single pass by an LLM reading the review text under
> the codebook above, and carry the annotator id `llm-draft` in every row of every
> split. Three consequences:
>
> 1. **Human inter-annotator agreement cannot be reported as planned.** The proposal and
>    the TA's feedback asked for two people labelling a shared subset with kappa reported;
>    one LLM drafter produced all 1,700 labels instead. A second *model* annotator was
>    later run blind over the whole test set, and the kappa is reported below — but two
>    LLMs agreeing is not the same evidence as two people agreeing, and the
>    human pass remains undone.
> 2. **The model and the labeller can share a failure mode.** A transformer that reads
>    text the way the drafter did may agree with the labels for the same wrong reason.
>    §4 should be read as *agreement with a drafted label set*, not accuracy against
>    truth.
> 3. **51 items are flagged `BORDERLINE`** (40 in train/val, 11 in test) — reviews where
>    the codebook genuinely admits both readings. They are flagged rather than silently
>    decided, and are where a human reviewer should start.
>
> Because the codebook grew mid-pass, items labelled before a rule existed were not
> systematically re-labelled; the codebook records where each rule was applied from.
> Full detail in `docs/data_provenance.md`.

**Blind human verification of the drafted test labels.** Consequence 1 above is
addressable, and the machinery to address it is in the repo. `scripts/verify_labels.py`
runs a blind human re-labelling pass over the 200-review test set: it never reads the
draft store, and it hides the sampling stratum that the draft pass could see, so the
human pass works from strictly less information than the drafts did. The queue is a
uniform random permutation of the test set fixed at seed 441 and committed before any
labelling (`reports/verify_queue.json`), so the sample cannot be chosen after the fact
and any prefix of it remains a uniform random sample — the pass can stop at any point
without biasing the estimate. The human labels are written under annotator id
`HUMAN-verify` to a separate file, and exported in the standard schema so
`src/agreement.py` reports them with no modification.

`scripts/verify_agreement.py` then answers two separate questions, for the human pass
or for the second-model pass reported below — it takes either annotator's store. First, do the passes
agree: per-label percent agreement and Cohen's kappa with a bootstrap CI, plus the 2×2
confusion, which distinguishes *the drafts over-call this label* from *the drafts miss
it* — a distinction a single agreement figure hides. Kappa is also reported separately on
the 11 `BORDERLINE` test items and on the unflagged remainder, since the flagged items
were flagged for being hard and mixing them in would understate the labels while
excluding them would overstate them. Second, and more consequentially: every model's
saved per-item test scores are re-scored against both label sets on identical rows using
the frozen thresholds, with a bootstrap CI on the difference, and the model ranking under
each label set is printed. Nothing is re-tuned — the question is how the frozen models
score under corrected truth. The protocol, and how each possible outcome should be
reported, is set out in `docs/label_verification.md`.

**Result: a second annotator, not a human one.** The human pass described above is
built but was not run. What *was* run is the same protocol with a different LLM as the
second annotator: all 200 test reviews were re-labelled by a second, different LLM reading the same
codebook, with no access to the drafts and without the sampling stratum, under annotator
id `llm-blind` (`scripts/second_annotator.py`, `make sagree`). Agreement with the
drafts:

| label | % agreement | Cohen's kappa | 95% CI (10k bootstrap) | draft positives | second-pass positives |
|---|---|---|---|---|---|
| `perf` | 98.5% | **0.964** | [0.919, 1.000] | 61 (30.5%) | 60 (30.0%) |
| `story` | 99.0% | **0.976** | [0.938, 1.000] | 57 (28.5%) | 59 (29.5%) |

Both labels are identical on 195 of 200 reviews (97.5%), and neither annotator shows a
systematic skew — the confusions are 2 vs 1 on `perf` and 0 vs 2 on `story`, so neither
pass over-calls a label relative to the other.

**This is weaker evidence than it looks, and it is not human verification.** Both
annotators are LLMs. Agreement that high is consistent with two different
explanations — the codebook is explicit enough to pin the decisions down, or the two
models share the same priors about what counts as a complaint — and this experiment
cannot separate them. Consequence 2 of the disclosure above therefore stands unchanged: a
transformer that reads text the way both annotators did can still agree with the labels
for the same wrong reason. A kappa this high between two humans would license much
stronger claims than it does here.

**What it does establish**, which is narrower but still worth having: the labels are not
arbitrary. A second labeller working only from the written codebook reproduces 97.5% of
them, which means the codebook, not unstated case-by-case judgement, is carrying the
decisions — and that is a property of the *documentation* that a reader can check. It
also localises the ambiguity. Kappa on `story` falls to 0.74 on the 11 reviews the draft
pass flagged `BORDERLINE`, against 0.99 on the other 189, so the flags mark genuinely
contested items rather than being decorative.

**The consequence for §4: none.** Re-scoring every frozen model on the same 200 rows with
the same thresholds, changing only which label set is treated as ground truth:

| model | macro-F1 (drafts) | macro-F1 (second pass) | delta | 95% CI of delta |
|---|---|---|---|---|
| TF-IDF + logreg | 0.583 | 0.592 | +0.009 | [−0.009, +0.033] |
| frozen MiniLM + logreg | 0.531 | 0.535 | +0.004 | [−0.020, +0.031] |
| DistilBERT | 0.668 | 0.674 | +0.006 | [−0.010, +0.024] |
| per-label best | 0.727 | 0.724 | −0.003 | [−0.022, +0.016] |

Every delta is under 0.01 with a CI containing zero, and the model ranking is identical
under both label sets. So the results in §4 do not depend on which of the two annotators
is believed, and the 0.80 target is missed by a margin far larger than any plausible
label disagreement.

**One draft label is wrong.** Of the five disagreements, `741f72eea7a6` (The Callisto
Protocol, "the graphics were a bit buggy in some parts") is labelled `perf`=1 in the
drafts, but the codebook explicitly excludes purely cosmetic bugs that do not stop play;
the second annotator's 0 follows the rule and the draft does not. Two more are genuine
rule ambiguities (forced upscaling plus an unreliable dodge; vaguely-named "issues"),
one is a case where the draft follows the gameplay-versus-narrative pacing rule more
closely than the second pass does, and the fifth was already flagged `BORDERLINE`.

**The wrong label was not corrected.** Editing a test label after the models have been
scored on it is fitting the test set, which is the one thing the single-scoring protocol
in §2c exists to prevent. One error in 200 shifts macro-F1 by less than the bootstrap CIs
in §4.1 already carry, and it is recorded here instead.

### 2c. Evaluation design

**Metrics** (`src/evaluate.py`, one harness used by every model): macro-F1 over the two
labels (primary), per-label precision / recall / F1 / support, and exact-match accuracy
(both labels correct on the same review). Everything is also computed on the `random`
stratum alone.

**Target set in the proposal:** macro-F1 >= 0.80 with precision >= 0.80 on both labels.

**Thresholds** are tuned per label to maximise F1 subject to precision >= 0.80, for the
reason given in §1b. If no threshold reaches the floor, the best-F1 threshold is used
and flagged.

**Splits are game-disjoint.** Train and val share no game; the 7 test games appear in
neither.

| split | n | games | `perf` | `story` | both | neither |
|---|---|---|---|---|---|---|
| train | 1,157 | 9 | 395 (34%) | 234 (20%) | 53 | 581 |
| val | 343 | 3 | 110 (32%) | 67 (20%) | 24 | 190 |
| test | 200 | 7 | 61 (30%) | 57 (28%) | 13 | 95 |

This is not a formality. Complaints cluster hard by title: 88 of 143 Dragon Age: The
Veilguard reviews carry `story` against 1 of 137 for Cities: Skylines II, while 73 of
those 137 Cities reviews carry `perf` against 8 of 74 for ELDEN RING. A random row split
would let a model score well by learning which game it is reading about.

**Where selection happens.** Hyperparameters, epoch count and both thresholds are chosen
on **out-of-fold predictions over train+val with folds grouped by game** — not on the
val split. This was a correction made mid-project: with 67 `story` positives in val, the
precision >= 0.80 region of its PR curve rests on about six reviews, and tuning there
picked a threshold of 0.94 that cost almost all recall (test `story` F1 0.24). Grouped
5-fold OOF over all 1,500 rows gives ~300 `story` positives to estimate precision from,
picked 0.74, and held up on test (`story` F1 0.50 for the same model). The val split is
still reported as a single-fold check.

**The test split was scored once per model**, with thresholds frozen. No number in §4
was used to choose anything, with one labelled exception in §4.5.

## 3. Development

### 3a. Pipeline

`src/steam_api.py` → `src/scrape.py` (cursor pagination, retries) → `src/dedupe.py` →
`src/sample.py` (stratified pools) → annotation (`annotate/index.html`, a keyboard-driven
labelling tool with per-item notes and resumable local storage) → `src/build_splits.py`
(merges annotator CSVs into gold labels, holds out unresolved disagreements, writes the
game-disjoint splits) → the three model scripts → `scripts/compare_models.py`.
`scripts/smoke_offline.py` runs the entire chain on synthetic data with no network,
which is how the wiring was tested.

Val games are chosen by searching game subsets for one close to 20% of rows *and* close
to corpus label prevalence, with at least three games so no single title dominates
(`select_val_games`). A first version picked by volume alone and landed on the two most
lopsided titles in the corpus; thresholds tuned on that val set did not transfer.

### 3b. Varying the design decisions

**Baseline ablations**, each changing one thing, all scored on grouped-by-game OOF over
train+val so nothing touches test (`scripts/ablations.py`):

| setting | OOF macro-F1 | `perf` F1 | `story` F1 | Δ |
|---|---|---|---|---|
| **chosen: word 1-2 + char_wb 3-5, C=4, class-balanced** | **0.592** | 0.670 | 0.512 | — |
| C=16 (weaker regularisation) | 0.591 | 0.670 | 0.512 | −0.000 |
| char 2-6 grams instead of 3-5 | 0.591 | 0.684 | 0.499 | −0.000 |
| min_df=1 (keep hapax terms) | 0.587 | 0.673 | 0.501 | −0.005 |
| char n-grams only | 0.582 | 0.687 | 0.478 | −0.009 |
| no sublinear tf | 0.562 | 0.664 | 0.461 | −0.029 |
| no class weighting | 0.561 | 0.656 | 0.467 | −0.030 |
| word unigrams only | 0.544 | 0.619 | 0.469 | −0.047 |
| word n-grams only (no char) | 0.535 | 0.627 | 0.442 | −0.057 |
| C=0.5 (stronger regularisation) | 0.531 | 0.637 | 0.425 | −0.060 |

The character n-grams carry the baseline: dropping them costs 0.057, while dropping the
word features costs only 0.009. That is a statement about the corpus — Steam reviews are
typo-dense and inconsistently spelled (`unoptimised`/`unoptimized`/`unoptomized`), and
sub-word features absorb that. Class weighting and sublinear term frequency each buy
about 0.03, both for the same reason: the labels are minority classes and review length
varies by two orders of magnitude.

**DistilBERT.** `distilbert-base-uncased`, lr 2e-5, batch 16, OneCycleLR with linear
anneal and 10% warmup, `pos_weight` per label clipped to [1, 10], gradient clipping at
1.0, seed 441. The epoch count is selected on OOF, not fixed: 0.033 → 0.548 → 0.651 →
0.655 for 1 → 4 epochs. One epoch cannot meet the precision floor at any threshold; the
curve is flat between 3 and 4, so 4 is a plateau rather than a peak.

**Truncation ablation.** 12% of the labelled reviews (17% of the test set, which runs
longer) exceed a 320-wordpiece window, and during annotation the complaint was
repeatedly the *last* sentence of an otherwise positive review ("...one of my favourite
games of all time. That EA abandoned it with horrible traversal stutter is criminal").
That argued for truncating **head+tail** — 159 wordpieces from each end — rather than
head-only. Running both end to end shows why an ablation has to be measured on the rows
it can affect:

| | OOF macro-F1 | test, all 200 | test, the 34 long reviews | test, the 166 short ones |
|---|---|---|---|---|
| head+tail | 0.655 | 0.668 | **0.644** | 0.668 |
| head-only | **0.673** | **0.670** | 0.528 | **0.717** |

On the full test set the two are indistinguishable, and on OOF head-only is marginally
ahead — **so the design choice is not supported by the headline numbers.** On the 34
reviews that are actually truncated it is: head+tail is 0.116 macro-F1 better, almost
all of it `story` (0.762 vs 0.579), and McNemar on `story` over that subset is 7 reviews
to 1 (p=0.070 — suggestive, not significant at n=34). The whole-set comparison washes
this out because 83% of test reviews fit in the window untouched.

Two honest caveats. The short-review columns differ by 0.05 macro-F1 even though
truncation cannot touch those rows at all, which is a **direct measurement of
run-to-run noise** between two fine-tunes — and it is of the same order as the long-row
effect, so this ablation is suggestive rather than conclusive. And on the selection
metric (OOF) head-only would have been chosen; head+tail is kept because the mechanism
is specific and the subset evidence points the right way, which is a judgement call and
is recorded as one.

**Each run is 7 fine-tunes**: 5 grouped OOF folds that choose the epoch count and both
thresholds, 1 train-only run scored on the held-out val games, and 1 refit on train+val
that scores test once. 33 minutes on Apple MPS.

## 4. Results

### 4.1 Test set (n=200, 7 unseen games)

![macro-F1 with bootstrap confidence intervals, and the baseline ablations](../reports/figures/macro_f1_and_ablations.png)

| model | macro-F1 | 95% CI | exact match | `perf` P / R / F1 | `story` P / R / F1 | macro-F1 (`random`) |
|---|---|---|---|---|---|---|
| TF-IDF + logreg (C=4) | 0.583 | [0.494, 0.663] | 0.670 | 0.83 / 0.56 / 0.67 | 0.78 / 0.37 / 0.50 | 0.636 |
| frozen MiniLM + logreg (C=1) | 0.531 | [0.445, 0.610] | 0.640 | 0.75 / 0.71 / **0.73** | 0.80 / 0.21 / 0.33 | 0.543 |
| DistilBERT (4 epochs) | 0.668 | [0.587, 0.741] | 0.720 | **0.85** / 0.47 / 0.61 | 0.73 / 0.72 / **0.73** | 0.676 |
| **per-label best, chosen on OOF** | **0.727** | [0.655, 0.791] | **0.730** | 0.75 / 0.71 / 0.73 | 0.73 / 0.72 / 0.73 | **0.755** |

**The target was macro-F1 >= 0.80 with precision >= 0.80 on both labels. No
configuration reaches it.** The best is 0.073 short on macro-F1, and neither of its
precisions clears the floor (0.75 and 0.73). DistilBERT is the only model to clear 0.80
on a label (`perf`, 0.85), and it does so by giving up half the recall.

### 4.2 Which differences are real (significance)

Paired tests on the same 200 reviews, at each model's frozen threshold
(`scripts/significance.py`): **McNemar's exact test** on per-label correctness —
exact binomial rather than the chi-square approximation, because the discordant counts
are small — and a **10,000-draw bootstrap** over reviews for macro-F1 intervals, since
F1 has no closed-form standard error.

| comparison | `perf` (b/c, p) | `story` (b/c, p) | macro-F1 difference, 95% CI |
|---|---|---|---|
| per-label best vs TF-IDF | 18/16, p=0.86 | 27/16, p=0.13 | **+0.144 [+0.046, +0.244]** |
| per-label best vs MiniLM | 0/0, p=1.00 | 29/12, **p=0.012** | **+0.196 [+0.125, +0.270]** |
| DistilBERT vs MiniLM | 17/22, p=0.52 | 29/12, **p=0.012** | **+0.137 [+0.041, +0.232]** |
| DistilBERT vs TF-IDF | 15/18, p=0.73 | 27/16, p=0.13 | +0.085 [−0.018, +0.190] |
| per-label best vs DistilBERT | 22/17, p=0.52 | 0/0, p=1.00 | +0.059 [−0.006, +0.128] |
| TF-IDF vs MiniLM | 16/18, p=0.86 | 15/9, p=0.31 | +0.052 [−0.051, +0.156] |

**This is the most important table in the report, and it is partly a negative result.**

1. **The headline comparison — fine-tuned DistilBERT against the TF-IDF baseline — is
   not statistically significant at n=200.** The macro-F1 gain of +0.085 has a 95%
   interval of [−0.018, +0.190], which contains zero, and McNemar on `story` gives
   p=0.13. The point estimates favour DistilBERT on `story` by a wide margin, but 200
   test reviews cannot resolve it. Reporting this as "DistilBERT beats the baseline"
   would not be supported by the evidence collected.
2. **What *is* significant:** the per-label combination beats both TF-IDF (+0.144) and
   MiniLM (+0.196) with intervals clear of zero, and DistilBERT beats MiniLM on `story`
   (29 reviews to 12, p=0.012). Fine-tuning versus frozen embeddings for story
   understanding is the one model-level claim this evaluation can actually support.
3. **The intervals are ±0.07 wide.** That is the real finding behind the other two: a
   200-review test set is underpowered for separating models this close together. How
   underpowered is measurable — resample test sets of size *n* from the errors actually
   observed and count how often the 95% interval for the DistilBERT−TF-IDF difference
   excludes zero (`scripts/significance.py --power`):

   | test reviews | 200 | 300 | 400 | 600 | 800 | 1200 |
   |---|---|---|---|---|---|---|
   | chance of resolving the difference | 37% | 51% | 65% | 81% | 94% | 97% |

   So **the test set would need to be about three times larger** — roughly 600 reviews
   for 80% power, 800 for 90% — to call a difference of this size. Annotating 400 more
   test reviews would do more for the conclusions of this project than any architecture
   change in §3b.

### 4.3 Where the gain actually is

![precision-recall curves per label](../reports/figures/pr_curves.png)

The PR curves separate the two labels cleanly. On `perf` all three models sit almost on
top of each other; on `story` DistilBERT's curve dominates across the whole range. The
frozen operating points (dots) sit at or below the 0.80 floor, which is the constraint
doing its work.

`story` F1 goes 0.50 → 0.73 and recall 0.37 → 0.72 at comparable precision. The reviews
DistilBERT newly catches are mixed ones where a short verdict sits inside a long body of
other material: "the characters are one dimensional cliches stolen from a variety of sci
fi movies" in a review otherwise about combat; "dlc just sucks cuz of the ending added is
just pointless" in a sentence that opens by calling the story good.

`perf` F1 goes the *other* way for DistilBERT, 0.67 → 0.61, while the model gets better
by every threshold-free measure:

| | TF-IDF | frozen MiniLM | DistilBERT |
|---|---|---|---|
| `perf` average precision | 0.815 | 0.819 | **0.819** |
| `perf` ROC-AUC | 0.889 | 0.874 | **0.906** |
| `story` average precision | 0.748 | 0.652 | **0.842** |
| `story` ROC-AUC | 0.894 | 0.824 | **0.915** |

The `perf` F1 drop is a **threshold-transfer loss**: the threshold satisfying precision
>= 0.80 out-of-fold (0.81) sits too high for the refit model's score distribution, so it
fires `perf` on only 34 of 200 test reviews and misses lexically obvious cases ("this is
a stuttery mess. It's unplayable for me"). MiniLM's linear head does not have this
problem — its OOF threshold of 0.61 transfers and holds recall at 0.71 — but it pays with
precision below the floor (0.75 on test against 0.805 out-of-fold).

### 4.4 The two labels want different models

`perf` and `story` are independent classifiers, so nothing requires one model to serve
both — and on OOF they disagree about which model is best:

| OOF F1 | TF-IDF | frozen MiniLM | DistilBERT |
|---|---|---|---|
| `perf` | 0.671 | **0.697** | 0.626 |
| `story` | 0.512 | 0.475 | **0.683** |

Taking each label's OOF winner — MiniLM for `perf`, DistilBERT for `story` — gives the
best result in §4.1, and it is the only configuration whose advantage over the baseline
is significant. The choice was made on OOF and only the resulting pair was scored on
test (`scripts/per_label_select.py` prints the OOF table it decided from).

The split is interpretable. `perf` is a label about vocabulary — crashes, fps, stutter,
loading — and a frozen sentence embedding with a well-calibrated linear head handles it
better than a fine-tune splitting capacity across both labels. `story` requires reading
what a sentence *does* with the word "story", and only fine-tuning delivers that.
MiniLM's `story` ranking is the weakest of the three (AP 0.652), so this is a
representation limit, not a threshold artefact: a mean-pooled sentence vector records
that a review discusses the story, not whether it is faulting it.

### 4.5 Error analysis

Of 200 test reviews: TF-IDF gets 66 wrong, DistilBERT 56, the per-label pair 54, and 32
are wrong in both single models — they fail differently rather than one dominating.

| | TF-IDF | DistilBERT | per-label best |
|---|---|---|---|
| `perf` wrong | 34 (27 missed, 7 false alarms) | 37 (32 missed, 5 false alarms) | 32 (18 missed, 14 false alarms) |
| `story` wrong | 42 (36 missed, 6 false alarms) | 31 (16 missed, 15 false alarms) | 31 (16 missed, 15 false alarms) |

Every model is recall-limited by construction — the precision floor buys precision with
recall. What survives in the best configuration:

- **`perf` misses where the complaint is subordinate to praise.** "One of my favourite
  games of all time ... That EA abandoned the game with horrible traversal stutter."
- **`perf` misses compressed multi-complaint reviews.** "Bad optimization, bad writing,
  boring world" — three labels in six words, no elaboration to key on.
- **`story` false alarms on neutral story discussion.** "The story is ok. The music is
  also ok" and "we had a lot of fun playing through the story solo and duo" both get
  flagged. This is the §2a keyword confusion surviving at a lower rate, and it is the
  largest single source of remaining `story` error (15 of 31).

**Reported for completeness, not used as an operating point:** tuning thresholds on the
test set itself would give DistilBERT `perf` F1 0.660 and `story` F1 0.729, a macro-F1
of 0.695 — +0.027. That is an upper bound on what better threshold selection could
recover, and it says the remaining gap to 0.80 is not a threshold problem.

### 4.6 What did not work

- **Tuning thresholds on the val split** (§2c). Cost `story` F1 0.26 on test.
- **Quantile-matching the threshold across the refit.** The OOF threshold is estimated
  from models trained on 4/5 of the data while the deployed model sees all of it and is
  more confident. The natural fix — map the OOF threshold to the positive rate it
  implies, then read that rate off the final model's scores — makes both labels
  substantially worse (test `perf` F1 0.667 → 0.475), because the final model's scores on
  its own training rows are in-sample and pushed to the extremes. There is no
  out-of-sample score for the final model by construction, so the raw threshold is kept
  and the loss is reported rather than tuned away.
- **More epochs** (§3b): flat after 3.

### 4.7 Conclusions

1. **The application is feasible but not yet at the precision it needs.** 0.727 macro-F1
   with precisions in the mid-0.70s is a usable prototype for the "show me the
   performance complaints" filter, not for a headline statistic a buyer would trust.
2. **Fine-tuning is what buys story understanding** — the one significant model-level
   finding. Frozen embeddings do not substitute for it: MiniLM is the *worst* model on
   `story` while being the best on `perf`.
3. **The labels should not share a model.** Running each label's own best model is the
   only configuration that significantly beats the baseline.
4. **The binding constraint is data, not architecture.** The precision floor is hard to
   satisfy because precision at the top of the ranking is estimated from a few dozen
   reviews; the test set is too small to separate close models; and the labels are
   LLM-drafted. All three point the same way.

## 5. Administrative

### Limitations

1. **Drafted labels** (§2b disclosure) — the most important limitation. The ceiling is
   agreement with one labeller's reading of the codebook.
2. **1,500 training rows and a 200-review test set.** §4.2 quantifies the cost: the
   evaluation cannot resolve differences smaller than about 0.1 macro-F1.
3. **`story` prevalence differs between splits** — 20% train, 28% test — because the test
   games attract more narrative criticism. A real consequence of game-disjoint
   splitting, and why the `random` stratum is reported alongside.
4. **One seed per configuration.** No proper variance estimate over training runs,
   though the truncation ablation in §3b gives an incidental one: two fine-tunes that
   should be identical on 166 untruncated reviews differ by 0.05 macro-F1. Differences
   below roughly that size should not be read as real. With 200 test rows a single
   review also moves `story` F1 by about 0.01.
5. **English only, 19 games**, skewed to large recent releases chosen for complaint
   volume. Nothing here says the model transfers to small titles or other languages.

### Reproducing it

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
./.venv/bin/pip install -r requirements-gpu.txt       # torch + transformers
make verify scrape pools                               # network
make splits baseline embed distilbert perlabel compare
make ablate signif plots                               # ablations, significance, figures
```

`make smoke` runs the whole chain on synthetic data with no network.
`notebooks/distilbert_colab.ipynb` is the T4 path for the fine-tune.

Artefacts: `reports/model_comparison.csv` (§4.1), `reports/significance.json` (§4.2),
`reports/ablations_tfidf.csv` (§3b), `reports/figures/*.png`, `reports/*_test_errors.csv`
(every test review each model got wrong, with scores), `data/splits/*.csv` (the labelled
data with per-row annotator provenance).

Supporting documents: `docs/data_provenance.md` (labelling disclosure in full),
`docs/annotation_codebook.md`, `docs/label_verification.md` (blind verification protocol),
`docs/sampling.md`, `docs/results.md`,
`docs/codebook_pilot.md`.

### Code and data

- **Code:** https://github.com/rjat12/cs441-steam-complaint-classifier
- **Video:** https://drive.google.com/file/d/1mITso81_U0Pldh8XWr4QCCQWny-6DLu5/view?usp=sharing
- **Data:** https://github.com/rjat12/cs441-steam-complaint-classifier/tree/main/data —
  the labelled splits are in `data/splits/` (`train.csv`, `val.csv`, `test.csv`), the
  sampling pools in `data/pool/`, and the raw drafted annotations in
  `data/annotations/`. `data/raw/` (the 28,500-review scrape) is git-ignored and
  reproducible with `make scrape`.

### Group members and contributions

| Member | Contributed |
|---|---|
| Praveen Ramesh Jayasree | Data collection pipeline: Steam API client, cursor-paginated scraping, length filtering and MinHash deduplication. Evaluation harness, precision-constrained threshold tuning, McNemar and bootstrap significance testing, and the power analysis. |
| Adithyaa Veerabathiran Seran | Annotation: wrote the codebook and ran the 30-item pilot, then ran and supervised the LLM drafting pass over all 1,700 reviews. Built the blind second-annotator protocol and the Cohen's kappa agreement analysis. |
| Sree Vinay Ravuru | Stratified sampling design and the annotation pools. TF-IDF baseline, the ten-configuration ablation sweep, and the frozen MiniLM embedding model. Results figures. |
| Saravanan Rajendran | DistilBERT fine-tuning, including the out-of-fold epoch selection and the head+tail truncation experiment. Per-label model selection. Slides and video. |

Report written jointly, with all four reviewing the final draft. Contribution was roughly
equal.

### Acknowledgements

- Review text is user-generated content from Steam, retrieved from Valve's public review
  endpoint and used here for non-commercial coursework. No account data or personally
  identifying information was collected.
- Model weights: `distilbert-base-uncased` and `sentence-transformers/all-MiniLM-L6-v2`
  via Hugging Face.
- The proposal review raised the story-prevalence problem, the two-annotator agreement
  requirement, and the frozen-embedding middle point; §2b, §2c and §4.4 respond to those
  directly.
- **AI assistance.** An AI coding assistant was used across the project: to select the
  validation hyperparameters for all three approaches (the TF-IDF ablation sweep, the
  frozen MiniLM setup, and DistilBERT's out-of-fold epoch and threshold selection), to
  produce the result tables and figures in §4, to write and debug the pipeline code, and
  to draft every label in the 1,700-review set under the written codebook (§2b and
  `docs/data_provenance.md` give that disclosure in full). The presentation slides and
  the narration script were prepared with AI assistance, as permitted for the 4-credit
  section. Every number reported here comes from running the committed code on the
  committed data.
