# Sampling and data provenance

## Source

Public English-language reviews from Steam's own review endpoint
(`/ajaxappreviews/<appid>`, the call the store page itself makes), with Steam's
off-topic ("review bombing") filter left on. No login, no personal data beyond what is
already public on the review page. Stored fields: review text, recommended/not,
timestamp, playtime at review, and ids — see `src/scrape.py`.

## Game-disjoint splits

`config/games.yaml` holds two non-overlapping game lists. Train and validation are drawn
from the 12 train/val games (split **by game**, never by review, in
`src/build_splits.py`); the test set comes only from the 7 held-out games.
`src/build_splits.py` raises if a game ever appears on both sides.

Reviews are heavily game-specific — a model can learn "Cities: Skylines II" and get the
performance label right without reading the complaint. Splitting by game is what makes
the test number mean "works on a game it has never seen".

## Deduplication

Two passes in `src/dedupe.py`:

1. exact match on normalised text (lowercased, punctuation stripped)
2. near-duplicate: MinHash (64 permutations, 16 bands) over word 3-gram shingles, with an
   exact Jaccard check at 0.70 on candidate pairs

Copy-pasted review-bomb text and boilerplate templates are common on Steam and would
otherwise leak between train and test.

## Length filter (`scrape.min_chars = 40`)

Measured over the 28,500-review raw pull with `scripts/length_threshold.py`:

| chars | n | share of corpus | touches complaint vocabulary |
|---|---|---|---|
| 0-40 | 10,101 | 35.4% | 3.7% |
| 40-60 | 2,283 | 8.0% | 13.9% |
| 60-90 | 2,340 | 8.2% | 20.7% |
| 90-120 | 1,664 | 5.8% | 28.1% |
| 120-200 | 2,785 | 9.8% | 39.9% |
| 200+ | 9,327 | 32.7% | 73.4% |

A third of Steam reviews are under 40 characters and almost none of them say anything
about performance or story ("10/10", "good game", a single emote) -- those are dropped.
Above 40 characters the rate jumps sharply, and the 40-120 band holds roughly 1,250
reviews that do touch complaint vocabulary, including the terse ones the deployed app
would actually meet: "i get 15 fps", "dead fps", "full of bugs". An earlier threshold of
120 discarded all of those, which would have biased the dataset toward long-form reviews
and made the task easier than the real thing. Final filter: 40 <= chars <= 6000, keeping
64.6% of the pull.

## Stratified pools (why the sample is not uniform)

The proposal review flagged that story complaints are rare, so a uniform 200-review test
set could contain too few positives to measure precision at all. Each pool is therefore
drawn in three strata, recorded in the `stratum` column:

| stratum | how it is drawn | purpose |
|---|---|---|
| `random` | uniform from the deduplicated corpus | unbiased prevalence estimate |
| `perf_seed` | reviews matching high-recall performance keywords | guarantees `perf` positives |
| `story_seed` | reviews matching high-recall story keywords | guarantees `story` positives |

Within every stratum the draw is balanced across games and across
recommended / not-recommended.

Three things keep this honest:

- The keyword lists (`src/labels.py`) are **only** a sampling device. They are never
  features and never labels; every item in every stratum is read and labelled by hand,
  and a seeded review very often turns out to be label 0 (that is the point — "no
  crashes at all" matches the `perf` seeds).
- The seeds are deliberately high-recall and low-precision, so the seeded strata are not
  a pre-filtered "easy positives" set.
- Metrics are reported twice: over the whole test set, and over the `random` stratum
  alone (`random_stratum_only` in every report). The random-stratum numbers are the ones
  that describe real-world prevalence; the full-set numbers are the ones with enough
  positives to pin down precision. Both go in the write-up, with this caveat stated.

## Reproducibility

One seed (`pools.seed`, 441) drives sampling, dedup hashing, and model training. Raw
pulls are timestamped per review, so a later re-pull can be compared against the original.
`data/raw/` is gitignored (it is large and re-fetchable); pools, annotations and splits
are committed.

## Limitations to state in the report

- English only; Steam's English reviews skew toward certain regions.
- `filter=recent` means the corpus is recent reviews, so post-patch sentiment is
  over-represented relative to a game's lifetime. For games whose performance was fixed
  after launch, perf-complaint prevalence is lower than the game's reputation suggests.
- 19 games, mostly recent AAA titles; this is not a sample of Steam as a whole.
- Seeded strata inflate label prevalence in the full test set (see above).
- Single adjudicator resolves annotator disagreements.
