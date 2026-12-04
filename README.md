# Steam review complaint classifier — CS441 project

Given the text of a Steam review, predict two independent binary labels:

- **`perf`** — the review contains a *performance* complaint
- **`story`** — the review contains a *story* complaint

A review can have neither, one, or both. The app-facing output is
*performance / story / both / neither*, from two sigmoid scores plus per-label thresholds.

**Target** (from the proposal): macro-F1 >= 0.80 across the two labels, with
precision >= 0.80 on each. Precision is constrained first — calling a neutral or
positive review a complaint is the failure that misleads a user.

## Models compared

| | what it is | where it runs |
|---|---|---|
| baseline | TF-IDF (word 1-2 grams + char 3-5 grams) → one logistic regression per label | locally, CPU, seconds |
| middle point | frozen MiniLM sentence embeddings → logistic regression per label | locally, CPU, ~1 min |
| proposed | fine-tuned DistilBERT, 2 sigmoid outputs, `BCEWithLogitsLoss` | locally on MPS, 33 min (or a T4) |

All three are scored by the same harness (`src/evaluate.py`): hyperparameters, epoch
count and both thresholds are chosen on **grouped-by-game out-of-fold predictions over
train+val**, and the **test split is scored exactly once**
with those frozen thresholds.

## Setup

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
```

macOS system Python 3.9 is enough for the whole pipeline. `torch` and `transformers`
do install on it after all, and DistilBERT fine-tunes on Apple MPS in 33 minutes (measured, M-series, 7 fine-tunes):

```bash
./.venv/bin/pip install -r requirements-gpu.txt   # torch + transformers
```

A T4 should do the same run in roughly half that, so `notebooks/distilbert_colab.ipynb` is still
there for the GPU path the proposal review expected.

## Workflow

```bash
./.venv/bin/python -m src.verify_games              # appids resolve, splits disjoint
./.venv/bin/python -m src.scrape                    # -> data/raw/<appid>.jsonl
./.venv/bin/python -m src.sample --split train_val  # -> data/pool/train_val_pool.{csv,jsonl}
./.venv/bin/python -m src.sample --split test       # -> data/pool/test_pool.{csv,jsonl}
```

Then annotate — open `annotate/index.html` in a browser, enter an annotator ID, load the
pool `.jsonl`, label with `P` / `S` / `0` / `U` and `Enter`, export the CSV into
`data/annotations/`. Progress is saved in the browser as you go, so you can stop and
come back. Read `docs/annotation_codebook.md` first; it has the hard cases.

```bash
./.venv/bin/python -m src.agreement                 # Cohen's kappa + disagreement list
./.venv/bin/python -m src.build_splits              # -> data/splits/{train,val,test}.csv
./.venv/bin/python -m src.baseline_tfidf            # baseline + reports/tfidf_logreg.json
```

```bash
./.venv/bin/python -m src.distilbert_train          # -> reports/distilbert.json
```

```bash
./.venv/bin/python -m src.embed_linear              # MiniLM middle point (optional)
./.venv/bin/python scripts/per_label_select.py      # best model per label, chosen on OOF
./.venv/bin/python scripts/ablations.py             # design-decision ablations (OOF)
./.venv/bin/python scripts/significance.py --power  # McNemar + bootstrap CIs
./.venv/bin/python scripts/plots.py                 # -> reports/figures/*.png
./.venv/bin/python scripts/compare_models.py        # -> reports/model_comparison.csv
```

The DistilBERT run is 7 fine-tunes: 5 grouped-by-game OOF folds that choose the epoch count and
both thresholds, 1 train-only run scored on the held-out val games, and 1 refit on
train+val that scores test once. For the GPU path instead, `python
scripts/make_colab_bundle.py` and upload the zip in `notebooks/distilbert_colab.ipynb`.

Offline check of the whole chain, on synthetic data, no network:

```bash
./.venv/bin/python scripts/smoke_offline.py /tmp/cs441_smoke
```

## Layout

```
config/games.yaml      19 games, train/val and test lists kept disjoint
src/steam_api.py       Steam review endpoint (cursor pagination, retries)
src/scrape.py          raw pull per game
src/dedupe.py          exact + MinHash near-duplicate removal
src/labels.py          label space + keyword seeds (SAMPLING ONLY, never features)
src/sample.py          stratified annotation pools, balanced by game and by recommended
annotate/index.html    local two-label annotation UI, keyboard-driven
src/agreement.py       inter-annotator agreement, routes conflicts to adjudication
src/build_splits.py    gold labels + game-disjoint train/val/test
src/evaluate.py        the one metric harness every model uses
src/baseline_tfidf.py  TF-IDF + logistic regression
src/embed_linear.py    frozen embeddings + logistic regression
src/distilbert_train.py fine-tuned DistilBERT
docs/                  annotation codebook, sampling + provenance + limitations
```

## What the reviewer asked for, and where it lives

- *"make sure the sampling yields enough positives for each label"* →
  stratified pools (`src/sample.py`), with metrics also reported on the random stratum
  alone so prevalence is not misrepresented (`docs/sampling.md`)
- *"have two people label a subset and report agreement"* → the annotation UI's
  "first N items" mode + `src/agreement.py` (Cohen's kappa per label)
- *"a linear classifier on fixed text embeddings would be a useful middle point"* →
  `src/embed_linear.py`
- *"fine-tuning DistilBERT will require a GPU (e.g. Colab)"* →
  `notebooks/distilbert_colab.ipynb`

## Metrics reported

macro-F1 (primary) · per-label precision / recall / F1 / support · exact-match accuracy
(both labels right) · all of the above on the `random` stratum alone · per-label
thresholds and whether the precision >= 0.80 target was reachable · test-set error CSVs
for qualitative analysis.
