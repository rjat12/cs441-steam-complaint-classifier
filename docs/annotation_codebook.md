# Annotation codebook

Two **independent** binary labels per review. A review may get neither, one, or both.
Judge only what the reviewer asserts about *this* game.

## `perf` — performance complaint

Label 1 when the reviewer reports the game running badly or being technically unstable:

- frame rate: low fps, drops, unstable frametimes, "slideshow", "choppy"
- stutter / hitching / traversal stutter / shader compilation stutter
- crashes, hard freezes, hangs, blue screens, driver-level failures
- long or broken loading, streaming hitches, texture pop-in that they call a problem
- memory or VRAM exhaustion, leaks requiring restarts
- "unoptimised" / "unplayable" used in a *technical* sense
- the game not running on hardware that should handle it

Label 0 when:

- performance is praised, or explicitly denied as a problem — **"I haven't had a single
  crash"**, "runs great on my 1070", "zero stutter". Negation is the main thing the
  keyword baseline gets wrong, so get it right here.
- performance was bad *for other people* / at launch and the reviewer says it is fine now
  (if they say it is *still* bad for them, label 1)
- the complaint is about design, not execution: bad UI, bad controls, difficulty, balance,
  microtransactions, DRM, price, art style
- purely cosmetic or logic bugs with no stated impact on running the game (a floating
  NPC, a quest flag not firing). Crashes and freezes are always `perf`.

## `story` — story complaint

Label 1 when the reviewer expresses dissatisfaction with the narrative:

- plot: incoherent, predictable, unfinished, retconned
- writing and dialogue quality; voice acting criticised *as writing*
- characters: flat, unlikeable, unmotivated, wasted
- the ending: rushed, unearned, undoes earlier setup
- narrative pacing: filler, padding, sagging middle, "third act falls apart"
- quest or mission *writing* (not quest *mechanics*)

Label 0 when:

- the story is praised, or the reviewer says the story is the one good part
- the complaint is about gameplay systems, graphics, performance, price, or the publisher
- they only *summarise* the plot without evaluating it
- they say they skipped the story / don't care about it, with no criticism of it

## Hard cases

| Review | perf | story |
|---|---|---|
| "I experienced no crashes at all, but the writing is a mess." | 0 | 1 |
| "Runs like a dream. Shame the ending is garbage." | 0 | 1 |
| "20 fps in the city and the plot goes nowhere." | 1 | 1 |
| "Great game, played 200 hours." | 0 | 0 |
| "Performance was awful at launch, fixed now, story still great." | 0 | 0 |
| "Still stutters after three patches." | 1 | 0 |
| "The quests are buggy — flags don't fire, so I can't finish act 2." | 0 | 0 |
| "Crashes every time I open the map." | 1 | 0 |
| "Writing is fine but combat is boring." | 0 | 0 |
| "Unoptimised garbage, don't buy." | 1 | 0 |

Sarcasm counts as a complaint when the negative intent is clear
("runs *great* — if you enjoy 15 fps" → `perf` = 1).

## Procedure

1. Both annotators label the **same first 200 items** of `train_val_pool.jsonl`
   (use the "limit to first N" box in `annotate/index.html`), independently.
2. Run `python -m src.agreement` → report Cohen's kappa per label.
   Target kappa >= 0.70 before splitting the remaining work. If a label falls short,
   tighten the rules above, record what changed, and re-label that subset.
3. Adjudicate every disagreement and every `unsure` into
   `data/annotations/adjudicated.csv` (`item_id,perf,story`). Items left unresolved are
   held out of the dataset, not silently dropped — `build_splits` reports them.
4. Split the remaining items between annotators; label the test pool the same way,
   **before** any model is run on it.
