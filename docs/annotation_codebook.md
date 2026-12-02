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
- purely **cosmetic** bugs: a floating NPC, a character model vanishing, texture
  flicker — anything the reviewer reports as looking wrong rather than stopping play.

Crashes, freezes, hangs and **progression-blocking** bugs are always `perf`, even when
the reviewer calls them "bugs" rather than performance: a softlock, a quest flag that
never fires, a button prompt that stops responding, a game stuck on a loading or
connecting screen. The test is whether the reviewer says they could not keep playing.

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
- the review is only generically negative — "boring", "terrible", "a waste of time",
  "repetitive" — without naming a narrative element. Generic disappointment is not a
  story complaint, however strongly worded.
- the pacing complaint is about *gameplay* repetition (same rooms, same three enemies,
  grindy quests) rather than about the narrative

## Two rules the pilot forced

**Hedged and excused negatives still count.** "The story is nothing great, but you don't
play these games for the story" and "some of the main quests are not exactly ground
breaking" both name a narrative element as a shortcoming, so both are `story` = 1. The
reviewer softening or excusing the criticism does not remove it. What matters is whether
a shortcoming is asserted, not how forcefully.

**Tone does not matter; the assertion does.** "Expect the simulation to hit the CPU hard
past 200k population — I get 15fps on an 800k city" is reported as a calm caveat by a
reviewer who recommends the game. It is still `perf` = 1: they state it runs badly.
Equally, sarcasm and mock-praise count when the negative intent is clear.

## Hard cases

| Review | perf | story |
|---|---|---|
| "I experienced no crashes at all, but the writing is a mess." | 0 | 1 |
| "Runs like a dream. Shame the ending is garbage." | 0 | 1 |
| "20 fps in the city and the plot goes nowhere." | 1 | 1 |
| "Great game, played 200 hours." | 0 | 0 |
| "Performance was awful at launch, fixed now, story still great." | 0 | 0 |
| "Still stutters after three patches." | 1 | 0 |
| "The quests are buggy — flags don't fire, so I can't finish act 2." | 1 | 0 |
| "5 bugs softlocking the game, it's unplayable." | 1 | 0 |
| "Runs fine performance-wise, but it hangs on wake and I restart the whole game." | 1 | 0 |
| "Sometimes it glitches and your character model disappears." | 0 | 0 |
| "The story is nothing great, but you don't play these games for the story." | 0 | 1 |
| "Boring and repetitive. What a waste of time and money." | 0 | 0 |
| "The writing was on the wall for Bioware. This game is terrible." | 0 | 0 |
| "Plot holes so dense that most of its volume is empty space. Fascinating stuff." | 0 | 1 |
| "Crashes every time I open the map." | 1 | 0 |
| "Writing is fine but combat is boring." | 0 | 0 |
| "Unoptimised garbage, don't buy." | 1 | 0 |

Sarcasm counts as a complaint when the negative intent is clear
("runs *great* — if you enjoy 15 fps" → `perf` = 1).

## Off-topic reviews

A small share of sampled reviews say nothing about the game at all — political screeds,
copypasta, ASCII art. Label them `perf` = 0, `story` = 0 (which is correct: they contain
neither complaint) **and** tick `off-topic`. That flag does not change the label or
remove the item; it exists so the write-up can report what share of Steam's on-topic-
filtered reviews still carry no game content.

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
