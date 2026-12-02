# Codebook pilot (30 items)

Claude labelled the first 30 items of `train_val_pool.jsonl` against the first draft of
the codebook, before any human annotation began. Purpose: find rules the codebook does
not settle, while fixing them is still free.

**These are not dataset labels.** They live in `reports/codebook_pilot_claude.csv`,
outside `data/annotations/`, so `src/agreement.py` and `src/build_splits.py` never see
them. Use them as a second opinion on your own first 30, not as gold.

## Distribution

| | n | perf | story |
|---|---|---|---|
| random | 20 | 6 | 3 |
| perf_seed | 3 | 3 | 1 |
| story_seed | 7 | 1 | 4 |
| **total** | **30** | **10 (33%)** | **8 (27%)** |

both = 1, neither = 13. Small sample, but the random stratum alone would have yielded
only 3 story positives in 20 — consistent with the proposal review's warning, and with
the decision to seed.

## What the pilot changed

1. **The codebook contradicted itself on progression-blocking bugs.** The `perf`
   definition included "unplayable in a technical sense"; the hard-case table said a
   quest flag that never fires is *not* `perf`. Items 4 ("5 bugs softlocking the game,
   its unplayable") and 15 (game hangs on wake, needs a full restart) fall in the gap.
   Resolved: crashes, freezes, hangs and anything that stops the reviewer playing are
   `perf`; purely cosmetic bugs are not. The test is whether they say they could not
   keep playing.

2. **Hedged and excused negatives had no rule.** "The story is nothing great, but you
   don't play these games for the story" and "the main quests are not exactly ground
   breaking" are both real narrative criticism, softened. Resolved: they count.

3. **Generic negativity was being pulled toward `story`.** "Boring and repetitive,
   what a waste of time" and "this game is terrible" name no narrative element.
   Resolved: generic disappointment is not a story complaint, however strongly worded.

4. **Gameplay repetition is not narrative pacing.** Item 9 complains about the same
   rooms, drawers and three enemies — level design, not story.

5. **Tone is not the signal.** Item 11 recommends the game and mentions 15fps on a
   large city as a calm caveat. It still asserts the game runs badly: `perf` = 1.

6. **Off-topic reviews needed somewhere to go.** Item 8 is a political screed with no
   game content. It is correctly `neither`, but the annotator now also ticks
   `off-topic` so the write-up can report what share of Steam's own on-topic-filtered
   corpus still says nothing about the game.

## Examples worth quoting in the report

These are the cases a keyword rule gets wrong, which is the argument in proposal 2d:

- **negation** — "I've never had any performance issues" (29), "Ran fine on my
  relatively grunty PC" (10). Both match the perf seed vocabulary; both are `perf` = 0.
- **idiom** — "The writing was on the wall for Bioware" (13) matches the story seeds and
  is not about writing at all.
- **sarcasm** — "plot holes so dense that most of its volume is just empty space …
  Fascinating stuff" (22) is mock-praise and a clear story complaint.
- **indirect description** — "expect the simulation to hit very hard on the CPU past
  200k population … I'm getting 15fps" (11) never uses the word "unoptimised".
- **mixed signals in one review** — item 15 says it "runs fine performance wise" and
  then describes a hang requiring a restart.

## One item left unresolved

Item 16 (Cyberpunk, all-caps) — "EVERY SINGLE TIME I GET TO SEARCH AND DESTROY THE
STORY'S PROGRESSION COMES TO A HAULT". Either the narrative stalls there, or the mission
crashes. Marked `unsure`. Exactly the kind of item that should reach adjudication rather
than be guessed.
