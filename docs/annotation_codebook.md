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
- **lore and worldbuilding**: contradictions, retcons, a setting that does not hold
  together. The keyword seeds already treat lore as narrative, and reviewers do too.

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

**A bare "it's buggy" counts as `perf`.** "Still buggy as a cheap motel, but fun!" and
"it has some annoying bugs" name no specific failure, but they do assert the game is
technically unstable, which is what the label is for. Only go to 0 when the reviewer
makes clear the bugs are cosmetic ("sometimes your character model disappears").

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
| "Voice acting is bad, but the story itself is fine." | 0 | 0 |
| "Bad voice acting and the plot goes nowhere." | 0 | 1 |
| "It crashed every 10 minutes — turned out to be XeSS. Runs fine now." | 0 | 0 |
| "Terribly optimised mess of a port, but one setting fixes it." | 1 | 0 |
| "Awful at launch, mostly fixed, still feels a bit unfinished." | 1 | 0 |
| "Quests are lame." | 0 | 0 |
| "The side quests are all fetch quests you have to run back and forth for." | 0 | 0 |
| "Boring story missions and radiant filler quests." | 0 | 1 |
| "Too much talking. Six hours in and I just want to shoot something." | 0 | 0 |
| "The NPCs are braindead idiots." | 0 | 0 |
| "Companions get stuck floating in the air and block the door." | 1 | 0 |
| "Error authenticating with Rockstar services every time I start it." | 1 | 0 |
| "I lost access to my old Social Club email and support won't verify me." | 0 | 0 |
| "Road building sometimes gives visual glitches. Performance is fine." | 0 | 0 |
| "The main story is way too short." | 0 | 1 |
| "The missions are bland: fly from A to B, then to C, then back to A." | 0 | 0 |
| "10/10 if you have the specs to run it (you wont)." | 1 | 0 |
| "You need a fat card to run it proper. My 4080 keeps up fine." | 0 | 0 |
| "Excellent remake. Too bad V-sync isn't working." | 1 | 0 |
| "Only one bug in my whole playthrough, and it scared me more than the monsters." | 0 | 0 |

Sarcasm counts as a complaint when the negative intent is clear
("runs *great* — if you enjoy 15 fps" → `perf` = 1).

**Voice acting on its own is not a `story` complaint.** Line delivery is the
performance of the writing, not the writing. "Bad voice acting" alone → `story` = 0;
it counts only when the review also faults the writing, plot, characters or pacing.
This came up 4 times in the first 580 items, so it is worth being explicit about.

**A technical problem the reviewer solved themselves is not a `perf` complaint**
when they report it neutrally and say it now runs fine — the review no longer asserts
the game performs badly. It *is* a complaint when the review passes a negative
judgement on performance even while giving a workaround ("terribly optimised mess of a
port, but one setting fixes it" → `perf` = 1), or when any part of the problem is
described as still present ("mostly fixed", "still feels unfinished" → `perf` = 1).

**Quests: content, not form.** A complaint about quests is `story` only when it faults
their narrative content — writing, plot, characters, meaning ("boring story missions",
"meaningless side quest lines", "the plot goes nowhere"). A complaint about their form —
fetch structure, repetition, tedium, gating, length — is gameplay, so `story` = 0. An
unspecific "the quests are lame" does not name a narrative fault, so it is 0 too.

**"Too much story" is not a story complaint.** Reviews that fault a game for being a
movie, for too much dialogue, or for a slow talky opening are complaining about the
balance of narrative and gameplay, not about the narrative's quality: `story` = 0. A
review that faults the *story's own* pacing ("the second act drags", "absurdly long to
the point of boredom", "the remake's pacing is worse than the original's") is `story` = 1.
This split was applied consistently from item 428 onward; the three reviews it turns on
are worth putting to the second annotator, since the opposite reading is defensible.

**AI: stupid vs broken.** NPCs behaving stupidly (bad pathing choices, dumb combat
decisions, lifeless crowds) is simulation quality, so `perf` = 0. NPCs that break —
stuck in geometry, frozen until the game catches up, floating, blocking a required
door — are bugs, so `perf` = 1.

**Launchers: the game failing vs the account failing.** A third-party launcher or
online service that stops the game starting — an authentication error on every launch,
a connect screen it never leaves, a launcher that refuses to start the game after the
reviewer has reinstalled and cleared caches — is `perf` = 1: the reviewer reports they
cannot play. A reviewer locked out of their *own* account (lost the email on an old
Social Club login, 2FA on a device they no longer have, support never answering) is
`perf` = 0: nothing is reported as malfunctioning, and the mandatory-launcher gripe
on its own is a DRM complaint, which this label does not cover. Four reviews in the
first 1,300 items turn on this split.

**"You need a good PC" is a requirement, not a complaint.** A review that states the
game is demanding and leaves it there ("you need a fat card to run it proper", "if you
don't have a high spec PC, save yourself the time") is reporting a system requirement,
not asserting the game runs badly: `perf` = 0. It flips to 1 when the review says it
runs badly on hardware that should cope ("my 4090 is working way too hard for what it
renders"), or when the demands are named as absurd rather than stated as fact ("10/10 if
you have the specs to run it — you won't"). Six reviews across the two pools turn on
this, and the line between "demanding" and "absurdly demanding" is a judgement call, so
these carry a `BORDERLINE` note.

**"Too short" is a story complaint; "A to B to C" is not.** A review that faults the
main story's *length or scope* ("the main story is way too short", "so little main
story here") asserts a shortcoming in the narrative, so `story` = 1. A review that
faults missions for being structurally repetitive ("fly from A to B then back to A")
is describing quest form, so `story` = 0 — the same split as the quests rule above.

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
