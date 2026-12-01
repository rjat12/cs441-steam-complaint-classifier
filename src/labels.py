"""Label space and the keyword seeds used only for SAMPLING (never for labelling)."""
import re

LABELS = ["perf", "story"]

LABEL_LONG = {
    "perf": "performance complaint",
    "story": "story complaint",
}

# Seeds widen the annotation pool so each label has enough positives to
# measure precision. They are NOT labels and are NOT features -- see
# docs/sampling.md. Deliberately high-recall / low-precision.
PERF_SEEDS = r"""
fps|frame ?rate|framerate|frame ?time|stutter|stuttering|hitch|hitching|judder|
lag|laggy|slideshow|choppy|unplayable|unoptimi[sz]ed|optimi[sz]ation|
crash|crashes|crashing|freeze|freezes|freezing|hang|hangs|
memory ?leak|vram|gpu|cpu ?bound|bottleneck|
shader|traversal|pop ?in|texture ?pop|loading ?time|load ?times|
dlss|fsr|upscal|ray ?trac|rtx|
blue ?screen|bsod|driver|
low ?spec|high ?end|rig|
bug|bugs|buggy|glitch|glitches|broken|patch|performance
"""

STORY_SEEDS = r"""
story|storyline|plot|plotline|narrative|writing|written|script|
dialogue|dialog|voice ?acting|
character|characters|protagonist|antagonist|villain|cast|
ending|endings|finale|act ?3|act ?three|third ?act|
pacing|paced|filler|
lore|world ?building|worldbuilding|
retcon|canon|
cliche|clich|predictable|cringe|
quest|quests|side ?quest|mission ?design|
arc|arcs|motivation|
spoiler|spoilers
"""


def _compile(seed_block: str) -> "re.Pattern":
    terms = [t for t in re.split(r"\|", re.sub(r"\s*\n\s*", "", seed_block.strip())) if t]
    return re.compile(r"\b(?:" + "|".join(terms) + r")\b", re.IGNORECASE)


PERF_RE = _compile(PERF_SEEDS)
STORY_RE = _compile(STORY_SEEDS)


def seed_hits(text: str):
    """Return which seed families a review touches (sampling stratum only)."""
    return {"perf": bool(PERF_RE.search(text)), "story": bool(STORY_RE.search(text))}
