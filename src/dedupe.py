"""Exact + near-duplicate removal.

Exact: hash of normalised text.
Near:  MinHash (64 permutations) over word 3-gram shingles, banded LSH, then an
       exact Jaccard check on candidate pairs. Copy-pasted review-bomb text and
       boilerplate ("Pros: ... Cons: ...") is extremely common on Steam, and
       leaving it in would leak between train and validation.
"""
import hashlib
import re
from collections import defaultdict

import numpy as np

NORM_RE = re.compile(r"[^a-z0-9 ]+")
WS_RE = re.compile(r"\s+")
MERSENNE = (1 << 61) - 1
NUM_PERM = 64
BANDS = 16
ROWS = NUM_PERM // BANDS


def normalise(text: str) -> str:
    text = NORM_RE.sub(" ", text.lower())
    return WS_RE.sub(" ", text).strip()


def exact_key(text: str) -> str:
    return hashlib.sha1(normalise(text).encode()).hexdigest()


def shingles(text: str, k: int = 3):
    words = normalise(text).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def _hash64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


def minhash(shingle_set, a, b):
    if not shingle_set:
        return np.full(NUM_PERM, MERSENNE, dtype=np.uint64)
    h = np.array([_hash64(s) % MERSENNE for s in shingle_set], dtype=np.uint64)
    # (a*h + b) mod prime, vectorised over permutations
    vals = (np.outer(a, h) + b[:, None]) % MERSENNE
    return vals.min(axis=1)


def find_near_duplicates(texts, threshold=0.7, seed=441):
    """Return the set of indices to DROP (keeps the first member of each cluster)."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, MERSENNE, size=NUM_PERM, dtype=np.uint64)
    b = rng.integers(0, MERSENNE, size=NUM_PERM, dtype=np.uint64)

    sets = [shingles(t) for t in texts]
    sigs = [minhash(s, a, b) for s in sets]

    buckets = defaultdict(list)
    for idx, sig in enumerate(sigs):
        for band in range(BANDS):
            key = (band, sig[band * ROWS:(band + 1) * ROWS].tobytes())
            buckets[key].append(idx)

    candidates = set()
    for members in buckets.values():
        if len(members) < 2 or len(members) > 200:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                candidates.add((members[i], members[j]))

    drop = set()
    for i, j in candidates:
        if j in drop or i in drop:
            continue
        si, sj = sets[i], sets[j]
        if not si or not sj:
            continue
        jac = len(si & sj) / len(si | sj)
        if jac >= threshold:
            drop.add(max(i, j))
    return drop
