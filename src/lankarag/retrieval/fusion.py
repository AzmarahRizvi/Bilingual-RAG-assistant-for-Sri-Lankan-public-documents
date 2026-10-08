"""Reciprocal Rank Fusion (Cormack et al., 2009).

score(d) = sum over ranked lists L containing d of 1 / (k + rank_L(d))

RRF only uses ranks, so it fuses BM25 scores (unbounded) and cosine similarities (in [-1,1])
without any score normalisation. k=60 damps the influence of top ranks so a document that
is decent in both lists beats one that is first in one list and absent from the other.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence


def rrf(ranked_lists: Sequence[Sequence[Hashable]], k: int = 60) -> list[tuple[Hashable, float]]:
    scores: dict[Hashable, float] = defaultdict(float)
    for ranking in ranked_lists:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
