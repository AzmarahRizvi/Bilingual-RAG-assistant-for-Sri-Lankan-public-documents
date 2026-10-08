"""BM25 keyword index with a tokenizer that does not shred Sinhala.

Python's ``\\w`` does not match Sinhala vowel signs (Unicode categories Mn/Mc), so the usual
``re.findall(r"\\w+")`` cuts "ආදායම" into fragments. We tokenise on explicit script ranges
instead, keeping ZWJ (U+200D) which forms conjuncts such as "ශ්‍රී".

Sinhala is heavily inflected (ආදායම / ආදායමේ / ආදායම්) and we do no stemming, so BM25 is
weaker on Sinhala than on English; dense retrieval carries that side. The ablation table
shows the effect.
"""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from lankarag.schema import Chunk

_TOKEN = re.compile(r"[\u0D80-\u0DFF\u200D]+|[A-Za-z]+|\d+(?:[.,]\d+)*[A-Z]?")

_EN_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or shall that the this to "
    "under was were which with any such than other".split()
)


def tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOKEN.findall(text):
        t = t.lower().replace("\u200d", "")
        if not t or t in _EN_STOP:  # a lone ZWJ normalises to ""
            continue
        # Normalise "Rs.1,200,000" and "1200000" to the same token.
        if t[0].isdigit():
            t = t.replace(",", "")
        toks.append(t)
    return toks


class BM25Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        q = tokenize(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]
