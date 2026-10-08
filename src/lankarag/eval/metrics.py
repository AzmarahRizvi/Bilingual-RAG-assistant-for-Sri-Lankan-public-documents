"""Evaluation metrics.

Retrieval metrics are computed against the gold section labels: deterministic, free, and
immune to judge bias. Generation metrics follow the RAGAS definitions, with Claude as the
judge (see judge.py for the prompts and the bias mitigations).
"""

from __future__ import annotations

import math

import numpy as np

from lankarag.eval.dataset import EvalItem
from lankarag.schema import Chunk


def is_relevant(chunk: Chunk, item: EvalItem) -> bool:
    if not item.gold_sections:
        return False
    if item.gold_docs and chunk.doc_id not in item.gold_docs:
        return False
    return any(s in item.gold_sections for s in (chunk.covered_sections or [chunk.section_id]))


def _found_sections(chunks: list[Chunk], item: EvalItem) -> set[str]:
    found = set()
    for c in chunks:
        if item.gold_docs and c.doc_id not in item.gold_docs:
            continue
        found |= set(c.covered_sections or [c.section_id]) & set(item.gold_sections)
    return found


def context_recall(chunks: list[Chunk], item: EvalItem) -> float:
    """Share of gold sections that appear in the retrieved context (gold-label recall)."""
    if not item.gold_sections:
        return float("nan")
    return len(_found_sections(chunks, item)) / len(set(item.gold_sections))


def context_precision(chunks: list[Chunk], item: EvalItem) -> float:
    """RAGAS context precision with gold labels: mean of precision@k over relevant ranks.

    Rewards rankings that put the relevant chunks first, not just ones that include them.
    """
    if not item.gold_sections:
        return float("nan")
    hits, total = 0, 0.0
    for k, c in enumerate(chunks, 1):
        if is_relevant(c, item):
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def reciprocal_rank(chunks: list[Chunk], item: EvalItem) -> float:
    for k, c in enumerate(chunks, 1):
        if is_relevant(c, item):
            return 1.0 / k
    return 0.0


def hit(chunks: list[Chunk], item: EvalItem) -> float:
    return float(any(is_relevant(c, item) for c in chunks))


def percentile(values: list[float], q: float) -> float:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return float(np.percentile(vals, q)) if vals else float("nan")


def mean(values: list[float | None]) -> float:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(vals)) if vals else float("nan")
