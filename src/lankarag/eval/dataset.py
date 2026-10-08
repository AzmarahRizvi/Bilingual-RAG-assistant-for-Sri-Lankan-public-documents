"""Golden evaluation set: schema, loading, and integrity checks."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from lankarag.config import ROOT

GOLDEN_PATH = ROOT / "eval" / "golden.jsonl"
CI_SUBSET_PATH = ROOT / "eval" / "ci_subset.txt"


class Evidence(BaseModel):
    doc_id: str
    section_id: str
    quote: str


class EvalItem(BaseModel):
    id: str
    question: str
    language: Literal["en", "si"]
    type: str
    difficulty: str = "medium"
    reference_answer: str
    gold_sections: list[str] = Field(default_factory=list)
    gold_docs: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    trap: str | None = None
    why_unanswerable: str | None = None
    amended_since_2017: bool | None = None
    reviewed: bool = False  # flipped to true once a human has checked the item

    @property
    def answerable(self) -> bool:
        return self.type != "no_answer"


def load_golden(path: Path = GOLDEN_PATH) -> list[EvalItem]:
    return [
        EvalItem.model_validate_json(line)
        for line in path.read_text("utf-8").splitlines()
        if line.strip()
    ]


def load_ci_subset(items: list[EvalItem]) -> list[EvalItem]:
    ids = {
        line.strip()
        for line in CI_SUBSET_PATH.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    return [it for it in items if it.id in ids]


def stratified_subset(items: list[EvalItem], n: int, seed: int = 7) -> list[EvalItem]:
    """Pick n items keeping the (language, answerable) mix of the full set."""
    rng = random.Random(seed)
    buckets: dict[tuple, list[EvalItem]] = {}
    for it in items:
        buckets.setdefault((it.language, it.answerable), []).append(it)
    out = []
    for _key, group in sorted(buckets.items()):
        k = max(1, round(n * len(group) / len(items)))
        out.extend(rng.sample(group, min(k, len(group))))
    return sorted(out, key=lambda it: it.id)


def describe(items: list[EvalItem]) -> dict:
    return {
        "n": len(items),
        "by_language": dict(Counter(i.language for i in items)),
        "by_type": dict(Counter(i.type for i in items)),
        "answerable": sum(i.answerable for i in items),
        "no_answer": sum(not i.answerable for i in items),
        "reviewed": sum(i.reviewed for i in items),
    }


def dump(items: list[EvalItem], path: Path = GOLDEN_PATH) -> None:
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it.model_dump(exclude_none=True), ensure_ascii=False) + "\n")
