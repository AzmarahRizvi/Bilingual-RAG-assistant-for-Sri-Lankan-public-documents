"""Ablation grid -> eval/results/ablations.json + a markdown table for the README."""

from __future__ import annotations

import json
import logging
import math

from lankarag.config import RetrievalConfig
from lankarag.eval.dataset import EvalItem
from lankarag.eval.runner import RESULTS_DIR, RunConfig, run_eval
from lankarag.llm.client import LLMClient

log = logging.getLogger(__name__)

BASE_INDEX = "section-512__bge-m3"

# (group, label, index, retrieval overrides)
RETRIEVAL_GRID: list[tuple[str, str, str, dict]] = [
    ("retriever", "BM25 only", BASE_INDEX, {"mode": "bm25", "rerank": False}),
    ("retriever", "Dense only", BASE_INDEX, {"mode": "dense", "rerank": False}),
    ("retriever", "Hybrid (RRF)", BASE_INDEX, {"mode": "hybrid", "rerank": False}),
    ("retriever", "Dense + rerank", BASE_INDEX, {"mode": "dense", "rerank": True}),
    ("retriever", "Hybrid + rerank", BASE_INDEX, {"mode": "hybrid", "rerank": True}),
    ("chunking", "Fixed 512 (12% overlap)", "fixed-512__bge-m3", {}),
    ("chunking", "Recursive 512", "recursive-512__bge-m3", {}),
    ("chunking", "Section-aware 256", "section-256__bge-m3", {}),
    ("chunking", "Section-aware 512", BASE_INDEX, {}),
    ("chunking", "Section-aware 1024", "section-1024__bge-m3", {}),
    ("chunking", "Parent-child 192 -> section", "parent-child-192__bge-m3", {}),
    ("embedding", "BGE-M3, dense only", BASE_INDEX, {"mode": "dense", "rerank": False}),
    (
        "embedding",
        "multilingual-E5-large, dense only",
        "section-512__me5-large",
        {"mode": "dense", "rerank": False},
    ),
]

COLUMNS = [
    ("context_recall", "Recall@5"),
    ("context_precision", "Ctx precision"),
    ("mrr", "MRR"),
    ("candidate_recall", "Recall@30 (pre-rerank)"),
    ("retrieval_p95_ms", "Retrieval p95 ms"),
]


def run_ablations(
    items: list[EvalItem],
    query_rewrite: bool = False,
    llm: LLMClient | None = None,
    only_groups: set[str] | None = None,
) -> list[dict]:
    rows = []
    answerable = [it for it in items if it.answerable]
    for group, label, index, overrides in RETRIEVAL_GRID:
        if only_groups and group not in only_groups:
            continue
        cfg = RetrievalConfig(**{"query_rewrite": query_rewrite, **overrides})
        log.info("ablation %s / %s", group, label)
        res = run_eval(
            answerable,
            RunConfig(index_name=index, retrieval=cfg, generate=False, judge=False, label=label),
            llm=llm,
        )
        s = res["summary"]
        rows.append(
            {
                "group": group,
                "label": label,
                "index": index,
                "config": cfg.model_dump(),
                "overall": s["overall"],
                "by_language": s["by_language"],
            }
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "ablations.json").write_text(
        json.dumps(rows, indent=2, default=lambda x: None), "utf-8"
    )
    (RESULTS_DIR / "ablations.md").write_text(to_markdown(rows), "utf-8")
    return rows


def _fmt(v, key: str) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.0f}" if key.endswith("_ms") else f"{v:.3f}"


def to_markdown(rows: list[dict]) -> str:
    out = []
    for group in dict.fromkeys(r["group"] for r in rows):
        out.append(f"\n**{group.capitalize()}**\n")
        header = ["Config", *[c[1] for c in COLUMNS], "Recall@5 EN", "Recall@5 SI"]
        out.append("| " + " | ".join(header) + " |")
        out.append("|" + "---|" * len(header))
        for r in (r for r in rows if r["group"] == group):
            o, bl = r["overall"], r["by_language"]
            cells = [r["label"], *[_fmt(o.get(k), k) for k, _ in COLUMNS]]
            cells += [_fmt(bl[lang].get("context_recall"), "") for lang in ("en", "si")]
            out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"
