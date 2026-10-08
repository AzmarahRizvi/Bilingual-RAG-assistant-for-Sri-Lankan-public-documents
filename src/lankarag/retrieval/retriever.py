"""Retrieval pipeline: (rewrite) -> dense + BM25 -> RRF -> (rerank) -> top-k.

Every stage is switchable through RetrievalConfig so the ablations run the exact code path
the API serves.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from lankarag import tracing
from lankarag.config import RetrievalConfig, Settings
from lankarag.index.embeddings import get_embedder
from lankarag.index.store import Index
from lankarag.llm.client import LLMClient, UsageLedger
from lankarag.retrieval.fusion import rrf
from lankarag.retrieval.rerank import get_reranker
from lankarag.retrieval.rewrite import RewrittenQuery, rewrite_query
from lankarag.schema import RetrievedChunk


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    queries: list[str]
    timings_ms: dict[str, float] = field(default_factory=dict)
    candidates: list[RetrievedChunk] = field(default_factory=list)  # pre-rerank, for evals


class Retriever:
    def __init__(self, index: Index, settings: Settings, llm: LLMClient | None = None) -> None:
        self.index = index
        self.settings = settings
        self.llm = llm
        self.embedder = get_embedder(index.embedding_model, settings.device)

    def retrieve(
        self,
        question: str,
        cfg: RetrievalConfig | None = None,
        ledger: UsageLedger | None = None,
        rewritten: RewrittenQuery | None = None,
    ) -> RetrievalResult:
        cfg = cfg or self.settings.retrieval
        timings: dict[str, float] = {}

        # 1. Query rewriting (bilingual expansion).
        dense_queries, bm25_queries = [question], [question]
        if cfg.query_rewrite and (rewritten is not None or self.llm is not None):
            t0 = time.perf_counter()
            if rewritten is None:
                rewritten = rewrite_query(
                    self.llm, self.settings.rewrite_model, question, ledger=ledger
                )
            dense_queries += [rewritten.english, rewritten.sinhala]
            bm25_queries += [rewritten.english, rewritten.sinhala]
            if rewritten.keywords:
                bm25_queries.append(" ".join(rewritten.keywords))
            timings["rewrite"] = (time.perf_counter() - t0) * 1000

        n = cfg.candidates_per_retriever
        rankings: list[list[int]] = []
        dense_rank: dict[int, int] = {}
        bm25_rank: dict[int, int] = {}

        # 2. Dense retrieval (Qdrant HNSW).
        if cfg.mode in ("dense", "hybrid"):
            with tracing.observe("dense_search", as_type="retriever", input=dense_queries):
                t0 = time.perf_counter()
                vecs = self.embedder.embed_queries(dense_queries)
                timings["embed_query"] = (time.perf_counter() - t0) * 1000
                t0 = time.perf_counter()
                for v in vecs:
                    hits = [i for i, _ in self.index.dense_search(v, n)]
                    rankings.append(hits)
                    for r, i in enumerate(hits, 1):
                        dense_rank[i] = min(dense_rank.get(i, r), r)
                timings["dense_search"] = (time.perf_counter() - t0) * 1000

        # 3. BM25 keyword retrieval.
        if cfg.mode in ("bm25", "hybrid"):
            t0 = time.perf_counter()
            for q in bm25_queries:
                hits = [i for i, _ in self.index.bm25.search(q, n)]
                rankings.append(hits)
                for r, i in enumerate(hits, 1):
                    bm25_rank[i] = min(bm25_rank.get(i, r), r)
            timings["bm25_search"] = (time.perf_counter() - t0) * 1000

        # 4. Fuse, then collapse children that share a parent (parent-child chunking).
        fused = rrf(rankings, k=cfg.rrf_k)
        candidates: list[RetrievedChunk] = []
        seen_parents: set[str] = set()
        for idx, score in fused:
            chunk = self.index.chunks[idx]
            key = chunk.parent_id or chunk.chunk_id
            if key in seen_parents:
                continue
            seen_parents.add(key)
            candidates.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    dense_rank=dense_rank.get(idx),
                    bm25_rank=bm25_rank.get(idx),
                )
            )

        # 5. Cross-encoder rerank of the fused head.
        if cfg.rerank and candidates:
            with tracing.observe("rerank", input={"n": min(len(candidates), cfg.rerank_top_n)}):
                t0 = time.perf_counter()
                head = candidates[: cfg.rerank_top_n]
                reranker = get_reranker(self.settings.reranker_model, self.settings.device)
                scores = reranker.score(question, [c.chunk.text for c in head])
                for c, s in zip(head, scores, strict=True):
                    c.rerank_score = s
                final = sorted(head, key=lambda c: c.rerank_score, reverse=True)[: cfg.final_k]
                timings["rerank"] = (time.perf_counter() - t0) * 1000
        else:
            final = candidates[: cfg.final_k]

        return RetrievalResult(
            chunks=final, queries=dense_queries, timings_ms=timings, candidates=candidates
        )
