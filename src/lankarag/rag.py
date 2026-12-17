"""End-to-end question answering: retrieve -> generate -> verify citations."""

from __future__ import annotations

import logging
import time
from functools import cached_property, lru_cache

from pydantic import BaseModel

from lankarag import tracing
from lankarag.config import RetrievalConfig, Settings, get_settings
from lankarag.generation.answer import generate_answer
from lankarag.index.store import load_index
from lankarag.ingest.download import load_manifest
from lankarag.llm.client import LLMClient, UsageLedger, get_llm
from lankarag.retrieval.retriever import Retriever
from lankarag.schema import RetrievedChunk
from lankarag.text.sinhala import detect_language

log = logging.getLogger(__name__)


class SourceRef(BaseModel):
    n: int
    label: str
    doc_id: str
    section_id: str
    title: str
    language: str
    version: str
    pages: str
    url: str
    rerank_score: float | None = None
    excerpt: str


class CitationRef(BaseModel):
    source: int
    quote: str
    grounded: bool
    section_id: str | None = None


class AskResult(BaseModel):
    question: str
    language: str
    answer: str
    answerable: bool
    citations: list[CitationRef]
    sources: list[SourceRef]
    queries: list[str]
    timings_ms: dict[str, float]
    usage: dict
    trace_id: str | None = None


def build_sources(chunks: list[RetrievedChunk], urls: dict[str, str]) -> list[SourceRef]:
    return [
        SourceRef(
            n=i,
            label=rc.chunk.citation_label,
            doc_id=rc.chunk.doc_id,
            section_id=rc.chunk.section_id,
            title=rc.chunk.title,
            language=rc.chunk.language,
            version=rc.chunk.version,
            pages=f"{rc.chunk.page_start}-{rc.chunk.page_end}",
            url=f"{urls.get(rc.chunk.doc_id, '')}#page={rc.chunk.page_start}",
            rerank_score=rc.rerank_score,
            excerpt=rc.chunk.context_text[:600],
        )
        for i, rc in enumerate(chunks, 1)
    ]


def build_citations(checks: list[dict]) -> list[CitationRef]:
    return [
        CitationRef(
            source=c["source"], quote=c["quote"], grounded=c["grounded"], section_id=c["section_id"]
        )
        for c in checks
    ]


class RAGPipeline:
    def __init__(
        self, settings: Settings | None = None, llm: LLMClient | None = None, index_name: str = ""
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or get_llm()
        self.index = load_index(index_name or self.settings.index_name)
        self.retriever = Retriever(self.index, self.settings, self.llm)
        self._urls = {d.id: d.url for d in load_manifest()}

    def ask(self, question: str, cfg: RetrievalConfig | None = None) -> AskResult:
        cfg = cfg or self.settings.retrieval
        ledger = UsageLedger()
        language = detect_language(question)
        t_start = time.perf_counter()

        with tracing.observe("rag.ask", input={"question": question, "language": language}) as root:
            retrieval = self.retriever.retrieve(question, cfg, ledger=ledger)

            t0 = time.perf_counter()
            answer, checks = generate_answer(
                self.llm,
                self.settings.generation_model,
                question,
                retrieval.chunks,
                language,
                effort=self.settings.generation_effort,
                max_tokens=self.settings.max_answer_tokens,
                ledger=ledger,
            )
            timings = {**retrieval.timings_ms, "generate": (time.perf_counter() - t0) * 1000}
            timings["total"] = (time.perf_counter() - t_start) * 1000

            sources = build_sources(retrieval.chunks, self._urls)
            result = AskResult(
                question=question,
                language=language,
                answer=answer.answer,
                answerable=answer.answerable,
                citations=build_citations(checks),
                sources=sources,
                queries=retrieval.queries,
                timings_ms={k: round(v, 1) for k, v in timings.items()},
                usage=ledger.as_dict(),
                trace_id=tracing.current_trace_id(),
            )
            root.update(
                output={"answer": result.answer, "answerable": result.answerable},
                metadata={
                    "timings_ms": result.timings_ms,
                    "cost_usd": ledger.cost_usd,
                    "sources": [s.label for s in sources],
                    "ungrounded_citations": sum(not c.grounded for c in result.citations),
                },
            )
        log.info(
            "ask lang=%s answerable=%s total=%.0fms cost=$%.5f",
            language,
            result.answerable,
            timings["total"],
            ledger.cost_usd,
        )
        return result


    @cached_property
    def agent(self):
        """LangGraph agent over this pipeline's index (see lankarag.agent)."""
        from lankarag.agent.graph import TaxAgent

        return TaxAgent(
            retriever=self.retriever,
            index_chunks=self.index.chunks,
            llm=self.llm,
            settings=self.settings,
            urls=self._urls,
        )


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()
