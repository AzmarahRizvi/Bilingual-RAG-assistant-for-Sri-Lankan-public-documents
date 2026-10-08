"""Core data model shared by ingestion, indexing, retrieval and evaluation."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentMeta(BaseModel):
    id: str
    title: str
    act_name: str
    act_number: int
    year: int
    language: str  # "en" | "si"
    version: str
    kind: str  # "principal" | "amendment"
    encoding: str = "unicode"
    url: str
    sha256: str
    skip_pages: list[list[int]] = Field(default_factory=list)


class Section(BaseModel):
    """A structural unit of an Act: a numbered section or a schedule."""

    doc_id: str
    section_id: str  # "9", "15A", "Schedule-3"
    title: str = ""
    chapter: str = ""
    division: str = ""
    text: str
    page_start: int  # 1-indexed, as printed in a PDF viewer
    page_end: int
    amendment_notes: list[str] = Field(default_factory=list)
    # Character offsets of "(1)", "(2)" ... subsection starts within `text`.
    subsection_offsets: list[int] = Field(default_factory=list)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    section_id: str
    title: str = ""
    chapter: str = ""
    text: str  # what gets embedded / BM25-indexed (includes the contextual header)
    page_start: int
    page_end: int
    language: str
    act_name: str
    act_number: int
    year: int
    version: str
    strategy: str
    # Every section the chunk text overlaps. Structure-unaware chunkers (fixed/recursive)
    # straddle section boundaries; evaluation counts a hit on any covered section.
    covered_sections: list[str] = Field(default_factory=list)
    # parent-child chunking: retrieval hits on the child, generation sees the parent text.
    parent_id: str | None = None
    parent_text: str | None = None

    @property
    def citation_label(self) -> str:
        loc = (
            self.section_id.replace("-", " ")
            if self.section_id.startswith("Schedule")
            else f"s.{self.section_id}"
        )
        return f"{self.act_name}, No. {self.act_number} of {self.year}, {loc}"

    @property
    def context_text(self) -> str:
        return self.parent_text or self.text


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None
