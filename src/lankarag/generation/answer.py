"""Grounded answer generation with verifiable citations."""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, Field

from lankarag.llm.client import LLMClient, UsageLedger
from lankarag.schema import RetrievedChunk

NOT_FOUND = {
    "en": "Not found in the documents.",
    "si": "ලේඛනවල මෙම තොරතුරු සොයාගත නොහැක.",
}

SYSTEM = """You answer questions about Sri Lankan income tax law using only the numbered \
sources provided, which are excerpts of the Inland Revenue Act, No. 24 of 2017 and its \
amendments.

Rules:
1. Use only facts stated in the sources. Do not use outside knowledge of Sri Lankan law, \
even if you are confident it is correct.
2. If the sources do not contain the answer, set answerable to false. Do the same when the \
question asks about a different law, a different country, or facts the Act does not \
govern (e.g. current exchange rates, a named person's tax bill). A partial answer is \
allowed only when the sources clearly support the part you give; say what is missing.
3. Put a citation marker like [1] or [2][3] after every sentence that states a fact, \
using the source numbers. For each source you cite, add a citation entry with a short \
verbatim quote (under 30 words) copied exactly from that source's text.
4. Sources marked version="consolidated-2025" reflect the law as amended up to 2025, and \
the No. 11 of 2026 amendment changes it further. Sources marked version="as-enacted" for \
the 2017 Act show the original 2017 text, which later amendments may have changed. When \
they conflict, follow the most recent text and say that the provision was amended.
5. Answer in {language}. Keep legal terms precise; quote rates, thresholds and dates \
exactly as written. Be concise: 1-6 sentences, or a short list for multi-part rules."""

TOOL_NOTES_RULE = """

6. A <tool_results> block may follow the sources. It holds facts fetched by tools at \
question time (e.g. a live exchange rate). You may use those facts and say where they came \
from (e.g. "at today's rate of ..."), but never cite them with [n] markers: only the \
numbered sources are citable, and the law itself must still come from the sources."""


class Citation(BaseModel):
    source: int = Field(description="1-based source number")
    quote: str = Field(description="verbatim quote from that source, under 30 words")


class GeneratedAnswer(BaseModel):
    answerable: bool = Field(description="false if the sources do not support an answer")
    answer: str = Field(description="the answer with [n] citation markers")
    citations: list[Citation] = Field(default_factory=list)


def format_sources(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for i, rc in enumerate(chunks, 1):
        c = rc.chunk
        attrs = (
            f'id="{i}" act="{c.act_name}, No. {c.act_number} of {c.year}" '
            f'section="{c.section_id}" title="{c.title}" language="{c.language}" '
            f'version="{c.version}" pages="{c.page_start}-{c.page_end}"'
        )
        blocks.append(f"<source {attrs}>\n{c.context_text}\n</source>")
    return "\n\n".join(blocks)


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[\"'“”‘’]", "", text)
    return re.sub(r"\s+", " ", text).strip(" .;:,")


_AMENDMENT_NOTE_LINE = re.compile(r"\n?\[Amendment note:[^\n]*\]")


def quote_is_grounded(quote: str, source_text: str) -> bool:
    """Exact (normalised) substring match; models sometimes elide with '...', so each
    elided fragment must match on its own. Inlined amendment notes are ignored so a quote
    spanning one still matches the statute text."""
    src = _norm(_AMENDMENT_NOTE_LINE.sub("", source_text))
    parts = [p for p in re.split(r"\.\.\.|…", quote) if _norm(p)]
    return bool(parts) and all(_norm(p) in src for p in parts)


def generate_answer(
    llm: LLMClient,
    model: str,
    question: str,
    chunks: list[RetrievedChunk],
    language: str,
    effort: str | None = None,
    max_tokens: int = 4096,
    ledger: UsageLedger | None = None,
    tool_notes: list[str] | None = None,
) -> tuple[GeneratedAnswer, list[dict]]:
    """Returns the answer and per-citation verification records.

    `tool_notes` are non-citable facts from agent tools (see lankarag.agent)."""
    if not chunks:
        return GeneratedAnswer(answerable=False, answer=NOT_FOUND[language]), []

    lang_name = "Sinhala" if language == "si" else "English"
    system = SYSTEM.format(language=lang_name)
    user = f"<sources>\n{format_sources(chunks)}\n</sources>\n\n"
    if tool_notes:
        notes = "\n".join(f"- {n}" for n in tool_notes)
        user += f"<tool_results>\n{notes}\n</tool_results>\n\n"
        system += TOOL_NOTES_RULE
    user += f"<question>\n{question}\n</question>"
    ans = llm.parse(
        model=model,
        system=system,
        user=user,
        output_format=GeneratedAnswer,
        max_tokens=max_tokens,
        effort=effort,
        purpose="generate",
        ledger=ledger,
    )
    if not ans.answerable:
        ans.answer = NOT_FOUND[language]
        ans.citations = []

    checks = []
    for cit in ans.citations:
        ok_index = 1 <= cit.source <= len(chunks)
        source = chunks[cit.source - 1].chunk if ok_index else None
        checks.append(
            {
                "source": cit.source,
                "quote": cit.quote,
                "valid_source": ok_index,
                "grounded": bool(source) and quote_is_grounded(cit.quote, source.context_text),
                "section_id": source.section_id if source else None,
                "doc_id": source.doc_id if source else None,
            }
        )
    return ans, checks
