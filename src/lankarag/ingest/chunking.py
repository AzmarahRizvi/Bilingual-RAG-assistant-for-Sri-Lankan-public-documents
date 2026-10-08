"""Four chunking strategies, all measured in embedding-model tokens.

Token counts use the XLM-RoBERTa tokenizer shared by BGE-M3 and multilingual-E5. Character
counts would be misleading here: Sinhala uses ~2-3x more tokens per character than English.

* fixed        - sliding token windows over the whole document, structure-blind.
* recursive    - split on paragraph > line > sentence > word boundaries, structure-blind.
* section      - one chunk per Act section; long sections are packed at subsection
                 boundaries. Every chunk is prefixed with a contextual header (Act, section
                 number, title, chapter) so a chunk saying "(2) The limit shall be..." is
                 still findable by "financial cost limit section 18".
* parent_child - small section-aware children are embedded; the whole section (the parent)
                 is what the LLM sees. Precise retrieval, complete context.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

from transformers import AutoTokenizer

from lankarag.schema import Chunk, DocumentMeta, Section

TOKENIZER_NAME = "BAAI/bge-m3"


@lru_cache(maxsize=1)
def tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER_NAME)


def n_tokens(text: str) -> int:
    return len(tokenizer()(text, add_special_tokens=False)["input_ids"])


@dataclass
class ChunkSpec:
    strategy: str
    size: int  # target max tokens (child size for parent_child)
    overlap: int = 0
    parent_size: int = 2048

    @property
    def name(self) -> str:
        return f"{self.strategy.replace('_', '-')}-{self.size}"


def section_header(doc: DocumentMeta, s: Section) -> str:
    if s.section_id.startswith("Schedule"):
        loc = s.title or s.section_id
    else:
        word = "වගන්තිය" if doc.language == "si" else "Section"
        loc = f"{word} {s.section_id}" + (f" - {s.title}" if s.title else "")
    if doc.language == "si":
        act = doc.title
    else:
        act = f"{doc.act_name}, No. {doc.act_number} of {doc.year}"
    parts = [act, loc]
    if s.chapter:
        parts.append(s.chapter)
    return " | ".join(parts)


# ---------------------------------------------------------------- splitting primitives


_SEPARATORS = ["\n", r"(?<=[.;:])\s+", r"(?<=,)\s+", r"\s+"]


def _split_recursive(text: str, max_tokens: int, seps: list[str] = _SEPARATORS) -> list[str]:
    """Split text into pieces of <= max_tokens, preferring the coarsest separator."""
    if n_tokens(text) <= max_tokens:
        return [text]
    if not seps:
        ids = tokenizer()(text, add_special_tokens=False)["input_ids"]
        return [tokenizer().decode(ids[i : i + max_tokens]) for i in range(0, len(ids), max_tokens)]
    pieces = [p for p in re.split(seps[0], text) if p.strip()]
    if len(pieces) == 1:
        return _split_recursive(text, max_tokens, seps[1:])
    joiner = "\n" if "\n" in seps[0] else " "
    out: list[str] = []
    for piece in pieces:
        out.extend(_split_recursive(piece, max_tokens, seps[1:]))
    return _pack(out, max_tokens, joiner)


def _pack(pieces: list[str], max_tokens: int, joiner: str) -> list[str]:
    """Greedily merge adjacent pieces while they fit."""
    out: list[str] = []
    buf, buf_tokens = [], 0
    for p in pieces:
        t = n_tokens(p)
        if buf and buf_tokens + t > max_tokens:
            out.append(joiner.join(buf))
            buf, buf_tokens = [], 0
        buf.append(p)
        buf_tokens += t
    if buf:
        out.append(joiner.join(buf))
    return out


# --------------------------------------------------------------------- strategies


def _base(doc: DocumentMeta, spec: ChunkSpec, s: Section, idx: int, text: str, **kw) -> Chunk:
    return Chunk(
        chunk_id=f"{doc.id}:{spec.name}:{s.section_id}:{idx}",
        doc_id=doc.id,
        section_id=s.section_id,
        title=s.title,
        chapter=s.chapter,
        text=text,
        page_start=s.page_start,
        page_end=s.page_end,
        language=doc.language,
        act_name=doc.act_name,
        act_number=doc.act_number,
        year=doc.year,
        version=doc.version,
        strategy=spec.strategy,
        covered_sections=kw.pop("covered_sections", [s.section_id]),
        **kw,
    )


def _section_chunks(doc: DocumentMeta, sections: list[Section], spec: ChunkSpec) -> Iterator[Chunk]:
    for s in sections:
        header = section_header(doc, s)
        budget = spec.size - n_tokens(header) - 2
        for i, body in enumerate(_split_recursive(s.text, max(budget, 64))):
            yield _base(doc, spec, s, i, f"{header}\n{body}")


def _parent_child_chunks(
    doc: DocumentMeta, sections: list[Section], spec: ChunkSpec
) -> Iterator[Chunk]:
    for s in sections:
        header = section_header(doc, s)
        parents = _split_recursive(s.text, spec.parent_size)
        for p_idx, parent in enumerate(parents):
            parent_id = f"{doc.id}:{spec.name}:{s.section_id}:p{p_idx}"
            parent_text = f"{header}\n{parent}"
            budget = spec.size - n_tokens(header) - 2
            for c_idx, child in enumerate(_split_recursive(parent, max(budget, 48))):
                yield _base(
                    doc,
                    spec,
                    s,
                    p_idx * 1000 + c_idx,
                    f"{header}\n{child}",
                    parent_id=parent_id,
                    parent_text=parent_text,
                )


def _flat_document(sections: list[Section]) -> tuple[str, list[int], list[Section]]:
    """Concatenate sections; return text, section start offsets, and the sections."""
    texts, starts, pos = [], [], 0
    for s in sections:
        starts.append(pos)
        texts.append(s.text)
        pos += len(s.text) + 2
    return "\n\n".join(texts), starts, sections


def _span_chunk(
    doc: DocumentMeta,
    spec: ChunkSpec,
    flat: tuple[str, list[int], list[Section]],
    idx: int,
    start: int,
    end: int,
) -> Chunk:
    text, starts, sections = flat
    first = max(bisect.bisect_right(starts, start) - 1, 0)
    last = max(bisect.bisect_right(starts, max(end - 1, start)) - 1, 0)
    covered = sections[first : last + 1]
    owner = covered[0]
    chunk = _base(
        doc,
        spec,
        owner,
        idx,
        text[start:end].strip(),
        covered_sections=[c.section_id for c in covered],
    )
    chunk.page_end = covered[-1].page_end
    return chunk


def _fixed_chunks(doc: DocumentMeta, sections: list[Section], spec: ChunkSpec) -> Iterator[Chunk]:
    flat = _flat_document(sections)
    enc = tokenizer()(flat[0], add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    step = spec.size - spec.overlap
    for idx, i in enumerate(range(0, len(offsets), step)):
        window = offsets[i : i + spec.size]
        if not window:
            break
        yield _span_chunk(doc, spec, flat, idx, window[0][0], window[-1][1])
        if i + spec.size >= len(offsets):
            break


def _recursive_chunks(
    doc: DocumentMeta, sections: list[Section], spec: ChunkSpec
) -> Iterator[Chunk]:
    flat = _flat_document(sections)
    text = flat[0]
    pos = 0
    for idx, piece in enumerate(_split_recursive(text, spec.size, ["\n\n", *_SEPARATORS])):
        # Locate the piece in the source to recover its section; pieces are in order.
        probe = piece[:40]
        found = text.find(probe, pos)
        start = found if found >= 0 else pos
        end = start + len(piece)
        pos = start + 1
        yield _span_chunk(doc, spec, flat, idx, start, end)


STRATEGIES = {
    "fixed": _fixed_chunks,
    "recursive": _recursive_chunks,
    "section": _section_chunks,
    "parent_child": _parent_child_chunks,
}


def chunk_document(doc: DocumentMeta, sections: list[Section], spec: ChunkSpec) -> list[Chunk]:
    return list(STRATEGIES[spec.strategy](doc, sections, spec))
