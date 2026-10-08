"""Build index artifacts: sections -> chunks -> embeddings."""

from __future__ import annotations

import logging
import re
import time

from lankarag.index.embeddings import get_embedder
from lankarag.index.store import save_artifacts
from lankarag.ingest.chunking import ChunkSpec, chunk_document, n_tokens
from lankarag.ingest.download import load_manifest
from lankarag.ingest.pipeline import load_sections
from lankarag.schema import Chunk

log = logging.getLogger(__name__)

MODEL_ALIASES = {
    "bge-m3": "BAAI/bge-m3",
    "me5-large": "intfloat/multilingual-e5-large",
}


def parse_index_name(name: str) -> tuple[ChunkSpec, str]:
    """'section-512__bge-m3' -> (ChunkSpec('section', 512), 'BAAI/bge-m3')."""
    m = re.fullmatch(r"(fixed|recursive|section|parent-child)-(\d+)__([\w.-]+)", name)
    if not m:
        raise ValueError(f"bad index name {name!r}; expected <strategy>-<tokens>__<model>")
    strategy, size, model = m.group(1).replace("-", "_"), int(m.group(2)), m.group(3)
    overlap = size // 8 if strategy == "fixed" else 0
    return ChunkSpec(strategy, size, overlap=overlap), MODEL_ALIASES.get(model, model)


def build_chunks(spec: ChunkSpec) -> list[Chunk]:
    docs = {d.id: d for d in load_manifest()}
    by_doc: dict[str, list] = {}
    for s in load_sections():
        by_doc.setdefault(s.doc_id, []).append(s)
    chunks: list[Chunk] = []
    for doc_id, sections in by_doc.items():
        chunks.extend(chunk_document(docs[doc_id], sections, spec))
    return chunks


def build_index(name: str, device: str = "cpu") -> dict:
    spec, model = parse_index_name(name)
    t0 = time.perf_counter()
    chunks = build_chunks(spec)
    embedder = get_embedder(model, device)
    vectors = embedder.embed_documents([c.text for c in chunks])
    tokens = [n_tokens(c.text) for c in chunks]
    meta = {
        "name": name,
        "strategy": spec.strategy,
        "chunk_tokens": spec.size,
        "overlap": spec.overlap,
        "embedding_model": model,
        "mean_chunk_tokens": round(sum(tokens) / len(tokens), 1),
        "max_chunk_tokens": max(tokens),
        "build_seconds": round(time.perf_counter() - t0, 1),
    }
    save_artifacts(name, chunks, vectors, meta)
    log.info("built %s: %d chunks in %.0fs", name, len(chunks), meta["build_seconds"])
    return meta
