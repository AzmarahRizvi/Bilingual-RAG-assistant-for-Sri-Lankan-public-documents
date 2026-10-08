"""Index artifacts on disk + the Qdrant collection built from them.

An index lives in data/index/<name>/:
    chunks.jsonl      the chunks (payloads)
    embeddings.npy    float16 dense vectors aligned with chunks.jsonl
    meta.json         chunking spec, embedding model, counts

The artifacts are the source of truth and are small enough to commit (a few MB), which
lets CI and the container rebuild Qdrant without re-embedding the corpus. Qdrant itself is
either a server (docker-compose / Qdrant Cloud) or embedded in-process.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from lankarag.config import Settings, get_settings
from lankarag.index.bm25 import BM25Index
from lankarag.schema import Chunk

log = logging.getLogger(__name__)

VECTOR = "dense"


def index_path(name: str, settings: Settings | None = None) -> Path:
    return (settings or get_settings()).index_dir / name


def save_artifacts(name: str, chunks: list[Chunk], vectors: np.ndarray, meta: dict) -> Path:
    path = index_path(name)
    path.mkdir(parents=True, exist_ok=True)
    with (path / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.model_dump_json(exclude_none=True) + "\n")
    np.save(path / "embeddings.npy", vectors.astype(np.float16))
    meta = {**meta, "n_chunks": len(chunks), "dim": int(vectors.shape[1])}
    (path / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), "utf-8")
    return path


def load_artifacts(name: str) -> tuple[list[Chunk], np.ndarray, dict]:
    path = index_path(name)
    if not (path / "meta.json").exists():
        raise FileNotFoundError(f"index '{name}' not built; run `lankarag index --name {name}`")
    chunks = [
        Chunk.model_validate_json(line)
        for line in (path / "chunks.jsonl").read_text("utf-8").splitlines()
    ]
    vectors = np.load(path / "embeddings.npy").astype(np.float32)
    meta = json.loads((path / "meta.json").read_text("utf-8"))
    return chunks, vectors, meta


@lru_cache(maxsize=1)
def qdrant_client() -> QdrantClient:
    s = get_settings()
    if s.qdrant_url:
        return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key, timeout=30)
    if s.qdrant_path:
        return QdrantClient(path=s.qdrant_path)
    return QdrantClient(location=":memory:")


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def sync_collection(name: str, chunks: list[Chunk], vectors: np.ndarray) -> None:
    """Make the Qdrant collection match the artifacts (idempotent)."""
    client = qdrant_client()
    if client.collection_exists(name):
        if client.count(name, exact=True).count == len(chunks):
            return
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={
            VECTOR: models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE)
        },
        # HNSW: m = graph degree, ef_construct = build-time beam width. Defaults are fine
        # at this scale (a few thousand points); exact search would be fast too, but this is
        # the configuration that scales.
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128),
    )
    for field in ("language", "doc_id", "section_id"):
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
    client.upload_points(
        name,
        points=[
            models.PointStruct(
                id=_point_id(c.chunk_id),
                vector={VECTOR: v.tolist()},
                payload={
                    "idx": i,
                    "chunk_id": c.chunk_id,
                    "language": c.language,
                    "doc_id": c.doc_id,
                    "section_id": c.section_id,
                },
            )
            for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
        ],
        batch_size=256,
    )
    log.info("qdrant collection %s: %d points", name, len(chunks))


@dataclass
class Index:
    """Everything retrieval needs for one index: chunks, dense (Qdrant) and BM25 views."""

    name: str
    chunks: list[Chunk]
    meta: dict
    bm25: BM25Index

    @property
    def embedding_model(self) -> str:
        return self.meta["embedding_model"]

    def dense_search(
        self, vector: np.ndarray, k: int, language: str | None = None
    ) -> list[tuple[int, float]]:
        flt = None
        if language:
            match = models.MatchValue(value=language)
            flt = models.Filter(must=[models.FieldCondition(key="language", match=match)])
        res = qdrant_client().query_points(
            self.name,
            query=vector.tolist(),
            using=VECTOR,
            limit=k,
            query_filter=flt,
            with_payload=["idx"],
            search_params=models.SearchParams(hnsw_ef=128),
        )
        return [(p.payload["idx"], p.score) for p in res.points]


@lru_cache(maxsize=8)
def load_index(name: str) -> Index:
    chunks, vectors, meta = load_artifacts(name)
    sync_collection(name, chunks, vectors)
    return Index(name=name, chunks=chunks, meta=meta, bm25=BM25Index(chunks))
