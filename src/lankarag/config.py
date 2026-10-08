"""Runtime configuration. Everything is overridable via environment variables (prefix LANKARAG_)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]

ChunkStrategy = Literal["fixed", "recursive", "section", "parent_child"]
RetrievalMode = Literal["dense", "bm25", "hybrid"]


class RetrievalConfig(BaseSettings):
    """One point in the ablation grid. The serving default is the best measured config."""

    model_config = SettingsConfigDict(env_prefix="LANKARAG_RETRIEVAL_", extra="ignore")

    mode: RetrievalMode = "hybrid"
    rerank: bool = True
    query_rewrite: bool = True
    candidates_per_retriever: int = 30
    rerank_top_n: int = 30  # how many fused candidates the cross-encoder scores
    final_k: int = 5
    rrf_k: int = 60


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LANKARAG_", env_file=".env", extra="ignore", env_nested_delimiter="__"
    )

    # --- paths -----------------------------------------------------------------------
    data_dir: Path = ROOT / "data"
    corpus_manifest: Path = ROOT / "data" / "corpus.yaml"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    # --- index -------------------------------------------------------------------------
    # Name of the index under data/index/<name>; encodes chunking + embedding model.
    index_name: str = "section-512__bge-m3"
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_max_length: int = 512
    reranker_int8: bool = False
    device: str = "cpu"

    # Qdrant: set qdrant_url for a server (docker-compose / Qdrant Cloud); otherwise an
    # embedded in-process instance is loaded from the committed index artifacts.
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_path: str | None = None  # on-disk embedded mode; None = in-memory

    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)

    # --- LLMs --------------------------------------------------------------------------
    generation_model: str = "claude-sonnet-5-5"
    generation_effort: Literal["low", "medium", "high"] = "low"
    rewrite_model: str = "claude-haiku-4-5"
    judge_model: str = "claude-haiku-4-5"
    max_answer_tokens: int = 4096

    # --- observability -----------------------------------------------------------------
    # Tracing is enabled iff LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are set (Langfuse's
    # own env vars); these only tag traces.
    environment: str = "dev"
    release: str = "local"


@lru_cache
def get_settings() -> Settings:
    return Settings()
