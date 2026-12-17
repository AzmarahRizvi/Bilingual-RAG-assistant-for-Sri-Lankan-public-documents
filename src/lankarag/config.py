"""Runtime configuration. Everything is overridable via environment variables (prefix LANKARAG_)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, model_validator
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

    # --- LLM Providers & Keys ----------------------------------------------------------
    llm_provider: Literal["gemini", "anthropic", "openai", "auto"] = Field(
        default="gemini",
        validation_alias=AliasChoices("LANKARAG_LLM_PROVIDER", "LLM_PROVIDER"),
    )
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "GEMINI_API_KEY", "GOOGLE_API_KEY", "LANKARAG_GEMINI_API_KEY"
        ),
    )
    openai_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "LANKARAG_OPENAI_API_KEY"),
    )
    anthropic_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("ANTHROPIC_API_KEY", "LANKARAG_ANTHROPIC_API_KEY"),
    )

    # --- LLMs --------------------------------------------------------------------------
    generation_model: str = "gemini-3.8-flash"
    generation_effort: Literal["low", "medium", "high"] = "low"
    rewrite_model: str = "gemini-3.8-flash"
    judge_model: str = "gemini-3.8-flash"
    max_answer_tokens: int = 4096

    # --- agent (LangGraph, POST /agent) ------------------------------------------------
    # Tool-calling planner model; empty = rewrite_model (a cheap model is enough to route).
    agent_model: str = ""
    agent_max_tool_rounds: int = 4  # planner turns that may call tools before answering
    agent_max_sources: int = 8  # cap on sources passed to the grounded generator
    exchange_rate_url: str = "https://open.er-api.com/v6/latest/{base}"

    @model_validator(mode="after")
    def _adapt_provider_defaults(self) -> Settings:
        if self.llm_provider == "anthropic" and self.generation_model == "gemini-3.8-flash":
            self.generation_model = "claude-sonnet-5-5"
            self.rewrite_model = "claude-haiku-4-5"
            self.judge_model = "claude-haiku-4-5"
        elif self.llm_provider == "openai" and self.generation_model == "gemini-3.8-flash":
            self.generation_model = "gpt-4o"
            self.rewrite_model = "gpt-4o-mini"
            self.judge_model = "gpt-4o-mini"
        return self

    # --- observability -----------------------------------------------------------------
    # Tracing is enabled iff LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are set (Langfuse's
    # own env vars); these only tag traces.
    environment: str = "dev"
    release: str = "local"


@lru_cache
def get_settings() -> Settings:
    return Settings()
