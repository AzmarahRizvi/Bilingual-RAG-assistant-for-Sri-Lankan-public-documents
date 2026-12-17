"""FastAPI service."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from lankarag import tracing
from lankarag.agent.graph import AgentResult
from lankarag.config import get_settings
from lankarag.llm.client import RefusalError
from lankarag.rag import AskResult, get_pipeline

log = logging.getLogger("lankarag.api")
query_log = logging.getLogger("lankarag.query")

_ready = threading.Event()


class _Stats:
    """Rolling window of recent queries for /metrics (per process)."""

    def __init__(self, size: int = 1000) -> None:
        self.latency = deque(maxlen=size)
        self.cost = deque(maxlen=size)
        self.total = 0
        self.not_found = 0
        self.errors = 0
        self.lock = threading.Lock()

    def add(self, r: AskResult) -> None:
        with self.lock:
            self.latency.append(r.timings_ms["total"])
            self.cost.append(r.usage["cost_usd"])
            self.total += 1
            self.not_found += not r.answerable

    def snapshot(self) -> dict:
        with self.lock:
            lat = np.array(self.latency) if self.latency else np.array([np.nan])
            return {
                "queries": self.total,
                "errors": self.errors,
                "not_found_rate": self.not_found / self.total if self.total else None,
                "latency_p50_ms": float(np.nanpercentile(lat, 50)),
                "latency_p95_ms": float(np.nanpercentile(lat, 95)),
                "cost_per_1k_queries_usd": 1000 * float(np.mean(self.cost)) if self.cost else None,
                "window": len(self.latency),
            }


stats = _Stats()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the index, embedder and reranker before taking traffic; a cold first request
    # would otherwise pay ~20s of model loading.
    def warm() -> None:
        t0 = time.perf_counter()
        pipe = get_pipeline()
        pipe.retriever.embedder.embed_queries(["warmup"])
        if get_settings().retrieval.rerank:
            from lankarag.retrieval.rerank import get_reranker

            get_reranker(get_settings().reranker_model, get_settings().device).score("a", ["b"])
        _ready.set()
        log.info("ready in %.1fs", time.perf_counter() - t0)

    threading.Thread(target=warm, daemon=True).start()
    yield
    tracing.flush()


app = FastAPI(title="LankaRAG", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    if not _ready.is_set():
        raise HTTPException(503, "loading models")
    return {"status": "ready", "index": get_settings().index_name}


@app.get("/metrics")
def metrics() -> dict:
    return stats.snapshot()


@app.post("/ask", response_model=AskResult)
def ask(req: AskRequest) -> AskResult:
    # Sync endpoint: FastAPI runs it in its threadpool, so CPU-bound retrieval doesn't
    # block the event loop.
    if not _ready.is_set():
        raise HTTPException(503, "loading models, retry shortly")
    try:
        res = get_pipeline().ask(req.question)
    except RefusalError as e:
        stats.errors += 1
        raise HTTPException(422, f"request declined: {e}") from e
    except Exception as e:
        stats.errors += 1
        log.exception("ask failed")
        raise HTTPException(500, "internal error") from e
    stats.add(res)
    # One structured line per query: latency breakdown, tokens and cost, for log analytics.
    query_log.info(
        json.dumps(
            {
                "event": "query",
                "language": res.language,
                "answerable": res.answerable,
                "timings_ms": res.timings_ms,
                "input_tokens": res.usage["input_tokens"],
                "output_tokens": res.usage["output_tokens"],
                "cost_usd": res.usage["cost_usd"],
                "n_sources": len(res.sources),
                "ungrounded_citations": sum(not c.grounded for c in res.citations),
                "trace_id": res.trace_id,
            }
        )
    )
    return res


@app.post("/agent", response_model=AgentResult)
def agent(req: AskRequest) -> AgentResult:
    """Agentic RAG: a LangGraph planner decides whether to search the Act, look up a
    section, convert currency, ask a clarifying question or decline, then answers with
    verified citations."""
    if not _ready.is_set():
        raise HTTPException(503, "loading models, retry shortly")
    try:
        res = get_pipeline().agent.ask(req.question)
    except RefusalError as e:
        stats.errors += 1
        raise HTTPException(422, f"request declined: {e}") from e
    except Exception as e:
        stats.errors += 1
        log.exception("agent failed")
        raise HTTPException(500, "internal error") from e
    stats.add(res)
    query_log.info(
        json.dumps(
            {
                "event": "agent_query",
                "language": res.language,
                "action": res.action,
                "tools": [t.name for t in res.tool_calls],
                "answerable": res.answerable,
                "timings_ms": res.timings_ms,
                "cost_usd": res.usage["cost_usd"],
                "ungrounded_citations": sum(not c.grounded for c in res.citations),
                "trace_id": res.trace_id,
            }
        )
    )
    return res


_INDEX_HTML = Path(__file__).with_name("index.html")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _INDEX_HTML.read_text("utf-8")
