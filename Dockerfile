# syntax=docker/dockerfile:1.7
# Self-contained image: code, CPU torch, both models and the served index are baked in, so a
# container starts without network access to Hugging Face and without a vector DB server
# (Qdrant runs embedded unless LANKARAG_QDRANT_URL points at a server).

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    HF_HOME=/opt/hf
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-sin curl \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
WORKDIR /app

# Dependencies first for layer caching.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project

# Models (~4.5 GB) in their own layer; changes only when the model names change.
ARG EMBEDDING_MODEL=BAAI/bge-m3
ARG RERANKER_MODEL=BAAI/bge-reranker-v2-m3
RUN .venv/bin/python -c "from huggingface_hub import snapshot_download as d; \
[d(m, ignore_patterns=['*.onnx', '*.bin', '*.pt', 'onnx/*']) for m in ('${EMBEDDING_MODEL}', '${RERANKER_MODEL}')]"

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

ARG INDEX_NAME=section-512__bge-m3
COPY data/corpus.yaml ./data/corpus.yaml
COPY data/index/${INDEX_NAME} ./data/index/${INDEX_NAME}

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    LANKARAG_INDEX_NAME=${INDEX_NAME} \
    LANKARAG_ENVIRONMENT=production \
    PATH="/app/.venv/bin:${PATH}"

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "lankarag.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
