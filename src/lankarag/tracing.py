"""Langfuse tracing that degrades to a no-op when Langfuse isn't configured.

Enabled iff LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (LANGFUSE_BASE_URL selects
a self-hosted instance; docker-compose.yml runs one locally).
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

log = logging.getLogger(__name__)


class _NoopObservation:
    id = None
    trace_id = None

    def update(self, **_: Any) -> None:
        pass


@lru_cache(maxsize=1)
def _client():
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        from langfuse import Langfuse

        from lankarag.config import get_settings

        s = get_settings()
        return Langfuse(environment=s.environment, release=s.release)
    except Exception:  # tracing must never take the service down
        log.exception("langfuse init failed; tracing disabled")
        return None


def enabled() -> bool:
    return _client() is not None


@contextlib.contextmanager
def observe(name: str, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
    """Context manager yielding an observation with .update(); no-op without Langfuse."""
    client = _client()
    if client is None:
        yield _NoopObservation()
        return
    with client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as obs:
        yield obs


def current_trace_id() -> str | None:
    client = _client()
    return client.get_current_trace_id() if client else None


def score_trace(trace_id: str | None, name: str, value: float, comment: str = "") -> None:
    client = _client()
    if client and trace_id:
        client.create_score(trace_id=trace_id, name=name, value=value, comment=comment or None)


def flush() -> None:
    client = _client()
    if client:
        client.flush()
