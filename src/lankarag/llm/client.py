"""Thin wrapper over the Anthropic SDK: structured outputs, usage/cost accounting, tracing."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel

from lankarag import tracing
from lankarag.llm.pricing import cost_usd

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Models that run safety classifiers and accept the server-side refusal fallback. On a
# policy decline the API re-runs the request on Anthropic's recommended fallback model
# inside the same call, instead of returning an empty refusal to the user.
_FALLBACK_MODELS = ("claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5", "claude-fable-5-1")
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models with adaptive thinking whose depth is controlled by output_config.effort.
_EFFORT_MODELS = ("claude-sonnet-5", "claude-opus-5", "claude-fable-5", "claude-opus-4")


class RefusalError(RuntimeError):
    pass


@dataclass
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_ms: float = 0.0

    @property
    def cost_usd(self) -> float:
        return cost_usd(
            self.model,
            self.input_tokens,
            self.output_tokens,
            self.cache_read_tokens,
            self.cache_write_tokens,
        )

    def as_dict(self) -> dict:
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "latency_ms": round(self.latency_ms, 1),
            "cost_usd": round(self.cost_usd, 6),
        }


@dataclass
class UsageLedger:
    """Collects every LLM call made while answering one question."""

    calls: list[tuple[str, Usage]] = field(default_factory=list)

    def add(self, purpose: str, usage: Usage) -> None:
        self.calls.append((purpose, usage))

    @property
    def cost_usd(self) -> float:
        return sum(u.cost_usd for _, u in self.calls)

    @property
    def input_tokens(self) -> int:
        return sum(u.input_tokens for _, u in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(u.output_tokens for _, u in self.calls)

    def as_dict(self) -> dict:
        return {
            "cost_usd": round(self.cost_usd, 6),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "calls": [{"purpose": p, **u.as_dict()} for p, u in self.calls],
        }


class LLMClient:
    def __init__(self, client: anthropic.Anthropic | None = None) -> None:
        self._client = client or anthropic.Anthropic(max_retries=3, timeout=120.0)

    def parse(
        self,
        *,
        model: str,
        system: str,
        user: str,
        output_format: type[T],
        max_tokens: int = 4096,
        effort: str | None = None,
        purpose: str = "llm",
        ledger: UsageLedger | None = None,
    ) -> T:
        """One structured-output call. Returns the validated Pydantic object."""
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_format": output_format,
        }
        if effort and model.startswith(_EFFORT_MODELS):
            kwargs["output_config"] = {"effort": effort}

        with tracing.observe(
            purpose, as_type="generation", model=model, input={"system": system, "user": user}
        ) as obs:
            t0 = time.perf_counter()
            if model.startswith(_FALLBACK_MODELS):
                resp = self._client.beta.messages.parse(
                    betas=[_FALLBACK_BETA], fallbacks="default", **kwargs
                )
            else:
                resp = self._client.messages.parse(**kwargs)
            latency = (time.perf_counter() - t0) * 1000

            u = resp.usage
            usage = Usage(
                model=resp.model,
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
                cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
                latency_ms=latency,
            )
            if ledger is not None:
                ledger.add(purpose, usage)
            obs.update(
                model=resp.model,
                output=resp.parsed_output.model_dump() if resp.parsed_output else None,
                usage_details={"input": usage.input_tokens, "output": usage.output_tokens},
                cost_details={"total": usage.cost_usd},
                metadata={"stop_reason": resp.stop_reason, "latency_ms": round(latency, 1)},
            )

        # Always check stop_reason before reading content.
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            raise RefusalError(f"{model} declined: {getattr(details, 'category', None)}")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError(f"{purpose}: hit max_tokens={max_tokens}; raise the limit")
        if resp.parsed_output is None:
            raise RuntimeError(f"{purpose}: no parsed output (stop_reason={resp.stop_reason})")
        return resp.parsed_output


@lru_cache(maxsize=1)
def get_llm() -> LLMClient:
    return LLMClient()
