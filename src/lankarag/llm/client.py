"""Thin wrapper over the Anthropic SDK: structured outputs, usage/cost accounting, tracing."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, TypeVar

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
    def __init__(
        self,
        client: Any | None = None,
        provider: str | None = None,
        gemini_api_key: str | None = None,
        openai_api_key: str | None = None,
        anthropic_api_key: str | None = None,
    ) -> None:
        self._provider = provider
        self._gemini_api_key = gemini_api_key
        self._openai_api_key = openai_api_key
        self._anthropic_api_key = anthropic_api_key

        self._gemini_client: Any | None = None
        self._openai_client: Any | None = None
        self._anthropic_client: Any | None = None

        if client is not None:
            mod_name = getattr(type(client), "__module__", "")
            if "anthropic" in mod_name:
                self._anthropic_client = client
                self._provider = "anthropic"
            elif "openai" in mod_name:
                self._openai_client = client
                self._provider = "openai"
            elif "genai" in mod_name or "google" in mod_name:
                self._gemini_client = client
                self._provider = "gemini"
            else:
                # Unrecognised module (wrappers, test doubles): trust `provider`, defaulting
                # to the Anthropic interface this class was written against.
                self._provider = provider or "anthropic"
                setattr(self, f"_{self._provider}_client", client)

    def _get_gemini_client(self) -> Any:
        if self._gemini_client is None:
            from google import genai

            from lankarag.config import get_settings

            key = (
                self._gemini_api_key
                or get_settings().gemini_api_key
                or os.getenv("GEMINI_API_KEY")
                or os.getenv("GOOGLE_API_KEY")
            )
            if not key or not key.strip():
                raise ValueError(
                    "Gemini API key not found. Please set GEMINI_API_KEY in your .env file."
                )
            self._gemini_client = genai.Client(api_key=key.strip())
        return self._gemini_client

    def _get_openai_client(self) -> Any:
        if self._openai_client is None:
            import openai

            from lankarag.config import get_settings

            key = (
                self._openai_api_key
                or get_settings().openai_api_key
                or os.getenv("OPENAI_API_KEY")
            )
            if not key or not key.strip():
                raise ValueError(
                    "OpenAI API key not found. Please set OPENAI_API_KEY in your .env file."
                )
            self._openai_client = openai.OpenAI(api_key=key.strip())
        return self._openai_client

    def _get_anthropic_client(self) -> Any:
        if self._anthropic_client is None:
            import anthropic

            from lankarag.config import get_settings

            key = (
                self._anthropic_api_key
                or get_settings().anthropic_api_key
                or os.getenv("ANTHROPIC_API_KEY")
            )
            if not key or not key.strip():
                raise ValueError(
                    "Anthropic API key not found. Please set ANTHROPIC_API_KEY in your .env file."
                )
            self._anthropic_client = anthropic.Anthropic(
                api_key=key.strip(), max_retries=3, timeout=120.0
            )
        return self._anthropic_client

    def _resolve_provider(self, model: str) -> str:
        if model.startswith("gemini"):
            return "gemini"
        if model.startswith("claude"):
            return "anthropic"
        if model.startswith(("gpt", "o1", "o3", "chatgpt")):
            return "openai"
        if self._provider and self._provider != "auto":
            return self._provider

        from lankarag.config import get_settings

        settings = get_settings()
        if settings.llm_provider and settings.llm_provider != "auto":
            return settings.llm_provider

        if settings.gemini_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            return "gemini"
        if settings.openai_api_key or os.getenv("OPENAI_API_KEY"):
            return "openai"
        if settings.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY"):
            return "anthropic"
        return "gemini"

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
        provider = self._resolve_provider(model)
        if provider == "gemini":
            return self._parse_gemini(
                model=model,
                system=system,
                user=user,
                output_format=output_format,
                max_tokens=max_tokens,
                effort=effort,
                purpose=purpose,
                ledger=ledger,
            )
        elif provider == "openai":
            return self._parse_openai(
                model=model,
                system=system,
                user=user,
                output_format=output_format,
                max_tokens=max_tokens,
                effort=effort,
                purpose=purpose,
                ledger=ledger,
            )
        elif provider == "anthropic":
            return self._parse_anthropic(
                model=model,
                system=system,
                user=user,
                output_format=output_format,
                max_tokens=max_tokens,
                effort=effort,
                purpose=purpose,
                ledger=ledger,
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

    def _parse_gemini(
        self,
        *,
        model: str,
        system: str,
        user: str,
        output_format: type[T],
        max_tokens: int,
        effort: str | None,
        purpose: str,
        ledger: UsageLedger | None,
    ) -> T:
        from google.genai import types

        client = self._get_gemini_client()
        thinking_budget = 0
        if effort == "medium":
            thinking_budget = 1024
        elif effort == "high":
            thinking_budget = 2048

        min_tokens = 2048 if thinking_budget == 0 else 4096
        effective_max_tokens = max(max_tokens, min_tokens)

        cfg = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=output_format,
            thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
            max_output_tokens=effective_max_tokens,
        )

        with tracing.observe(
            purpose, as_type="generation", model=model, input={"system": system, "user": user}
        ) as obs:
            t0 = time.perf_counter()
            resp = client.models.generate_content(
                model=model,
                contents=user,
                config=cfg,
            )
            latency = (time.perf_counter() - t0) * 1000

            u = getattr(resp, "usage_metadata", None)
            input_tokens = getattr(u, "prompt_token_count", 0) or 0
            output_tokens = getattr(u, "candidates_token_count", 0) or 0
            cached_tokens = getattr(u, "cached_content_token_count", 0) or 0

            usage = Usage(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cached_tokens,
                latency_ms=latency,
            )
            if ledger is not None:
                ledger.add(purpose, usage)

            candidate = resp.candidates[0] if resp.candidates else None
            finish_reason = getattr(candidate, "finish_reason", None)
            if str(finish_reason).upper() in ("SAFETY", "BLOCK", "RECITATION"):
                raise RefusalError(f"{model} declined: finish_reason={finish_reason}")
            if str(finish_reason).upper() in ("MAX_TOKENS", "LENGTH"):
                raise RuntimeError(
                    f"{purpose}: hit max_tokens limit ({max_tokens}); response truncated by {model}"
                )

            text = (resp.text or "").strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

            if not text:
                raise RuntimeError(
                    f"{purpose}: empty response from {model} (finish_reason={finish_reason})"
                )

            parsed_output = output_format.model_validate_json(text)

            obs.update(
                model=model,
                output=parsed_output.model_dump(),
                usage_details={"input": usage.input_tokens, "output": usage.output_tokens},
                cost_details={"total": usage.cost_usd},
                metadata={"latency_ms": round(latency, 1)},
            )
            return parsed_output

    def _parse_openai(
        self,
        *,
        model: str,
        system: str,
        user: str,
        output_format: type[T],
        max_tokens: int,
        effort: str | None,
        purpose: str,
        ledger: UsageLedger | None,
    ) -> T:
        client = self._get_openai_client()

        with tracing.observe(
            purpose, as_type="generation", model=model, input={"system": system, "user": user}
        ) as obs:
            t0 = time.perf_counter()
            resp = client.beta.chat.completions.parse(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format=output_format,
                max_tokens=max_tokens,
            )
            latency = (time.perf_counter() - t0) * 1000

            choice = resp.choices[0]
            if getattr(choice.message, "refusal", None):
                raise RefusalError(f"{model} declined: {choice.message.refusal}")

            parsed_output = choice.message.parsed
            if parsed_output is None:
                raise RuntimeError(f"{purpose}: no parsed output from {model}")

            u = resp.usage
            input_tokens = getattr(u, "prompt_tokens", 0) or 0
            output_tokens = getattr(u, "completion_tokens", 0) or 0
            details = getattr(u, "prompt_tokens_details", None)
            cache_read_tokens = getattr(details, "cached_tokens", 0) or 0

            usage = Usage(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cache_read_tokens,
                latency_ms=latency,
            )
            if ledger is not None:
                ledger.add(purpose, usage)

            obs.update(
                model=model,
                output=parsed_output.model_dump(),
                usage_details={"input": usage.input_tokens, "output": usage.output_tokens},
                cost_details={"total": usage.cost_usd},
                metadata={"latency_ms": round(latency, 1)},
            )
            return parsed_output

    def _parse_anthropic(
        self,
        *,
        model: str,
        system: str,
        user: str,
        output_format: type[T],
        max_tokens: int,
        effort: str | None,
        purpose: str,
        ledger: UsageLedger | None,
    ) -> T:
        client = self._get_anthropic_client()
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
                resp = client.beta.messages.parse(
                    betas=[_FALLBACK_BETA], fallbacks="default", **kwargs
                )
            else:
                resp = client.messages.parse(**kwargs)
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
