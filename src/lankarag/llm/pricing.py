"""USD per million tokens (Anthropic first-party API list prices, 2026-09)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    cache_write: float  # 5-minute TTL


PRICES = {
    # Anthropic
    "claude-opus-5-5": Price(4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": Price(2.00, 10.00, 0.20, 2.50),
    "claude-haiku-4-5": Price(1.00, 5.00, 0.10, 1.25),
    "claude-fable-5-1": Price(10.00, 50.00, 0.25, 12.50),
    # Google Gemini
    "gemini-3.8-flash": Price(0.15, 0.60, 0.0375, 0.15),
    "gemini-2.5-flash": Price(0.15, 0.60, 0.0375, 0.15),
    "gemini-2.0-flash": Price(0.10, 0.40, 0.025, 0.10),
    "gemini-1.5-flash": Price(0.075, 0.30, 0.01875, 0.075),
    "gemini-1.5-pro": Price(1.25, 5.00, 0.3125, 1.25),
    # OpenAI
    "gpt-4o": Price(2.50, 10.00, 1.25, 2.50),
    "gpt-4o-mini": Price(0.15, 0.60, 0.075, 0.15),
}


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read: int = 0,
    cache_write: int = 0,
) -> float:
    # Served model ids can carry a date suffix (claude-haiku-4-5-20251001).
    price = next((p for k, p in PRICES.items() if model.startswith(k)), None)
    if price is None:
        return 0.0
    return (
        input_tokens * price.input
        + output_tokens * price.output
        + cache_read * price.cache_read
        + cache_write * price.cache_write
    ) / 1e6
