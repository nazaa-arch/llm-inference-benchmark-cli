"""Token pricing catalog and cost estimation helpers (USD per 1M tokens)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class ModelPrice:
    model: str
    provider: str
    input_per_1m: float
    output_per_1m: float


MODEL_PRICING: Dict[str, ModelPrice] = {
    "gemini-3.5-flash-lite": ModelPrice("gemini-3.5-flash-lite", "google", 0.10, 0.40),
    "gemini-2.5-pro": ModelPrice("gemini-2.5-pro", "google", 1.25, 10.00),
    "gpt-4o-mini": ModelPrice("gpt-4o-mini", "openai", 0.15, 0.60),
    "gpt-4o": ModelPrice("gpt-4o", "openai", 2.50, 10.00),
    "claude-sonnet": ModelPrice("claude-sonnet", "anthropic", 3.00, 15.00),
    "local-ollama": ModelPrice("local-ollama", "ollama", 0.00, 0.00),
}


def get_model_price(model: str, custom_catalog: Optional[Dict[str, ModelPrice]] = None) -> ModelPrice:
    catalog = custom_catalog or MODEL_PRICING
    if model in catalog:
        return catalog[model]
    for key, price in catalog.items():
        if key in model.lower():
            return price
    return ModelPrice(model=model, provider="custom", input_per_1m=0.0, output_per_1m=0.0)


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    custom_catalog: Optional[Dict[str, ModelPrice]] = None,
) -> float:
    price = get_model_price(model, custom_catalog=custom_catalog)
    return (prompt_tokens / 1_000_000.0) * price.input_per_1m + (
        completion_tokens / 1_000_000.0
    ) * price.output_per_1m
