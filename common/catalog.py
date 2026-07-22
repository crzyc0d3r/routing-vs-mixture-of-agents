"""Model catalog: pricing, latency profiles, and capability tiers.

Prices are illustrative (USD per 1M tokens) and easy to edit. The router's
cost ranker and the benchmark's cost accounting both read from this table,
so swapping in your own providers/models is a one-file change.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    input_price: float   # USD per 1M input tokens
    output_price: float  # USD per 1M output tokens
    base_latency_ms: int  # typical time-to-first-token + overhead
    # 1 (weak) .. 5 (frontier) per intent category
    quality: dict = field(default_factory=dict)


# Intent categories used across the project.
INTENTS = ("code", "reasoning", "extraction", "summarization", "creative", "chat")

CATALOG: dict[str, ModelSpec] = {
    "frontier-large": ModelSpec(
        name="frontier-large",
        provider="acme",
        input_price=3.00,
        output_price=15.00,
        base_latency_ms=900,
        quality={"code": 5, "reasoning": 5, "extraction": 5,
                 "summarization": 5, "creative": 5, "chat": 5},
    ),
    "coder-medium": ModelSpec(
        name="coder-medium",
        provider="acme",
        input_price=0.80,
        output_price=4.00,
        base_latency_ms=500,
        quality={"code": 5, "reasoning": 3, "extraction": 3,
                 "summarization": 3, "creative": 2, "chat": 3},
    ),
    "general-medium": ModelSpec(
        name="general-medium",
        provider="acme",
        input_price=0.60,
        output_price=2.40,
        base_latency_ms=450,
        quality={"code": 3, "reasoning": 4, "extraction": 4,
                 "summarization": 4, "creative": 4, "chat": 4},
    ),
    "fast-small": ModelSpec(
        name="fast-small",
        provider="acme",
        input_price=0.10,
        output_price=0.40,
        base_latency_ms=180,
        quality={"code": 2, "reasoning": 2, "extraction": 4,
                 "summarization": 4, "creative": 2, "chat": 4},
    ),
}


def price_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    spec = CATALOG[model]
    return (prompt_tokens * spec.input_price
            + completion_tokens * spec.output_price) / 1_000_000
