"""Cost ranker: the second stage of the routing pipeline.

Given the classified intent, shortlist models that clear a quality bar for
that intent, then rank the shortlist by a weighted blend of estimated cost,
latency, and quality headroom. Exactly one model wins; the rest are never
called — that idleness is where routing's savings come from.
"""

from __future__ import annotations

from dataclasses import dataclass

from common.catalog import CATALOG, ModelSpec


@dataclass
class RankedModel:
    spec: ModelSpec
    score: float          # lower is better
    est_cost_usd: float
    quality: int


def rank(
    intent: str,
    est_prompt_tokens: int,
    est_completion_tokens: int = 300,
    min_quality: int = 3,
    w_cost: float = 1.0,
    w_latency: float = 0.3,
    w_quality: float = 0.5,
) -> list[RankedModel]:
    """Rank eligible models for an intent (best first)."""
    ranked: list[RankedModel] = []
    eligible = [s for s in CATALOG.values() if s.quality.get(intent, 0) >= min_quality]
    if not eligible:  # nothing clears the bar: fall back to best-quality overall
        eligible = sorted(CATALOG.values(),
                          key=lambda s: s.quality.get(intent, 0), reverse=True)[:1]

    max_cost = max(
        (est_prompt_tokens * s.input_price + est_completion_tokens * s.output_price)
        for s in eligible
    ) or 1.0
    max_latency = max(s.base_latency_ms for s in eligible) or 1

    for spec in eligible:
        cost = est_prompt_tokens * spec.input_price + est_completion_tokens * spec.output_price
        norm_cost = cost / max_cost
        norm_latency = spec.base_latency_ms / max_latency
        quality_headroom = (5 - spec.quality.get(intent, 0)) / 5  # penalize weaker models
        score = w_cost * norm_cost + w_latency * norm_latency + w_quality * quality_headroom
        ranked.append(RankedModel(
            spec=spec,
            score=round(score, 4),
            est_cost_usd=round(cost / 1_000_000, 6),
            quality=spec.quality.get(intent, 0),
        ))
    ranked.sort(key=lambda r: r.score)
    return ranked
