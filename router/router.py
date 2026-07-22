"""LLM router: classify intent -> rank by cost/latency/quality -> call ONE model.

The defining property of this pattern: for every request, exactly one model
executes. Cost and latency stay close to single-model levels while quality
tracks the best affordable specialist for each intent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from common.catalog import price_usd
from common.llm_client import Completion
from router.intent import classify
from router.ranker import RankedModel, rank


@dataclass
class RouteResult:
    intent: str
    chosen_model: str
    ranking: list[RankedModel]
    completion: Completion
    cost_usd: float
    calls: int = 1
    pattern: str = field(default="router")


def run_router(client, prompt: str, max_tokens: int = 400) -> RouteResult:
    intent, _scores = classify(prompt)
    ranking = rank(intent, est_prompt_tokens=max(1, len(prompt) // 4),
                   est_completion_tokens=max_tokens)
    chosen = ranking[0].spec.name
    completion = client.complete(
        chosen,
        [{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )
    cost = price_usd(chosen, completion.prompt_tokens, completion.completion_tokens)
    return RouteResult(
        intent=intent,
        chosen_model=chosen,
        ranking=ranking,
        completion=completion,
        cost_usd=cost,
    )
