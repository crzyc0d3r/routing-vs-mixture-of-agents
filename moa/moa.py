"""Mixture of Agents (MoA): N proposers answer in parallel, one aggregator
synthesizes the final response.

Contrast with routing: every proposer runs on every request, so you pay for
N+1 calls and wait for the slowest proposer, in exchange for answers that can
beat any single member model. Benchmarks such as Nous Research's HermesBench
have reported MoA presets scoring several points above the best individual
model — the benchmark here lets you measure what that costs.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from common.catalog import price_usd
from common.llm_client import Completion

DEFAULT_PROPOSERS = ["fast-small", "general-medium", "coder-medium"]
DEFAULT_AGGREGATOR = "frontier-large"

AGGREGATOR_SYSTEM = (
    "You are the aggregator in a mixture-of-agents system. You receive several "
    "candidate responses to the same user request, produced independently by "
    "different models. Critically evaluate them: keep what is accurate and "
    "well-reasoned, discard errors and filler, resolve disagreements, and "
    "produce ONE final answer that is better than any single candidate. Do not "
    "mention the candidates or this process in the final answer."
)


@dataclass
class MoAResult:
    proposals: list[Completion]
    final: Completion
    cost_usd: float
    calls: int
    slowest_proposer_s: float
    pattern: str = field(default="moa")


def _proposal_block(proposals: list[Completion]) -> str:
    parts = []
    for i, p in enumerate(proposals, 1):
        parts.append(f"--- Candidate {i} (from {p.model}) ---\n{p.text}")
    return "\n\n".join(parts)


def run_moa(
    client,
    prompt: str,
    proposers: list[str] | None = None,
    aggregator: str = DEFAULT_AGGREGATOR,
    max_tokens: int = 400,
) -> MoAResult:
    proposers = proposers or DEFAULT_PROPOSERS

    # Layer 1: independent proposals (parallel fan-out).
    with ThreadPoolExecutor(max_workers=len(proposers)) as pool:
        proposals = list(pool.map(
            lambda m: client.complete(
                m, [{"role": "user", "content": prompt}], max_tokens=max_tokens),
            proposers,
        ))

    # Layer 2: aggregation.
    agg_messages = [
        {"role": "system", "content": AGGREGATOR_SYSTEM},
        {"role": "user", "content": (
            f"User request:\n{prompt}\n\n"
            f"Candidate responses:\n\n{_proposal_block(proposals)}\n\n"
            "Write the single best final answer."
        )},
    ]
    final = client.complete(aggregator, agg_messages, max_tokens=max_tokens)

    cost = sum(price_usd(c.model, c.prompt_tokens, c.completion_tokens)
               for c in proposals + [final])
    return MoAResult(
        proposals=proposals,
        final=final,
        cost_usd=cost,
        calls=len(proposals) + 1,
        slowest_proposer_s=max(p.latency_s for p in proposals),
    )
