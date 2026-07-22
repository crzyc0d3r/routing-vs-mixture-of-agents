#!/usr/bin/env python3
"""Run a single prompt through the router, the mixture of agents, or both.

Examples:
    python demo.py --prompt "Write a Python function that merges two sorted lists"
    python demo.py --pattern moa --prompt "Compare SQL and NoSQL for event logging"
    python demo.py --pattern both --live   # requires OPENAI_API_KEY
"""

import argparse

from common.llm_client import make_client
from moa.moa import run_moa
from router.router import run_router

DEFAULT_PROMPT = "Compare event sourcing and CRUD for an audit-heavy fintech backend."


def show_router(client, prompt: str) -> None:
    res = run_router(client, prompt)
    print("=" * 72)
    print("PATTERN: LLM ROUTING  (1 model call)")
    print(f"intent            : {res.intent}")
    print("ranking           : " + " > ".join(
        f"{r.spec.name}(score={r.score})" for r in res.ranking))
    print(f"chosen model      : {res.chosen_model}")
    print(f"tokens (in/out)   : {res.completion.prompt_tokens}/{res.completion.completion_tokens}")
    print(f"est. cost         : ${res.cost_usd:.6f}")
    print(f"latency           : {res.completion.latency_s:.2f}s")
    print(f"answer            : {res.completion.text[:300]}")


def show_moa(client, prompt: str) -> None:
    res = run_moa(client, prompt)
    print("=" * 72)
    print(f"PATTERN: MIXTURE OF AGENTS  ({res.calls} model calls)")
    for p in res.proposals:
        print(f"proposer {p.model:<16}: {p.completion_tokens} tok out, {p.latency_s:.2f}s")
    print(f"aggregator        : {res.final.model}")
    print(f"est. cost (total) : ${res.cost_usd:.6f}")
    print(f"critical path     : {res.slowest_proposer_s + res.final.latency_s:.2f}s "
          "(slowest proposer + aggregator)")
    print(f"final answer      : {res.final.text[:300]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--pattern", choices=["router", "moa", "both"], default="both")
    ap.add_argument("--live", action="store_true",
                    help="Call a real OpenAI-compatible API instead of the offline mock")
    args = ap.parse_args()

    client = make_client(live=args.live)
    print(f"prompt: {args.prompt!r}\nbackend: {'live API' if args.live else 'offline mock'}")
    if args.pattern in ("router", "both"):
        show_router(client, args.prompt)
    if args.pattern in ("moa", "both"):
        show_moa(client, args.prompt)


if __name__ == "__main__":
    main()
