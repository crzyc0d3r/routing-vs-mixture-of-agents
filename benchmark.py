#!/usr/bin/env python3
"""Head-to-head benchmark: routing vs mixture of agents on the same prompt set.

For every prompt, both patterns run and the script accounts calls, tokens,
estimated dollars, and critical-path latency. The point is to make the
trade-off measurable: MoA buys answer quality with an N+1 cost/latency
multiplier, routing holds cost near single-model levels.

    python benchmark.py            # offline, deterministic
    python benchmark.py --live     # real API (OPENAI_API_KEY required)
    python benchmark.py --json out.json
"""

import argparse
import json

from common.llm_client import make_client
from moa.moa import run_moa
from router.router import run_router

PROMPTS = [
    "Write a Python function that merges two sorted lists without heapq.",
    "Why would a message queue beat direct HTTP calls between microservices? Compare trade-offs.",
    "Extract the fields name, date and total from this receipt text: 'ACME Store 2026-05-01 ... TOTAL $41.20' as JSON.",
    "Summarize the key points of the following change log in 3 bullets: v2 adds auth, fixes cache bug, drops py38.",
    "Brainstorm five name ideas for a developer tool that replays production traffic.",
    "What's a good way to onboard a new engineer to a legacy codebase?",
]


def run(live: bool) -> dict:
    client = make_client(live=live)
    rows = []
    for prompt in PROMPTS:
        r = run_router(client, prompt)
        m = run_moa(client, prompt)
        rows.append({
            "prompt": prompt,
            "router": {
                "intent": r.intent,
                "model": r.chosen_model,
                "calls": r.calls,
                "tokens": r.completion.prompt_tokens + r.completion.completion_tokens,
                "cost_usd": round(r.cost_usd, 6),
                "latency_s": round(r.completion.latency_s, 3),
            },
            "moa": {
                "calls": m.calls,
                "tokens": sum(c.prompt_tokens + c.completion_tokens
                              for c in m.proposals + [m.final]),
                "cost_usd": round(m.cost_usd, 6),
                "latency_s": round(m.slowest_proposer_s + m.final.latency_s, 3),
            },
        })
    totals = {
        pattern: {
            "calls": sum(row[pattern]["calls"] for row in rows),
            "tokens": sum(row[pattern]["tokens"] for row in rows),
            "cost_usd": round(sum(row[pattern]["cost_usd"] for row in rows), 6),
            "latency_s": round(sum(row[pattern]["latency_s"] for row in rows), 3),
        }
        for pattern in ("router", "moa")
    }
    return {"rows": rows, "totals": totals}


def print_table(report: dict) -> None:
    header = (f"{'#':<3}{'intent':<15}{'router model':<17}"
              f"{'r.calls':>8}{'r.cost$':>10}{'r.lat s':>9}"
              f"{'moa.calls':>10}{'moa.cost$':>11}{'moa.lat s':>10}")
    print(header)
    print("-" * len(header))
    for i, row in enumerate(report["rows"], 1):
        r, m = row["router"], row["moa"]
        print(f"{i:<3}{r['intent']:<15}{r['model']:<17}"
              f"{r['calls']:>8}{r['cost_usd']:>10.5f}{r['latency_s']:>9.2f}"
              f"{m['calls']:>10}{m['cost_usd']:>11.5f}{m['latency_s']:>10.2f}")
    t = report["totals"]
    print("-" * len(header))
    print(f"TOTAL router: {t['router']['calls']} calls, {t['router']['tokens']} tokens, "
          f"${t['router']['cost_usd']:.5f}, {t['router']['latency_s']:.2f}s summed critical path")
    print(f"TOTAL moa   : {t['moa']['calls']} calls, {t['moa']['tokens']} tokens, "
          f"${t['moa']['cost_usd']:.5f}, {t['moa']['latency_s']:.2f}s summed critical path")
    ratio = (t["moa"]["cost_usd"] / t["router"]["cost_usd"]) if t["router"]["cost_usd"] else 0
    print(f"\nMoA spent {ratio:.1f}x the router's budget on this prompt set. "
          "Whether the quality lift justifies it is workload-dependent — "
          "swap in your own prompts and judge.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="use a real API")
    ap.add_argument("--json", metavar="PATH", help="also dump the full report as JSON")
    args = ap.parse_args()

    report = run(live=args.live)
    print_table(report)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nfull report written to {args.json}")


if __name__ == "__main__":
    main()
