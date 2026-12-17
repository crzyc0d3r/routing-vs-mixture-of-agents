# Model routing vs. mixture of agents

Compare two ways to answer a request with multiple available language models. Route it to one model or ask several models for proposals and combine their answers. Measure the difference in calls, latency and cost.

**LLM Routing** reads each prompt *before* spending money: a cheap intent classifier labels the request, a cost ranker weighs latency, token price, and capability across the model catalog, and **exactly one** model is called. Every other model stays idle. Cost and latency stay near single-model levels, and each intent lands on the best affordable specialist.

**Mixture of Agents (MoA)** spends more to (potentially) get more: several "proposer" models answer the same prompt independently and in parallel, then a single aggregator model reads all candidate answers and synthesizes one final response. You pay for N+1 calls and wait for the slowest proposer, but the aggregate can beat any individual member — Nous Research's HermesBench reported an MoA preset scoring roughly 6 points (8–11%) above its best single model.

This repo implements both patterns behind one client interface, plus a benchmark that accounts calls, tokens, estimated dollars, and critical-path latency for each pattern on the same prompt set. A deterministic offline mock backend means everything runs with **zero API keys and zero dependencies**; flip on `--live` to run against any OpenAI-compatible endpoint.

For a production-grade implementation of the routing side (an out-of-process proxy with learned routing models), see the open-source [Plano](https://github.com/katanemo/plano) project, which inspired the router here.

## Architecture

![Model routing vs. mixture of agents · Architecture and data flow](docs/architecture.svg)

## Code map

| File | Responsibility |
|---|---|
| [`common/catalog.py`](common/catalog.py) | Model catalog: per-token pricing, latency profiles, per-intent quality tiers. Single source of truth for both patterns' cost accounting. |
| [`common/llm_client.py`](common/llm_client.py) | Client abstraction. `MockClient` = deterministic offline backend (no deps, no keys); `OpenAICompatClient` = any OpenAI-compatible API via `OPENAI_API_KEY` / `OPENAI_BASE_URL`. |
| [`router/intent.py`](router/intent.py) | Stage 1 of routing: cheap keyword/pattern intent classifier (`code`, `reasoning`, `extraction`, `summarization`, `creative`, `chat`). Swappable for a learned classifier. |
| [`router/ranker.py`](router/ranker.py) | Stage 2 of routing: shortlist models clearing a quality bar for the intent, rank by weighted cost + latency + quality headroom. |
| [`router/router.py`](router/router.py) | Glue: classify → rank → call the single winning model → account cost. |
| [`moa/moa.py`](moa/moa.py) | The MoA pipeline: parallel proposer fan-out (`ThreadPoolExecutor`), aggregator synthesis prompt, N+1 cost accounting. |
| [`demo.py`](demo.py) | Run one prompt through either or both patterns with full decision traces. |
| [`benchmark.py`](benchmark.py) | Head-to-head run over a fixed prompt set; table + optional JSON report of calls/tokens/cost/latency per pattern. |

How the pieces fit: both `router/router.py` and `moa/moa.py` depend only on the client interface in `common/llm_client.py` and the price table in `common/catalog.py`; `demo.py` and `benchmark.py` are thin front-ends over the two pipeline entry points (`run_router`, `run_moa`).

## Run it

```bash
# offline, deterministic, no installs needed (Python 3.10+)
python demo.py --prompt "Write a Python function that merges two sorted lists"
python demo.py --pattern moa --prompt "Compare SQL and NoSQL for event logging"
python benchmark.py --json report.json

# against a real API (any OpenAI-compatible endpoint)
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...        # placeholder — bring your own key
export OPENAI_BASE_URL=...          # optional, defaults to api.openai.com
python benchmark.py --live
```

For `--live` mode, map the catalog names (`frontier-large`, `coder-medium`, `general-medium`, `fast-small`) to your provider's real model IDs in `common/llm_client.py` (`MODEL_ID_MAP`), and update prices in `common/catalog.py` to match your provider.

## Reading the results

The benchmark prints per-prompt and total lines like:

```
TOTAL router: 6 calls,  ~N tokens, $X, critical path T1
TOTAL moa   : 24 calls, ~4N tokens, $4X, critical path T2
```

For $`R`$ requests and $`P`$ proposers, routing makes $`R`$ model calls and MoA makes $`R(P+1)`$, including one aggregation call per request. Compare the measured cost of each approach and decide whether the quality gain on *your* workload justifies its multiplier — this harness is the scaffolding for answering that with your own prompts and a judge of your choice.

## Upstream references

- [Plano](https://github.com/katanemo/plano) — AI-native proxy with production LLM routing (intent/preference-based model selection).
- [Mixture-of-Agents (Wang et al., 2024)](https://arxiv.org/abs/2406.04692) — the paper that introduced layered proposer/aggregator MoA.
