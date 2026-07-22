"""LLM client abstraction with two backends.

- MockClient (default): deterministic, offline, zero-dependency. Lets you run
  the demo and benchmark without any API key, with realistic-ish token counts
  and latencies derived from the model catalog.
- OpenAICompatClient: any OpenAI-compatible endpoint. Set OPENAI_API_KEY
  (placeholder — bring your own key) and optionally OPENAI_BASE_URL, and map
  catalog names to real model IDs via MODEL_ID_MAP or the --model-map flag.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass

from .catalog import CATALOG


@dataclass
class Completion:
    model: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


def _approx_tokens(text: str) -> int:
    # Cheap approximation good enough for comparative accounting.
    return max(1, len(text) // 4)


class MockClient:
    """Deterministic offline backend.

    The reply is a stable function of (model, prompt), so benchmark numbers
    are reproducible run-to-run and the aggregator genuinely receives
    different proposals from different "models".
    """

    def complete(self, model: str, messages: list[dict], max_tokens: int = 400) -> Completion:
        spec = CATALOG[model]
        prompt_text = json.dumps(messages, sort_keys=True)
        seed = hashlib.sha256(f"{model}|{prompt_text}".encode()).hexdigest()
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")

        flavor = {
            "frontier-large": "a thorough, step-by-step",
            "coder-medium": "a code-focused",
            "general-medium": "a balanced",
            "fast-small": "a concise",
        }.get(model, "a generic")
        text = (
            f"[{model}] Here is {flavor} answer (sig {seed[:8]}): "
            f"{user[:160]} -> analysis point A ({seed[8:12]}), "
            f"point B ({seed[12:16]}), conclusion ({seed[16:20]})."
        )
        # Deterministic length variation per model+prompt.
        text += " Detail." * (int(seed[:2], 16) % 20)

        latency = spec.base_latency_ms / 1000.0
        time.sleep(min(latency, 0.05))  # token gesture so wall-clock ordering is visible
        return Completion(
            model=model,
            text=text,
            prompt_tokens=_approx_tokens(prompt_text),
            completion_tokens=_approx_tokens(text),
            latency_s=latency,
        )


class OpenAICompatClient:
    """Backend for any OpenAI-compatible API (bring your own key)."""

    def __init__(self, model_id_map: dict[str, str] | None = None):
        try:
            from openai import OpenAI  # lazy import: offline mode has no deps
        except ImportError as e:
            raise SystemExit(
                "The 'openai' package is required for --live mode: pip install openai"
            ) from e
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit("Set OPENAI_API_KEY to use --live mode (placeholder; never commit keys).")
        self._client = OpenAI(
            api_key=api_key,
            base_url=os.environ.get("OPENAI_BASE_URL") or None,
        )
        # Map catalog names -> real model IDs at your provider.
        self.model_id_map = model_id_map or {name: name for name in CATALOG}

    def complete(self, model: str, messages: list[dict], max_tokens: int = 400) -> Completion:
        start = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model_id_map.get(model, model),
            messages=messages,
            max_tokens=max_tokens,
        )
        latency = time.perf_counter() - start
        usage = resp.usage
        return Completion(
            model=model,
            text=resp.choices[0].message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0),
            completion_tokens=getattr(usage, "completion_tokens", 0),
            latency_s=latency,
        )


def make_client(live: bool = False):
    return OpenAICompatClient() if live else MockClient()
