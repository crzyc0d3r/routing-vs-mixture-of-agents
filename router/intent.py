"""Intent classification: the first stage of the routing pipeline.

A router reads the prompt BEFORE any expensive model is called, so the
classifier must be cheap. This implementation is a transparent keyword/pattern
scorer over the intent categories in the catalog. Production routers (see the
Plano project linked in the README) train a small dedicated model for this;
the interface here is deliberately identical so you can swap one in.
"""

from __future__ import annotations

import re

from common.catalog import INTENTS

_PATTERNS: dict[str, list[str]] = {
    "code": [
        r"\bcode\b", r"\bfunction\b", r"\bpython\b", r"\bjavascript\b", r"\bbug\b",
        r"\brefactor\b", r"\bimplement\b", r"\bregex\b", r"\bsql\b", r"\bapi\b",
        r"\bunit test", r"\bclass\b", r"\bcompile\b", r"\bstack trace\b",
    ],
    "reasoning": [
        r"\bwhy\b", r"\bprove\b", r"\bstep[- ]by[- ]step\b", r"\blogic\b",
        r"\btrade-?offs?\b", r"\bcompare\b", r"\bmath\b", r"\bcalculate\b",
        r"\bplan\b", r"\bstrategy\b", r"\bdecide\b",
    ],
    "extraction": [
        r"\bextract\b", r"\bparse\b", r"\bjson\b", r"\bfields?\b", r"\btable\b",
        r"\blist all\b", r"\bpull out\b", r"\bstructured\b",
    ],
    "summarization": [
        r"\bsummar", r"\btl;?dr\b", r"\bcondense\b", r"\bshorten\b",
        r"\bkey points\b", r"\bbrief\b", r"\bdigest\b",
    ],
    "creative": [
        r"\bstory\b", r"\bpoem\b", r"\bslogan\b", r"\bbrainstorm\b",
        r"\bname ideas\b", r"\bwrite a\b.*\b(post|essay|song|tagline)\b",
    ],
}


def classify(prompt: str) -> tuple[str, dict[str, int]]:
    """Return (intent, per-intent scores). Falls back to 'chat'."""
    lowered = prompt.lower()
    scores = {intent: 0 for intent in INTENTS}
    for intent, patterns in _PATTERNS.items():
        for pat in patterns:
            if re.search(pat, lowered):
                scores[intent] += 1
    best = max(scores, key=lambda k: scores[k])
    if scores[best] == 0:
        return "chat", scores
    return best, scores
