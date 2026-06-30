"""Small deterministic text utilities.

The benchmark avoids mandatory tokenizer dependencies so that CI and paper
reproduction stay cheap. Token counts are approximate but stable.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

TOKEN_RE = re.compile(r"[a-zA-Z0-9_./:-]+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def token_count(text: str) -> int:
    return len(tokenize(text))


def cosine_sparse(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(value * b.get(key, 0.0) for key, value in a.items())
    norm_a = math.sqrt(sum(value * value for value in a.values()))
    norm_b = math.sqrt(sum(value * value for value in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def counter_from_tokens(tokens: Iterable[str]) -> Counter[str]:
    return Counter(tokens)
