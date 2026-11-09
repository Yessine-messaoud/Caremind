"""Evaluation metrics (pure functions).

Retrieval metrics compare retrieved `(doc_id, section)` keys with the hand-labelled
expected sources. `context_precision` and `context_recall` follow RAGAS's definitions
but use the labelled sources as ground truth instead of an LLM judge (ID-based variant).
"""

import math
from collections.abc import Sequence

Key = tuple[str, str]


def hit_at_k(retrieved: Sequence[Key], expected: Sequence[Key]) -> bool:
    return any(k in expected for k in retrieved)


def reciprocal_rank(retrieved: Sequence[Key], expected: Sequence[Key]) -> float:
    for rank, key in enumerate(retrieved, start=1):
        if key in expected:
            return 1.0 / rank
    return 0.0


def context_precision(retrieved: Sequence[Key], expected: Sequence[Key]) -> float:
    """Rank-aware precision: mean of precision@i over the positions i of relevant chunks."""
    relevant_seen = 0
    total = 0.0
    for i, key in enumerate(retrieved, start=1):
        if key in expected:
            relevant_seen += 1
            total += relevant_seen / i
    return total / relevant_seen if relevant_seen else 0.0


def context_recall(retrieved: Sequence[Key], expected: Sequence[Key]) -> float:
    """Share of expected sources present in the retrieved context."""
    if not expected:
        return 1.0
    found = set(retrieved)
    return sum(1 for k in set(expected) if k in found) / len(set(expected))


def citation_precision(cited: Sequence[Key], expected: Sequence[Key]) -> float | None:
    """Share of cited sources that are expected sources (None when nothing is cited)."""
    if not cited:
        return None
    return sum(1 for k in cited if k in expected) / len(cited)


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolation percentile (p in [0, 100]); NaN for an empty sequence."""
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def rate(flags: Sequence[bool]) -> float:
    return sum(flags) / len(flags) if flags else math.nan
