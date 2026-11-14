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


def recall_at_k(retrieved: Sequence[Key], expected: Sequence[Key], k: int) -> float:
    """Share of the (distinct) expected sources found in the top k."""
    targets = set(expected)
    if not targets:
        return 1.0
    return len(targets & set(retrieved[:k])) / len(targets)


def ndcg_at_k(retrieved: Sequence[Key], expected: Sequence[Key], k: int = 5) -> float:
    """Binary-relevance nDCG@k; a source counts once even if several chunks match it."""
    targets = set(expected)
    if not targets:
        return 0.0
    seen: set[Key] = set()
    dcg = 0.0
    for rank, key in enumerate(retrieved[:k], start=1):
        if key in targets and key not in seen:
            seen.add(key)
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(targets), k) + 1))
    return dcg / ideal


def precision_recall_f1(
    predicted: Sequence[bool], actual: Sequence[bool]
) -> tuple[float, float, float]:
    """For the positive class (here: "the question must be refused"). NaN when undefined."""
    tp = sum(p and a for p, a in zip(predicted, actual, strict=True))
    fp = sum(p and not a for p, a in zip(predicted, actual, strict=True))
    fn = sum(a and not p for p, a in zip(predicted, actual, strict=True))
    precision = tp / (tp + fp) if tp + fp else math.nan
    recall = tp / (tp + fn) if tp + fn else math.nan
    if math.isnan(precision) or math.isnan(recall) or precision + recall == 0:
        f1 = 0.0 if tp + fp + fn else math.nan
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1
