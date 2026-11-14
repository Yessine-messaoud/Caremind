import math

import pytest

from caremind.evaluation.metrics import (
    citation_precision,
    context_precision,
    context_recall,
    hit_at_k,
    mean,
    ndcg_at_k,
    percentile,
    precision_recall_f1,
    rate,
    recall_at_k,
    reciprocal_rank,
)

A, B, C, D = ("a", "s"), ("b", "s"), ("c", "s"), ("d", "s")


def test_hit_and_reciprocal_rank() -> None:
    assert hit_at_k([C, A], [A])
    assert not hit_at_k([C, D], [A])
    assert reciprocal_rank([C, A, B], [A, B]) == 0.5
    assert reciprocal_rank([C], [A]) == 0.0


def test_context_precision_rewards_early_relevant_chunks() -> None:
    assert context_precision([A, B, C], [A, B]) == 1.0
    assert context_precision([C, A], [A]) == 0.5
    assert context_precision([A, C, B], [A, B]) == pytest.approx((1 + 2 / 3) / 2)
    assert context_precision([C, D], [A]) == 0.0


def test_context_recall() -> None:
    assert context_recall([A, C], [A, B]) == 0.5
    assert context_recall([A, B], [A, B]) == 1.0
    assert context_recall([C], []) == 1.0


def test_citation_precision() -> None:
    assert citation_precision([A, C], [A]) == 0.5
    assert citation_precision([], [A]) is None


def test_percentile_and_aggregates() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 50) == 2.5
    assert percentile(values, 0) == 1.0
    assert percentile(values, 100) == 4.0
    assert percentile([5.0], 95) == 5.0
    assert math.isnan(percentile([], 50))
    assert mean([1.0, 3.0]) == 2.0
    assert rate([True, False, True, True]) == 0.75
    assert math.isnan(rate([]))


def test_recall_at_k() -> None:
    retrieved = [("a", "s"), ("x", "s"), ("b", "s")]
    expected = [("a", "s"), ("b", "s")]
    assert recall_at_k(retrieved, expected, 1) == 0.5
    assert recall_at_k(retrieved, expected, 3) == 1.0
    assert recall_at_k(retrieved, [], 3) == 1.0


def test_ndcg_at_k() -> None:
    expected = [("a", "s")]
    assert ndcg_at_k([("a", "s"), ("x", "s")], expected, 5) == 1.0
    assert ndcg_at_k([("x", "s"), ("a", "s")], expected, 5) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k([("x", "s")], expected, 5) == 0.0
    # Two chunks of the same expected section count once.
    two = [("a", "s"), ("b", "s")]
    assert ndcg_at_k([("a", "s"), ("a", "s"), ("b", "s")], two, 5) == pytest.approx(
        (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    )


def test_precision_recall_f1() -> None:
    predicted = [True, True, False, False]
    actual = [True, False, True, False]
    assert precision_recall_f1(predicted, actual) == (0.5, 0.5, 0.5)
    p, r, f1 = precision_recall_f1([False, False], [True, False])
    assert math.isnan(p)
    assert r == 0.0
    assert f1 == 0.0
