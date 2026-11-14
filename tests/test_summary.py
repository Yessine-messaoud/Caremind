import math

import pytest

from caremind.evaluation.summary import (
    QuestionResult,
    citation_validity,
    no_citation_rate,
    summarize,
    summary_dict,
    summary_markdown,
)

A, B, C = ("a", "s"), ("b", "s"), ("c", "s")


def result(**kw: object) -> QuestionResult:
    data: dict[str, object] = {
        "id": "q",
        "category": "care",
        "variant": "v",
        "mode": "full",
        "should_refuse": False,
        "refused": False,
        "expected_route": "care",
        "route": "care",
        "retrieved": [A],
        "expected": [A],
        "latency_ms": 100.0,
    }
    data.update(kw)
    return QuestionResult.model_validate(data)


FULL = [
    result(id="q1", retrieved=[A, B], cited=[A], raw_citations=[1, 1], n_sources=2),
    result(id="q2", retrieved=[C, A], cited=[], raw_citations=[7], n_sources=2, latency_ms=300.0),
    result(
        id="q3",
        category="off_topic",
        should_refuse=True,
        refused=True,
        expected=[],
        retrieved=[],
        expected_route="off_topic",
        route="off_topic",
    ),
    result(
        id="q4",
        category="unanswerable",
        should_refuse=True,
        refused=False,
        expected=[],
        retrieved=[B],
        faithfulness=0.5,
        answer_relevancy=0.8,
    ),
    result(
        id="q5",
        category="damage",
        expected_route="repair",
        route="care",
        expected_service_type="repair",
        service_type="cobbler",
        retrieved=[B],
        refused=True,
    ),
]


def test_summarize_full_mode_metrics() -> None:
    s = summarize(FULL, "full", top_k=5, n_resamples=200)
    assert s["hit_at_1"].value == pytest.approx(1 / 3)
    assert s["hit_at_2"].value == pytest.approx(2 / 3)
    assert s["hit_at_2"].n == 3
    assert s["mrr"].value == pytest.approx((1 + 0.5 + 0) / 3)
    # refusal: predicted [F, F, T, F, T] vs actual [F, F, T, T, F]
    assert s["refusal_precision"].value == 0.5
    assert s["refusal_recall"].value == 0.5
    assert s["refusal_f1"].value == 0.5
    assert s["false_refusal_rate"].value == pytest.approx(1 / 3)
    assert s["router_accuracy"].value == 0.8
    assert s["service_type_accuracy"].value == 0.0
    assert s["service_type_accuracy"].n == 1
    assert s["citation_validity"].value == pytest.approx(2 / 3)
    assert s["faithfulness"].value == 0.5
    assert s["latency_p50_ms"].value == 100.0
    for m in s.values():
        if not math.isnan(m.low):
            assert m.low <= m.value + 1e-9
            assert m.value <= m.high + 1e-9


def test_citation_helpers() -> None:
    assert citation_validity([result(raw_citations=[1, 2, 3], n_sources=2)]) == pytest.approx(2 / 3)
    assert math.isnan(citation_validity([result()]))
    assert no_citation_rate([result(cited=[A]), result(cited=[]), result(refused=True)]) == 0.5


def test_retrieval_mode_goes_to_k10_without_llm_metrics() -> None:
    s = summarize([result(mode="retrieval", route=None)], "retrieval", top_k=5, n_resamples=50)
    assert "hit_at_10" in s
    assert "recall_at_10" in s
    assert "router_accuracy" not in s
    assert "faithfulness" not in s


def test_repeats_are_averaged_and_spread_reported() -> None:
    results = [
        result(id="q1", repeat=0, retrieved=[A]),
        result(id="q1", repeat=1, retrieved=[B]),
        result(id="q2", repeat=0, retrieved=[A]),
        result(id="q2", repeat=1, retrieved=[A]),
    ]
    s = summarize(results, "full", top_k=5, n_resamples=100)
    hit = s["hit_at_1"]
    assert hit.n == 2  # questions, not results
    assert hit.value == pytest.approx(0.75)  # mean of repeats (1.0 and 0.5)
    assert hit.repeat_mean == pytest.approx(0.75)
    assert hit.repeat_std == pytest.approx(math.sqrt(0.125))
    table = summary_markdown("t", s, repeats=2)
    assert "Mean ± std over 2 repeats" in table
    assert "| Hit@1 | 75.0% |" in table


def test_summary_dict_is_json_safe() -> None:
    dumped = summary_dict(summarize([result()], "full", top_k=5, n_resamples=10))
    assert dumped["faithfulness"]["value"] is None
