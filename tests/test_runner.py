import pytest

from caremind.evaluation.runner import QuestionResult, summarize, summary_table

A, B, C = ("a", "s"), ("b", "s"), ("c", "s")


def _result(**kw: object) -> QuestionResult:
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


def test_summarize_full_mode() -> None:
    results = [
        _result(retrieved=[A, B], cited=[A], input_tokens=900, output_tokens=100),
        _result(retrieved=[C, A], cited=[C], latency_ms=300.0),
        _result(
            should_refuse=True,
            refused=True,
            expected=[],
            retrieved=[],
            expected_route="off_topic",
            route="off_topic",
        ),
        _result(
            category="damage",
            expected_route="repair",
            route="care",
            expected_service_type="repair",
            service_type="cobbler",
            retrieved=[B],
        ),
    ]
    s = summarize("v", "full", results)
    assert s.n == 4
    assert s.hit_at_5 == pytest.approx(2 / 3)
    assert s.mrr_at_5 == pytest.approx((1 + 0.5 + 0) / 3)
    assert s.correct_refusal_rate == 1.0
    assert s.false_refusal_rate == 0.0
    assert s.router_accuracy == 0.75
    assert s.service_type_accuracy == 0.0
    assert s.citation_precision == 0.5
    assert s.latency_p50_ms == 100.0
    assert s.avg_tokens == 250.0


def test_summarize_retrieval_mode_has_no_llm_metrics() -> None:
    s = summarize("dense", "retrieval", [_result(mode="retrieval", route=None)])
    assert s.router_accuracy is None
    assert s.avg_tokens is None
    table = summary_table([s])
    assert "Router acc." not in table
    assert "| `dense` | 100.0% | 1.000 |" in table
