from caremind.evaluation.comparison import compare_results, comparison_markdown
from tests.test_summary import A, B, result


def _run(hits: list[bool]) -> list:  # type: ignore[type-arg]
    return [
        result(id=f"q{i}", mode="retrieval", route=None, retrieved=[A] if hit else [B])
        for i, hit in enumerate(hits)
    ]


def test_identical_runs_are_not_significantly_different() -> None:
    run = _run([True] * 20 + [False] * 20)
    hit = next(c for c in compare_results(run, run, "retrieval", 5) if c.name == "hit_at_1")
    assert hit.diff == 0.0
    assert not hit.significant
    assert hit.p_value == 1.0


def test_clear_improvement_is_significant() -> None:
    a = _run([True] * 10 + [False] * 30)
    b = _run([True] * 40)
    comparisons = compare_results(a, b, "retrieval", 5)
    hit = next(c for c in comparisons if c.name == "hit_at_1")
    assert hit.diff == 0.75
    assert hit.significant
    assert hit.p_value is not None
    assert hit.p_value < 0.001
    table = comparison_markdown("A", "B", comparisons)
    assert "| Hit@1 | 25.0% | 100.0% | +75.0 pts |" in table
    assert "**significant**" in table
