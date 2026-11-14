from collections import Counter
from pathlib import Path

import pytest

from caremind.evaluation.annotation import (
    Annotation,
    agreement_markdown,
    append_annotation,
    judge_agreement,
    load_annotations,
    relevance_bucket,
    stratified_sample,
)
from tests.test_summary import result

RESULTS = [
    result(id=f"{cat}-{i}", category=cat, repeat=rep)
    for cat, n in (
        ("care", 40),
        ("damage", 16),
        ("label", 10),
        ("unanswerable", 7),
        ("off_topic", 7),
    )
    for i in range(n)
    for rep in (0, 1)
]


def test_stratified_sample_is_proportional_and_reproducible() -> None:
    sample = stratified_sample(RESULTS, n=40, seed=7)
    assert len(sample) == 40
    assert all(r.repeat == 0 for r in sample)
    assert len({r.id for r in sample}) == 40
    counts = Counter(r.category for r in sample)
    assert counts["care"] == 20
    assert all(counts[c] >= 3 for c in ("unanswerable", "off_topic", "label"))
    assert [r.id for r in stratified_sample(RESULTS, n=40, seed=7)] == [r.id for r in sample]


def test_relevance_bucket() -> None:
    assert [relevance_bucket(x) for x in (0.5, 0.7, 0.84, 0.85, 0.99)] == [1, 2, 2, 3, 3]


def test_judge_agreement() -> None:
    results = [
        result(id="a", faithfulness=1.0, answer_relevancy=0.9),
        result(id="b", faithfulness=0.5, answer_relevancy=0.6),
        result(id="c", refused=True, should_refuse=True),
    ]
    annotations = [
        Annotation(id="a", faithful=True, relevance=3, refusal_correct=True),
        Annotation(id="b", faithful=True, relevance=1, refusal_correct=True),
        Annotation(id="c", faithful=None, relevance=None, refusal_correct=True),
    ]
    rows = {r.criterion: r for r in judge_agreement(annotations, results)}
    assert rows["faithful"].n == 2
    assert rows["faithful"].agreement == 0.5
    assert rows["relevance"].agreement == 1.0
    assert rows["refusal_correct"].n == 3
    assert rows["refusal_correct"].agreement == 1.0
    assert "| faithful | 2 | 50.0% |" in agreement_markdown("run", list(rows.values()))


def test_annotations_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    append_annotation(path, Annotation(id="a", faithful=True, relevance=2, refusal_correct=False))
    assert load_annotations(path)[0].relevance == 2
    with pytest.raises(ValueError, match="less than or equal to 3"):
        Annotation(id="a", relevance=4, refusal_correct=True)
