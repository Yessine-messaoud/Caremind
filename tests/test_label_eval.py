from pathlib import Path

import pytest

from caremind.evaluation.labels import (
    LabelCase,
    label_summary_table,
    load_label_cases,
    score_label,
    summarize_labels,
)
from caremind.vision.labels import FibreShare, LabelReading, load_care_symbols

CASE = LabelCase(
    id="c1",
    image="images/c1.png",
    composition=[
        FibreShare(material="wool", percent=80),
        FibreShare(material="nylon", percent=20),
    ],
    symbols=["wash_30", "iron_low", "dryclean_p"],
)


def test_perfect_reading() -> None:
    reading = LabelReading(
        composition=CASE.composition, symbols=["dryclean_p", "wash_30", "iron_low"]
    )
    summary = summarize_labels("m", [score_label(CASE, reading, 1000.0)])
    assert summary.material_precision == summary.material_recall == 1.0
    assert summary.percent_accuracy == 1.0
    assert summary.symbols_exact == summary.labels_exact == 1.0


def test_partial_reading() -> None:
    reading = LabelReading(
        composition=[FibreShare(material="wool", percent=70), FibreShare(material="silk")],
        symbols=["wash_40", "iron_low"],
    )
    result = score_label(CASE, reading, 2000.0)
    assert result.percent_matches == 0
    summary = summarize_labels("m", [result])
    assert summary.material_precision == pytest.approx(0.5)
    assert summary.material_recall == pytest.approx(0.5)
    assert summary.symbol_precision == pytest.approx(0.5)
    assert summary.symbol_recall == pytest.approx(1 / 3)
    assert summary.symbols_exact == summary.labels_exact == 0.0
    assert "| `m` | 1 |" in label_summary_table([summary])


def test_synthetic_cases_use_known_codes() -> None:
    path = Path("eval/labels/labels.jsonl")
    if not path.exists():
        pytest.skip("synthetic labels not generated")
    known = load_care_symbols(Path("data/care_symbols.json"))
    cases = load_label_cases(path)
    assert cases
    for case in cases:
        assert set(case.symbols) <= set(known)
        assert (path.parent / case.image).exists()
        assert sum(f.percent or 0 for f in case.composition) == 100
