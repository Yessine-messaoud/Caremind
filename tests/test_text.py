import pytest

from caremind.text import detect_language, estimate_tokens, normalize


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Comment laver mon pull en mérinos ?", "fr"),
        ("Ma veste en cuir est craquelée, que faire ?", "fr"),
        ("How do I wash my merino sweater?", "en"),
        ("What should I do with a cracked leather jacket?", "en"),
    ],
)
def test_detect_language(text: str, expected: str) -> None:
    assert detect_language(text) == expected


def test_detect_language_defaults_when_ambiguous() -> None:
    assert detect_language("denim", default="en") == "en"


def test_normalize_strips_accents_and_case() -> None:
    assert normalize("Élasthanne Mérinos") == "elasthanne merinos"


def test_estimate_tokens_grows_with_text() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("un deux trois") == 4
    assert estimate_tokens("mot " * 100) > estimate_tokens("mot " * 50)
