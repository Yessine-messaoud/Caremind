import pytest

from caremind.generation.answer import (
    cited_numbers,
    clean_answer,
    format_context,
    generate_answer,
    looks_like_refusal,
)
from tests.conftest import FakeLLM, make_chunk


def test_cited_numbers_order_dedup_and_range() -> None:
    text = "A [2]. B [1, 3]. C [2][7]. D [3; 1]."
    assert cited_numbers(text, n_sources=3) == [2, 1, 3]


def test_clean_answer_removes_invalid_citations_and_model_sources() -> None:
    raw = "Lavez à 30 °C [1][9]. Séchez à plat [2, 8].\n\nSources :\n[1] Laine\n[2] Mérinos"
    assert clean_answer(raw, n_sources=2) == "Lavez à 30 °C [1]. Séchez à plat [2]."


def test_clean_answer_keeps_regular_text() -> None:
    raw = "Étapes :\n- tremper [1]\n- rincer [1]"
    assert clean_answer(raw, n_sources=1) == raw


def test_format_context_numbers_sources() -> None:
    context = format_context([make_chunk(1), make_chunk(2)])
    assert context.startswith("[1] Laine — Section 1\nContenu 1")
    assert "[2] Laine — Section 2" in context


def test_generate_answer_builds_citations_and_sources_list() -> None:
    llm = FakeLLM("Lavez à 30 °C [2]. Pas de sèche-linge [1].")
    result = generate_answer("Comment laver mon pull ?", [make_chunk(1), make_chunk(2)], llm)
    assert [c.number for c in result.citations] == [1, 2]
    assert result.citations[1].chunk_id == "doc#2"
    assert result.answer.endswith(
        "Sources :\n[1] Laine — Section 1 (data/materials/laine.md)\n"
        "[2] Laine — Section 2 (data/materials/laine.md)"
    )
    system = llm.calls[0][0].content
    assert "French" in system
    assert "QUESTION: Comment laver mon pull ?" in llm.calls[0][1].content


def test_generate_answer_in_english() -> None:
    llm = FakeLLM("Wash at 30 °C [1].")
    result = generate_answer("How do I wash my sweater?", [make_chunk(1)], llm)
    assert result.language == "en"
    assert "English" in llm.calls[0][0].content
    assert "\n\nSources:\n[1]" in result.answer


def test_no_chunks_means_refusal_without_llm_call() -> None:
    llm = FakeLLM()
    result = generate_answer("Comment laver mon pull ?", [], llm)
    assert result.citations == []
    assert "aucune source" in result.answer
    assert llm.calls == []


def test_answer_without_citations_has_no_sources_block() -> None:
    llm = FakeLLM("Je n'ai pas cette information dans mes sources.")
    result = generate_answer("Quel temps fait-il ?", [make_chunk(1)], llm)
    assert result.citations == []
    assert "Sources" not in result.answer


def test_refusal_with_citations_is_stripped_and_flagged() -> None:
    llm = FakeLLM(
        "The sources provided do not contain specific instructions on how to fix a hole "
        "in jeans [1][2][3]."
    )
    result = generate_answer("How do I fix a hole in my jeans?", [make_chunk(1)] * 3, llm)
    assert result.refused is True
    assert result.citations == []
    assert result.answer == (
        "The sources provided do not contain specific instructions on how to fix a hole in jeans."
    )


def test_no_context_is_a_refusal() -> None:
    assert generate_answer("Laver la laine ?", [], FakeLLM()).refused is True


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Les sources ne contiennent pas d'information sur ce sujet [1].", True),
        ("Je ne peux pas répondre à partir des sources fournies.", True),
        ("Lavez à 30 °C [1]. Séchez à plat [2].", False),
        ("Lavez à 30 °C [1]. " * 30 + "Les sources ne précisent pas la durée.", False),
    ],
)
def test_looks_like_refusal(text: str, expected: bool) -> None:
    assert looks_like_refusal(text) is expected
