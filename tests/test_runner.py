import pytest

from caremind.agent import build_agent
from caremind.config import Settings
from caremind.evaluation.dataset import EvalQuestion
from caremind.evaluation.runner import (
    SameJudgeError,
    check_judge,
    run_full_question,
    run_retrieval_question,
)
from tests.conftest import FakeRetriever, ScriptedLLM, make_chunk

SETTINGS = Settings(_env_file=None, min_score=0.5)
QUESTION = EvalQuestion.model_validate(
    {
        "id": "care-1",
        "category": "care",
        "language": "fr",
        "question": "Comment laver la laine ?",
        "expected_route": "care",
        "should_refuse": False,
        "expected_sources": [{"doc_id": "doc", "section": "Section 1"}],
        "reference_answer": "x",
    }
)


def test_judge_must_differ_from_generator() -> None:
    check_judge(SETTINGS)  # defaults: qwen2.5 generator, gpt-oss judge
    same = Settings(
        _env_file=None, judge_provider="ollama", judge_model="qwen2.5:7b", llm_model="qwen2.5:7b"
    )
    with pytest.raises(SameJudgeError):
        check_judge(same)


def test_retrieval_question_ranks_to_10_and_gates_on_top_k() -> None:
    chunks = [make_chunk(i, score=0.9 - i * 0.05, dense_score=0.9 - i * 0.05) for i in range(1, 12)]
    r = run_retrieval_question(QUESTION, FakeRetriever(chunks), SETTINGS, "dense", repeat=2)
    assert r.repeat == 2
    assert not r.refused
    assert r.retrieved[0] == ("doc", "Section 1")
    assert len(r.retrieved) == 8  # 10 retrieved, two below min_score 0.5
    assert r.retrieved_scores[0] == pytest.approx(0.85)


def test_retrieval_question_refuses_when_top_k_is_irrelevant() -> None:
    chunks = [make_chunk(1, score=0.2, dense_score=0.2)]
    r = run_retrieval_question(QUESTION, FakeRetriever(chunks), SETTINGS, "dense", repeat=0)
    assert r.refused


def test_full_question_records_steps_citations_and_tokens() -> None:
    llm = ScriptedLLM('{"route": "care"}', "Lavez à 30 °C [1][4].")
    agent = build_agent(FakeRetriever([make_chunk(1, dense_score=0.9)]), llm, SETTINGS)
    r = run_full_question(QUESTION, agent, {"doc#1": ("doc", "Section 1")}, "dense", repeat=0)
    assert r.route == "care"
    assert r.retrieved == [("doc", "Section 1")]
    assert r.cited == [("doc", "Section 1")]
    assert r.raw_citations == [1, 4]
    assert r.n_sources == 1
    assert set(r.step_latency_ms) == {"route", "tool:rag_search", "generate"}
    assert r.input_tokens == 150
    assert r.output_tokens == 30
    assert r.needs_judge
