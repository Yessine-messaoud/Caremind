from caremind.config import Settings
from caremind.pipeline import RagPipeline
from tests.conftest import FakeLLM, FakeRetriever, make_chunk


def test_pipeline_traces_each_step() -> None:
    retriever = FakeRetriever([make_chunk(i) for i in range(1, 8)])
    settings = Settings(_env_file=None, top_k=5)
    result = RagPipeline(retriever, FakeLLM("Réponse [1]."), settings).ask("Laver la laine ?")

    assert retriever.queries == [("Laver la laine ?", 5)]
    assert [s.name for s in result.trace] == ["retrieve", "generate"]
    retrieve, generate = result.trace
    assert len(retrieve.details["chunk_ids"]) == 5
    assert generate.input_tokens == 100
    assert generate.output_tokens == 20
    assert generate.details["cited"] == [1]
    assert all(s.latency_ms >= 0 for s in result.trace)
    assert result.providers == []


def test_low_score_chunks_are_dropped_and_refused_without_llm() -> None:
    retriever = FakeRetriever([make_chunk(1, score=0.25), make_chunk(2, score=0.2)])
    llm = FakeLLM()
    settings = Settings(_env_file=None, min_score=0.4)
    result = RagPipeline(retriever, llm, settings).ask("Quelle est la capitale de l'Australie ?")

    assert llm.calls == []
    assert result.citations == []
    assert "aucune source" in result.answer
    assert result.trace[0].details["below_min_score"] == 2


def test_only_chunks_above_threshold_reach_the_llm() -> None:
    retriever = FakeRetriever([make_chunk(1, score=0.7), make_chunk(2, score=0.1)])
    llm = FakeLLM("Réponse [1].")
    RagPipeline(retriever, llm, Settings(_env_file=None, min_score=0.4)).ask("Laver la laine ?")
    prompt = llm.calls[0][1].content
    assert "[1] Laine — Section 1" in prompt
    assert "Section 2" not in prompt
