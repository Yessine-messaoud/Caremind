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
