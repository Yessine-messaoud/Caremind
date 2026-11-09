from collections.abc import Sequence

import pytest

from caremind.config import Settings
from caremind.indexing.indexer import index_chunks
from caremind.ingestion.models import Chunk
from caremind.retrieval.factory import build_retriever, settings_for_variant
from caremind.retrieval.lexical import LexicalRetriever
from caremind.retrieval.models import RetrievedChunk
from caremind.retrieval.rerank import apply_rerank_scores
from tests.conftest import NOW, FakeEmbedder

pytestmark = pytest.mark.integration


def _chunk(doc_id: str, material: list[str], index: int, section: str, content: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#{index}",
        doc_id=doc_id,
        chunk_index=index,
        title=doc_id,
        section=section,
        content=content,
        language="fr",
        collected_at=NOW,
        source_file=f"data/{doc_id}.md",
        material=material,
        token_count=10,
    )


CHUNKS = [
    _chunk("wool", ["wool"], 0, "Lavage", "Laver la laine à la main dans une eau froide."),
    _chunk("wool", ["wool"], 1, "Stockage", "Ranger les pulls pliés avec du cèdre."),
    _chunk(
        "merino", ["merino", "wool"], 0, "Lavage", "Programme laine à 30 °C, sans assouplissant."
    ),
    _chunk("leather", ["leather"], 0, "Réparations", "Nourrir le cuir craquelé avec une crème."),
    _chunk("symbols", [], 0, "Repassage", "Fer avec trois points : 200 °C maximum."),
]


class ReverseReranker:
    """Deterministic reranker: reverses the candidate order."""

    def __init__(self) -> None:
        self.seen: list[int] = []

    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        self.seen.append(len(chunks))
        n = len(chunks)
        return apply_rerank_scores(chunks, [i / n for i in range(n)])


@pytest.fixture
def settings(database_url: str) -> Settings:
    index_chunks(CHUNKS, FakeEmbedder(), database_url)
    return Settings(_env_file=None, database_url=database_url, candidate_k=10)


def test_lexical_matches_stemmed_words_with_or_semantics(settings: Settings) -> None:
    vector = FakeEmbedder().embed_query("x")
    hits = LexicalRetriever(settings.database_url).search(
        "comment nourrir une veste en cuir", vector, k=5
    )
    assert [h.chunk_id for h in hits] == ["leather#0"]
    assert hits[0].dense_score is not None
    assert 0 < hits[0].score < 1


def test_lexical_without_terms_returns_nothing(settings: Settings) -> None:
    vector = FakeEmbedder().embed_query("x")
    assert LexicalRetriever(settings.database_url).search("?! ...", vector, k=5) == []


def test_material_filter_keeps_matching_and_generic_chunks(settings: Settings) -> None:
    variant = settings_for_variant(settings, "hybrid_rerank_filters")
    retriever = build_retriever(variant, FakeEmbedder(), ReverseReranker())
    result = retriever.search("laver mon pull en laine", k=10)
    docs = {c.doc_id for c in result.chunks}
    assert docs == {"wool", "merino", "symbols"}
    assert result.details["filters"]["material"] == ["wool"]


def _filters_only(settings: Settings) -> Settings:
    return settings_for_variant(settings, "hybrid_rerank_filters").model_copy(
        update={"use_rerank": False}
    )


def test_generic_chunks_pass_material_filter(settings: Settings) -> None:
    retriever = build_retriever(_filters_only(settings), FakeEmbedder())
    result = retriever.search("ma chemise en soie", k=10)  # no silk chunk indexed
    assert {c.doc_id for c in result.chunks} == {"symbols"}
    assert "filters_fallback" not in result.details


def test_filters_fall_back_when_nothing_matches(settings: Settings) -> None:
    index_chunks(CHUNKS[:4], FakeEmbedder(), settings.database_url)  # no generic chunk
    retriever = build_retriever(_filters_only(settings), FakeEmbedder())
    result = retriever.search("ma chemise en soie", k=10)
    assert result.details["filters_fallback"] is True
    assert len(result.chunks) == 4


@pytest.mark.parametrize("variant", ["dense", "hybrid", "hybrid_rerank"])
def test_variants_run_end_to_end(settings: Settings, variant: str) -> None:
    reranker = ReverseReranker()
    retriever = build_retriever(settings_for_variant(settings, variant), FakeEmbedder(), reranker)
    result = retriever.search("nourrir le cuir craquelé", k=3)
    assert len(result.chunks) == 3
    assert result.details["lexical"] is (variant != "dense")
    assert result.details["rerank"] is (variant == "hybrid_rerank")
    assert reranker.seen == ([result.details["candidates"]] if variant == "hybrid_rerank" else [])
    if variant == "hybrid":
        assert result.chunks[0].chunk_id == "leather#0"
