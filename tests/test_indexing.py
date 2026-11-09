from pathlib import Path

import psycopg
import pytest

from caremind.db.providers import find_providers
from caremind.db.seed import seed_providers
from caremind.indexing.indexer import index_chunks
from caremind.ingestion.models import Chunk
from caremind.retrieval.dense import DenseRetriever
from tests.conftest import NOW, FakeEmbedder

pytestmark = pytest.mark.integration

SEED = Path(__file__).resolve().parents[1] / "data" / "providers_seed.sql"


def _chunk(doc_id: str, index: int, section: str, content: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#{index}",
        doc_id=doc_id,
        chunk_index=index,
        title=doc_id.title(),
        section=section,
        content=content,
        language="fr",
        collected_at=NOW,
        source_file=f"data/{doc_id}.md",
        material=[doc_id],
        token_count=10,
    )


CHUNKS = [
    _chunk("wool", 0, "Lavage", "laver la laine à la main eau froide"),
    _chunk("wool", 1, "Stockage", "ranger plié avec du cèdre contre les mites"),
    _chunk("leather", 0, "Réparations", "cuir craquelé nourrir avec une crème"),
]


def _count(url: str, table: str) -> int:
    with psycopg.connect(url) as conn:
        row = conn.execute(f"SELECT count(*) FROM {table}").fetchone()
    assert row is not None
    return int(row[0])


def test_index_and_dense_search(database_url: str) -> None:
    embedder = FakeEmbedder()
    stats = index_chunks(CHUNKS, embedder, database_url)
    assert (stats.documents, stats.chunks) == (2, 3)

    results = DenseRetriever(embedder, database_url).search("cuir craquelé crème", k=2).chunks
    assert results[0].chunk_id == "leather#0"
    assert results[0].source == "data/leather.md"
    assert results[0].material == ["leather"]
    assert results[0].score > results[1].score


def test_reindex_replaces_and_prunes(database_url: str) -> None:
    embedder = FakeEmbedder()
    index_chunks(CHUNKS, embedder, database_url)
    stats = index_chunks(CHUNKS[:1], embedder, database_url)
    assert stats.pruned_documents == 1
    assert _count(database_url, "documents") == 1
    assert _count(database_url, "chunks") == 1


def test_seed_providers_is_idempotent(database_url: str) -> None:
    first = seed_providers(database_url, SEED)
    second = seed_providers(database_url, SEED)
    assert first == second == _count(database_url, "providers")
    assert first >= 20


def test_find_providers_filters_city_service_and_material(database_url: str) -> None:
    seed_providers(database_url, SEED)
    leather = find_providers(database_url, "cobbler", "paris", "leather")
    assert [p.name for p in leather] == ["Cordonnerie Exemple Montmartre"]
    assert leather[0].is_fictional
    assert find_providers(database_url, "cobbler", "Paris", "silk") == []
    cheapest_first = find_providers(database_url, "dry_cleaning", "Lyon")
    assert len(cheapest_first) == 1
    assert find_providers(database_url, "repair", "Atlantis") == []
