import json
from pathlib import Path

import psycopg
import pytest

from caremind.db.providers import find_providers
from caremind.db.seed import seed_osm_providers, seed_providers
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


def _osm_record(name: str, service: str, city: str, address: str | None) -> dict[str, object]:
    return {
        "name": name,
        "service_type": service,
        "city": city,
        "address": address,
        "lat": 48.8,
        "lon": 2.3,
        "website": None,
        "opening_hours": "Mo-Sa 09:00-19:00",
        "price_min_eur": None,
        "price_max_eur": None,
        "lead_time_days": None,
        "materials": ["leather", "suede"],
        "materials_inferred": True,
        "is_fictional": False,
        "osm_id": f"node/{abs(hash(name)) % 10_000}",
        "source": "OpenStreetMap",
    }


def test_seed_osm_providers_keeps_unknown_prices_empty(database_url: str, tmp_path: Path) -> None:
    path = tmp_path / "osm.jsonl"
    records = [
        _osm_record("Cordonnerie B", "cobbler", "Paris", None),
        _osm_record("Cordonnerie A", "cobbler", "Paris", "3 rue X, 75001"),
    ]
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    assert seed_osm_providers(database_url, path) == 2
    found = find_providers(database_url, "cobbler", "paris", "suede")
    assert [p.name for p in found] == ["Cordonnerie A", "Cordonnerie B"]  # address first
    assert found[0].price_min_eur is None
    assert found[0].lead_time_days is None
    assert not found[0].is_fictional
    assert found[0].source == "OpenStreetMap"
    assert found[0].opening_hours == "Mo-Sa 09:00-19:00"


def test_seed_osm_providers_requires_the_collection(database_url: str, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        seed_osm_providers(database_url, tmp_path / "missing.jsonl")
