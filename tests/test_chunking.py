import itertools
from pathlib import Path

import pytest

from caremind.config import Settings
from caremind.ingestion.chunking import chunk_document, split_text
from caremind.ingestion.models import SourceDocument
from caremind.ingestion.run import build_chunks, load_documents
from caremind.text import estimate_tokens
from tests.conftest import NOW

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EXPECTED_SECTIONS = [
    "Caractéristiques",
    "Lavage",
    "Séchage",
    "Repassage",
    "Stockage",
    "Erreurs fréquentes",
    "Réparations courantes",
]


def _doc(body: str, **kw: object) -> SourceDocument:
    data: dict[str, object] = {
        "doc_id": "d",
        "title": "Doc",
        "body": body,
        "language": "fr",
        "collected_at": NOW,
        "source_file": "d.md",
    }
    data.update(kw)
    return SourceDocument.model_validate(data)


def test_short_text_is_one_piece() -> None:
    assert split_text("Une phrase courte.", 500, 50) == ["Une phrase courte."]


def test_long_text_is_split_with_overlap() -> None:
    lines = [f"Ligne numéro {i} avec quelques mots de contenu." for i in range(120)]
    pieces = split_text("\n".join(lines), max_tokens=200, overlap_tokens=30)
    assert len(pieces) > 1
    assert all(estimate_tokens(p) <= 200 for p in pieces)
    for previous, current in itertools.pairwise(pieces):
        assert current.splitlines()[0] in previous  # overlap carried over
    assert "Ligne numéro 119" in pieces[-1]


def test_single_huge_line_is_split() -> None:
    pieces = split_text("mot " * 2000, max_tokens=300, overlap_tokens=30)
    assert len(pieces) > 1
    assert all(estimate_tokens(p) <= 300 for p in pieces)


def test_overlap_must_be_smaller_than_max() -> None:
    with pytest.raises(ValueError, match="overlap"):
        split_text("x", 50, 50)


def test_chunk_document_metadata() -> None:
    doc = _doc("# Doc\n## Lavage\nLaver le pull.\n## Séchage\nÀ plat.", material=["wool"])
    chunks = chunk_document(doc)
    assert [c.chunk_id for c in chunks] == ["d#0", "d#1"]
    assert [c.section for c in chunks] == ["Lavage", "Séchage"]
    assert chunks[0].material == ["wool"]
    assert chunks[0].garment_type == ["sweater"]
    assert chunks[1].garment_type == []
    assert chunks[0].source == "d.md"


def test_materials_detected_when_document_has_none() -> None:
    chunks = chunk_document(_doc("## Bassine 30\nIdéal pour la soie et la laine."))
    assert chunks[0].material == ["wool", "silk"]


def test_real_material_sheets() -> None:
    docs = load_documents(DATA_DIR)
    sheets = [d for d in docs if d.doc_id.startswith("material-")]
    assert len(sheets) == 13
    chunks = build_chunks(docs, Settings(_env_file=None))
    for doc in sheets:
        sections = [c.section for c in chunks if c.doc_id == doc.doc_id]
        assert list(dict.fromkeys(sections)) == EXPECTED_SECTIONS, doc.doc_id
    for chunk in chunks:
        assert chunk.source_file
        assert chunk.source_file.startswith("data/")
        assert chunk.language == "fr"
        assert chunk.token_count <= 500
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_care_symbols_document() -> None:
    docs = load_documents(DATA_DIR)
    symbols = next(d for d in docs if d.doc_id == "care-symbols")
    chunks = chunk_document(symbols)
    sections = [c.section for c in chunks]
    assert "Lavage" in sections
    assert "Entretien professionnel (pressing)" in sections
    ironing = next(c for c in chunks if c.section == "Repassage")
    assert "200 °C" in ironing.content
