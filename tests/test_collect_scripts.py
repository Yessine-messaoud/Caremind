"""Offline tests for the source and provider collection scripts (no network)."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from caremind.ingestion.markdown import parse_front_matter, split_sections
from caremind.ingestion.run import load_documents

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sources = _load("collect_sources")
osm = _load("collect_providers_osm")


def test_registry_is_valid_and_matches_vocabulary() -> None:
    registry = sources.load_registry()
    assert len(registry) >= 40
    assert sources.check_vocabulary(registry) == []
    covered = {m for s in registry if s.enabled for m in s.materials}
    assert covered >= {
        "wool",
        "merino",
        "cashmere",
        "silk",
        "cotton",
        "linen",
        "denim",
        "leather",
        "suede",
        "polyester",
        "viscose",
        "nylon",
        "elastane",
    }


def test_filter_sections_keeps_preamble_and_matching_subtrees() -> None:
    md = (
        "Intro text.\n## Histoire\nold\n## Propriétés\nkeep\n"
        "### Lavage\nkeep too\n## Économie\ndrop"
    )
    out = sources.filter_sections(md, "(?i)propri")
    assert "Intro text." in out
    assert "keep too" in out
    assert "old" not in out
    assert "drop" not in out
    assert sources.filter_sections(md, None) == md


def test_normalize_headings_demotes_level_one() -> None:
    assert sources.normalize_headings("# A\ntext\n## B") == "## A\ntext\n## B"


def test_pdf_text_to_markdown_detects_caps_headings_and_hyphens() -> None:
    md = sources.pdf_text_to_markdown(
        "HAND-WASHING\nUse cool water and a mild deter-\ngent.\n\n\nDRYING\nDry flat."
    )
    assert "## Hand-Washing" in md
    assert "## Drying" in md
    assert "detergent." in md


def test_rendered_document_is_read_by_the_ingestion() -> None:
    src = sources.load_registry()[0]
    doc = sources.render_document(
        src,
        src.doc_id,
        "Title: with colon",
        "https://example.org/a",
        "# Wash\nCold water.",
        "2026-12-07",
    )
    meta, body = parse_front_matter(doc)
    assert meta["doc_id"] == src.doc_id
    assert meta["source_url"] == "https://example.org/a"
    assert meta["title"] == "Title: with colon"
    assert [s.heading for s in split_sections(body)] == ["Wash"]


def test_slug_from_url() -> None:
    url = "https://site.extension.uga.edu/textiles/care/stain-removal/remove-stains-from-soup/"
    assert sources.slug_from_url(url) == "remove-stains-from-soup"


def test_osm_element_mapping_never_invents_prices() -> None:
    element = {
        "type": "node",
        "id": 42,
        "lat": 48.85,
        "lon": 2.35,
        "tags": {
            "name": "Pressing du Centre",
            "shop": "dry_cleaning",
            "addr:housenumber": "3",
            "addr:street": "rue X",
            "addr:postcode": "75001",
        },
    }
    row = osm.element_to_provider(element, "Paris", "2026-12-07")
    assert row["service_type"] == "dry_cleaning"
    assert row["address"] == "3 rue X, 75001"
    assert row["price_min_eur"] is None
    assert row["lead_time_days"] is None
    assert row["materials_inferred"] is True
    assert row["is_fictional"] is False
    assert (
        osm.element_to_provider({"type": "node", "id": 1, "tags": {"shop": "tailor"}}, "Paris", "x")
        is None
    )


def test_osm_query_covers_every_tag_rule() -> None:
    query = osm.build_query("Lyon")
    assert '"name"="Lyon"' in query
    for key, value, _ in osm.TAG_RULES:
        assert f'["{key}"="{value}"]' in query


def test_real_corpus_is_loaded_from_collected_docs(tmp_path: Path) -> None:
    docs_dir = tmp_path / "sources" / "docs"
    docs_dir.mkdir(parents=True)
    src = next(s for s in sources.load_registry() if s.id == "ariel-wool")
    body = "## Machine\nUse the wool cycle."
    doc = sources.render_document(src, src.doc_id, src.title, src.url, body, "2026-12-07")
    (docs_dir / f"{src.doc_id}.md").write_text(doc, encoding="utf-8")
    loaded = load_documents(tmp_path, "real")
    assert [d.doc_id for d in loaded] == ["src-ariel-wool"]
    assert loaded[0].source_url == src.url
    assert loaded[0].material == ["wool"]


def test_real_corpus_requires_a_collection(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path, "real")


def test_filter_sections_keeps_intro_after_a_title_heading() -> None:
    md = "# Denim\nLe denim est un tissu.\n## Origine\nold\n## Aspect\nkeep"
    out = sources.filter_sections(md, "(?i)aspect")
    assert "Le denim est un tissu." in out
    assert "keep" in out
    assert "old" not in out


def test_clean_markdown_drops_edit_links_and_reference_sections() -> None:
    md = (
        "## Usage\n\\[modifier | modifier le code\\]\nText.\n"
        "## Notes et références\n### Notes\n1. x\n## Suite\nok"
    )
    out = sources.clean_markdown(md)
    assert "modifier" not in out
    assert "Notes" not in out
    assert "Text." in out
    assert "ok" in out


def test_orphans_are_documents_without_an_enabled_source() -> None:
    enabled = {"uga-stain-removal", "ariel-wool"}
    assert not sources.is_orphan("src-uga-stain-removal-remove-stains-from-oil", enabled)
    assert not sources.is_orphan("src-ariel-wool", enabled)
    assert sources.is_orphan("src-cos-silk", enabled)


def test_osm_merge_replaces_only_refreshed_cities() -> None:
    old = [{"city": "Paris", "name": "A"}, {"city": "Lille", "name": "old"}]
    fresh = [{"city": "Lille", "name": "new"}]
    merged = osm.merge_rows(old, fresh, {"Lille"})
    assert merged == [{"city": "Paris", "name": "A"}, {"city": "Lille", "name": "new"}]
    assert osm.merge_rows(old, [], set()) == old


def test_failed_recollection_removes_the_previous_document(tmp_path: Path) -> None:
    src = next(s for s in sources.load_registry() if s.id == "ariel-wool")
    collector = sources.Collector(sources.Fetcher(delay=0), out_dir=tmp_path, force=True)
    collector.docs_dir.mkdir(parents=True)
    stale = collector.docs_dir / f"{src.doc_id}.md"
    stale.write_text("old carpet text", encoding="utf-8")
    res = sources.Result(src.id, src.doc_id, src.url, "error")
    out = collector._save(src, src.doc_id, src.title, src.url, "too short", res)
    assert out.status == "too_short"
    assert not stale.exists()
