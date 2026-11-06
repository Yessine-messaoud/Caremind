import pytest

from caremind.ingestion.markdown import parse_front_matter, split_sections

DOC = """---
doc_id: material-x
title: X
material: wool, merino
---

# X

Intro text.

## Lavage
Laver à 30 °C.

### En machine
Programme laine.

## Séchage

## Stockage
Plié.
"""


def test_parse_front_matter() -> None:
    meta, body = parse_front_matter(DOC)
    assert meta["doc_id"] == "material-x"
    assert meta["material"] == ["wool", "merino"]
    assert body.lstrip().startswith("# X")


def test_parse_front_matter_absent() -> None:
    assert parse_front_matter("# Title\ntext") == ({}, "# Title\ntext")


def test_parse_front_matter_invalid_line() -> None:
    with pytest.raises(ValueError, match="Invalid"):
        parse_front_matter("---\nno colon here\n---\nbody")


def test_split_sections_paths_and_empty_sections() -> None:
    _, body = parse_front_matter(DOC)
    sections = split_sections(body)
    assert [s.heading for s in sections] == [
        "Introduction",
        "Lavage",
        "Lavage > En machine",
        "Stockage",
    ]
    assert sections[2].text == "Programme laine."
