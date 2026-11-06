"""Loaders turning raw data files into `SourceDocument`s."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from caremind.ingestion.markdown import parse_front_matter
from caremind.ingestion.models import SourceDocument

REQUIRED_KEYS = ("doc_id", "title", "language", "collected_at")


def _as_str(value: str | list[str] | None) -> str | None:
    if isinstance(value, list):
        raise ValueError(f"Expected a scalar, got a list: {value}")
    return value or None


def _as_list(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def load_markdown_document(path: Path, root: Path | None = None) -> SourceDocument:
    """Load a markdown file with front matter (see data/materials/*.md)."""
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_KEYS if k not in meta]
    if missing:
        raise ValueError(f"{path}: missing front matter keys {missing}")
    source_file = path.relative_to(root).as_posix() if root else path.as_posix()
    brand = _as_str(meta.get("brand"))
    return SourceDocument.model_validate(
        {
            "doc_id": meta["doc_id"],
            "title": meta["title"],
            "body": body,
            "language": meta["language"],
            "collected_at": meta["collected_at"],
            "source_url": _as_str(meta.get("source_url")),
            "source_file": None if meta.get("source_url") else source_file,
            "brand": None if brand in (None, "none", "null") else brand,
            "material": _as_list(meta.get("material")),
            "garment_type": _as_list(meta.get("garment_type")),
        }
    )


def load_markdown_dir(directory: Path, root: Path | None = None) -> list[SourceDocument]:
    return [load_markdown_document(p, root) for p in sorted(directory.glob("*.md"))]


def care_symbols_to_markdown(data: dict[str, Any]) -> str:
    """Render care_symbols.json as markdown: one section per symbol category."""
    lines = [f"# {data['title']}", "", data["description"], ""]
    for category, label in data["categories"].items():
        lines += [f"## {label}", ""]
        for symbol in (s for s in data["symbols"] if s["category"] == category):
            line = f"- **{symbol['name']}** (`{symbol['code']}`) : {symbol['meaning']}"
            if symbol["max_temp_c"] is not None:
                line += f" Température maximale : {symbol['max_temp_c']} °C."
            lines.append(line)
        lines.append("")
    return "\n".join(lines)


def load_care_symbols(path: Path, root: Path | None = None) -> SourceDocument:
    data = json.loads(path.read_text(encoding="utf-8"))
    return SourceDocument(
        doc_id=data["doc_id"],
        title=data["title"],
        body=care_symbols_to_markdown(data),
        language=data["language"],
        collected_at=datetime.fromisoformat(data["collected_at"]),
        source_file=path.relative_to(root).as_posix() if root else path.as_posix(),
    )
