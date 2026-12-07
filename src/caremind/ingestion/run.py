"""Ingestion entry point: `python -m caremind.ingestion.run [--skip-index]`.

Loads raw data, chunks it, writes `data/processed/chunks.jsonl`, then (by default)
embeds and indexes the chunks in PostgreSQL and loads the providers (fictional seed or
OpenStreetMap, see PROVIDERS_SOURCE).
"""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from caremind.config import KBCorpus, Settings, get_settings
from caremind.db.seed import seed_osm_providers, seed_providers
from caremind.indexing.embedder import Embedder, get_embedder
from caremind.indexing.indexer import index_chunks
from caremind.ingestion.chunking import chunk_document
from caremind.ingestion.loaders import load_care_symbols, load_markdown_dir
from caremind.ingestion.models import Chunk, SourceDocument

logger = logging.getLogger(__name__)


class IngestReport(BaseModel):
    documents: int
    chunks: int
    output_path: str
    indexed: bool
    providers: int | None = None


def load_documents(data_dir: Path, corpus: KBCorpus = "synthetic") -> list[SourceDocument]:
    """Load the knowledge base. `corpus` picks the written material sheets, the collected
    real sources (data/sources/docs, see scripts/collect_sources.py) or both."""
    docs: list[SourceDocument] = []
    if corpus in ("synthetic", "both"):
        docs += load_markdown_dir(data_dir / "materials", root=data_dir.parent)
    if corpus in ("real", "both"):
        real_dir = data_dir / "sources" / "docs"
        if not any(real_dir.glob("*.md")):
            raise FileNotFoundError(
                f"No collected source in {real_dir}: run scripts/collect_sources.py first"
            )
        docs += load_markdown_dir(real_dir, root=data_dir.parent)
    symbols = data_dir / "care_symbols.json"
    if symbols.exists():
        docs.append(load_care_symbols(symbols, root=data_dir.parent))
    return docs


def build_chunks(docs: Sequence[SourceDocument], settings: Settings) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, settings.chunk_max_tokens, settings.chunk_overlap_tokens))
    return chunks


def write_jsonl(chunks: Sequence[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")


def run_ingestion(
    settings: Settings | None = None, index: bool = True, embedder: Embedder | None = None
) -> IngestReport:
    settings = settings or get_settings()
    docs = load_documents(settings.data_dir, settings.kb_corpus)
    chunks = build_chunks(docs, settings)
    output = settings.data_dir / "processed" / "chunks.jsonl"
    write_jsonl(chunks, output)
    logger.info("Chunked %d documents into %d chunks -> %s", len(docs), len(chunks), output)

    report = IngestReport(
        documents=len(docs), chunks=len(chunks), output_path=output.as_posix(), indexed=False
    )
    if not index:
        return report
    stats = index_chunks(chunks, embedder or get_embedder(settings), settings.database_url)
    if settings.providers_source == "osm":
        osm_path = settings.data_dir / "providers" / "osm_providers.jsonl"
        providers = seed_osm_providers(settings.database_url, osm_path)
    else:
        providers = seed_providers(settings.database_url, settings.data_dir / "providers_seed.sql")
    logger.info("Indexed %s, providers=%d", stats, providers)
    return report.model_copy(update={"indexed": True, "providers": providers})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-index", action="store_true", help="only write the JSONL")
    args = parser.parse_args()
    print(run_ingestion(index=not args.skip_index).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
