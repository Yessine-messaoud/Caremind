"""Ingestion entry point: `python -m caremind.ingestion.run [--skip-index]`.

Loads raw data, chunks it, writes `data/processed/chunks.jsonl`, then (by default)
embeds and indexes the chunks in PostgreSQL and loads the fictional providers.
"""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from caremind.config import Settings, get_settings
from caremind.db.seed import seed_providers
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


def load_documents(data_dir: Path) -> list[SourceDocument]:
    docs = load_markdown_dir(data_dir / "materials", root=data_dir.parent)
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
    docs = load_documents(settings.data_dir)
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
