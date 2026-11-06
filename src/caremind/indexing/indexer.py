"""Write chunks and their embeddings to PostgreSQL."""

from collections.abc import Sequence

import psycopg
from pydantic import BaseModel

from caremind.db.vectors import to_pgvector
from caremind.indexing.embedder import Embedder
from caremind.ingestion.models import Chunk

UPSERT_DOCUMENT = """
INSERT INTO documents (doc_id, title, source_url, source_file, brand, language, collected_at)
VALUES (%s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (doc_id) DO UPDATE SET
    title = EXCLUDED.title, source_url = EXCLUDED.source_url,
    source_file = EXCLUDED.source_file, brand = EXCLUDED.brand,
    language = EXCLUDED.language, collected_at = EXCLUDED.collected_at
"""

INSERT_CHUNK = """
INSERT INTO chunks (chunk_id, doc_id, chunk_index, section, content, material, garment_type,
                    brand, language, token_count, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
"""


class IndexStats(BaseModel):
    documents: int
    chunks: int
    pruned_documents: int


def index_chunks(
    chunks: Sequence[Chunk], embedder: Embedder, database_url: str, prune: bool = True
) -> IndexStats:
    """Replace the indexed chunks of every document present in `chunks`.

    With `prune=True`, documents absent from `chunks` are deleted (full re-sync).
    Embeddings are computed before opening the transaction.
    """
    vectors = embedder.embed_documents([c.embedding_text() for c in chunks])
    documents = {c.doc_id: c for c in chunks}
    doc_ids = list(documents)

    with psycopg.connect(database_url) as conn, conn.cursor() as cur:
        for c in documents.values():
            cur.execute(
                UPSERT_DOCUMENT,
                (
                    c.doc_id,
                    c.title,
                    c.source_url,
                    c.source_file,
                    c.brand,
                    c.language,
                    c.collected_at,
                ),
            )
        cur.execute("DELETE FROM chunks WHERE doc_id = ANY(%s)", (doc_ids,))
        cur.executemany(
            INSERT_CHUNK,
            [
                (
                    c.chunk_id,
                    c.doc_id,
                    c.chunk_index,
                    c.section,
                    c.content,
                    c.material,
                    c.garment_type,
                    c.brand,
                    c.language,
                    c.token_count,
                    to_pgvector(v),
                )
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
        pruned = 0
        if prune:
            cur.execute("DELETE FROM documents WHERE NOT (doc_id = ANY(%s))", (doc_ids,))
            pruned = cur.rowcount
    return IndexStats(documents=len(documents), chunks=len(chunks), pruned_documents=pruned)
