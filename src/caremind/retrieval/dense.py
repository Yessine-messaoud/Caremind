"""Dense retrieval with pgvector (cosine distance)."""

from collections.abc import Sequence

import psycopg
from psycopg.rows import dict_row

from caremind.db.vectors import to_pgvector
from caremind.indexing.embedder import Embedder
from caremind.retrieval.filters import filter_sql
from caremind.retrieval.models import Filters, RetrievalResult, RetrievedChunk

CHUNK_COLUMNS = """
    c.chunk_id, c.doc_id, d.title, c.section, c.content,
    COALESCE(d.source_url, d.source_file) AS source, c.language,
    c.material, c.garment_type, c.brand
"""

DENSE_SQL = """
SELECT {columns},
       1 - (c.embedding <=> %(q)s::vector) AS score
FROM chunks c
JOIN documents d USING (doc_id)
WHERE c.embedding IS NOT NULL{where}
ORDER BY c.embedding <=> %(q)s::vector
LIMIT %(k)s
"""


class DenseRetriever:
    def __init__(self, embedder: Embedder, database_url: str) -> None:
        self.embedder = embedder
        self.database_url = database_url

    def search_vector(
        self, vector: Sequence[float], k: int, filters: Filters | None = None
    ) -> list[RetrievedChunk]:
        where, params = filter_sql(filters)
        sql = DENSE_SQL.format(columns=CHUNK_COLUMNS, where=where)
        with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
            rows = conn.execute(sql, {"q": to_pgvector(vector), "k": k, **params}).fetchall()
        return [RetrievedChunk.model_validate({**r, "dense_score": r["score"]}) for r in rows]

    def search(self, query: str, k: int, filters: Filters | None = None) -> RetrievalResult:
        chunks = self.search_vector(self.embedder.embed_query(query), k, filters)
        return RetrievalResult(chunks=chunks)
