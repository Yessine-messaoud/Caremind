"""Dense retrieval with pgvector (cosine distance)."""

import psycopg
from psycopg.rows import dict_row

from caremind.db.vectors import to_pgvector
from caremind.indexing.embedder import Embedder
from caremind.retrieval.models import RetrievedChunk

DENSE_SQL = """
SELECT c.chunk_id, c.doc_id, d.title, c.section, c.content,
       COALESCE(d.source_url, d.source_file) AS source, c.language,
       c.material, c.garment_type, c.brand,
       1 - (c.embedding <=> %(q)s::vector) AS score
FROM chunks c
JOIN documents d USING (doc_id)
WHERE c.embedding IS NOT NULL
ORDER BY c.embedding <=> %(q)s::vector
LIMIT %(k)s
"""


class DenseRetriever:
    def __init__(self, embedder: Embedder, database_url: str) -> None:
        self.embedder = embedder
        self.database_url = database_url

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        vector = to_pgvector(self.embedder.embed_query(query))
        with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
            rows = conn.execute(DENSE_SQL, {"q": vector, "k": k}).fetchall()
        return [RetrievedChunk.model_validate(row) for row in rows]
