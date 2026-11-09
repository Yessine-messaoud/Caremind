"""Lexical retrieval with PostgreSQL full-text search.

The question is parsed with the text-search configuration of its detected language
(French or English); parsing it with both adds noise, e.g. "les" is not an English
stop word. Terms are OR-ed: `websearch_to_tsquery` ANDs them, which is too strict for
natural questions. Ranking uses `ts_rank_cd` normalized to [0, 1). Cosine similarity
is computed too, so lexical-only hits can still be gated on relevance downstream.
"""

from collections.abc import Sequence

import psycopg
from psycopg.rows import dict_row

from caremind.db.vectors import to_pgvector
from caremind.retrieval.dense import CHUNK_COLUMNS
from caremind.retrieval.filters import filter_sql
from caremind.retrieval.models import Filters, RetrievedChunk
from caremind.text import Language, detect_language

TS_CONFIG: dict[Language, str] = {"fr": "french", "en": "english"}

LEXICAL_SQL = """
WITH query AS (
    SELECT NULLIF(
        replace(websearch_to_tsquery(%(cfg)s::regconfig, %(text)s)::text, ' & ', ' | '), ''
    )::tsquery AS q
)
SELECT {columns},
       ts_rank_cd(c.tsv, query.q, 32) AS score,
       1 - (c.embedding <=> %(v)s::vector) AS dense_score
FROM chunks c
JOIN documents d USING (doc_id)
CROSS JOIN query
WHERE query.q IS NOT NULL AND c.tsv @@ query.q{where}
ORDER BY score DESC, c.chunk_id
LIMIT %(k)s
"""


class LexicalRetriever:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def search(
        self, query: str, vector: Sequence[float], k: int, filters: Filters | None = None
    ) -> list[RetrievedChunk]:
        where, params = filter_sql(filters)
        sql = LEXICAL_SQL.format(columns=CHUNK_COLUMNS, where=where)
        values = {
            "cfg": TS_CONFIG[detect_language(query)],
            "text": query,
            "v": to_pgvector(vector),
            "k": k,
            **params,
        }
        with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
            rows = conn.execute(sql, values).fetchall()
        return [RetrievedChunk.model_validate(r) for r in rows]
