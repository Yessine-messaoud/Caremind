"""In-memory retrieval pipeline for the benchmark.

dense (exact cosine) [+ lexical (tsvector or BM25) fused by weighted RRF]
[+ cross-encoder rerank] [+ metadata filters], on chunks built by any chunker.
"""

import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

import psycopg
from pydantic import BaseModel

from caremind.bench.bm25 import BM25
from caremind.bench.chunkers import BenchChunk, ChunkingName
from caremind.bench.embedders import EmbeddingName, normalized
from caremind.evaluation.metrics import Key
from caremind.indexing.embedder import Embedder
from caremind.retrieval.filters import extract_filters
from caremind.retrieval.fusion import rrf_fuse
from caremind.retrieval.lexical import TS_CONFIG
from caremind.retrieval.models import RetrievedChunk
from caremind.retrieval.rerank import Reranker
from caremind.text import detect_language

LexicalName = Literal["none", "tsvector", "bm25"]
RerankName = Literal["none", "bge-reranker-base", "bge-reranker-v2-m3"]
FiltersName = Literal["none", "filters", "filters_min3"]
RetrievalShape = Literal["dense", "lexical", "hybrid"]

RERANKER_MODELS: dict[str, str] = {
    "bge-reranker-base": "BAAI/bge-reranker-base",
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
}


class BenchConfig(BaseModel):
    """One retrieval variant. Defaults = the production configuration."""

    chunking: ChunkingName = "section"
    chunk_size: int = 500
    chunk_overlap: int = 50
    embedding: EmbeddingName = "bge-m3"
    shape: RetrievalShape = "dense"
    lexical: LexicalName = "none"
    rrf_k: int = 60
    dense_weight: float = 0.5  # RRF weights: dense w, lexical 1 - w
    rerank: RerankName = "none"
    filters: FiltersName = "filters"
    candidate_k: int = 20

    def with_(self, **changes: Any) -> "BenchConfig":
        return self.model_copy(update=changes)


class Ranked(BaseModel):
    """A retrieved unit (chunk, or parent section) with its scores."""

    chunk: BenchChunk
    score: float
    dense_score: float
    rerank_score: float | None = None


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _passes(chunk: BenchChunk, materials: Sequence[str]) -> bool:
    return not chunk.material or bool(set(chunk.material) & set(materials))


TS_SQL = """
WITH query AS (
    SELECT NULLIF(
        replace(websearch_to_tsquery(%(cfg)s::regconfig, %(text)s)::text, ' & ', ' | '), ''
    )::tsquery AS q
)
SELECT c.chunk_id
FROM chunks c CROSS JOIN query
WHERE query.q IS NOT NULL AND c.tsv @@ query.q
ORDER BY ts_rank_cd(c.tsv, query.q, 32) DESC, c.chunk_id
LIMIT %(k)s
"""


def tsvector_ranking(database_url: str, query: str, k: int) -> list[str]:
    """Production lexical ranking (PostgreSQL full text, section chunks only)."""
    cfg = TS_CONFIG[detect_language(query)]
    with psycopg.connect(database_url) as conn:
        rows = conn.execute(TS_SQL, {"cfg": cfg, "text": query, "k": k}).fetchall()
    return [r[0] for r in rows]


class BenchRetriever:
    def __init__(
        self,
        config: BenchConfig,
        chunks: Sequence[BenchChunk],
        vectors: Sequence[Sequence[float]],
        embedder: Embedder,
        parents: dict[str, str] | None = None,
        reranker: Reranker | None = None,
        tsvector: Callable[[str, int], list[str]] | None = None,
    ) -> None:
        if config.lexical == "tsvector" and config.chunking != "section":
            raise ValueError("tsvector ranking exists only for production (section) chunks")
        self.config = config
        self.chunks = list(chunks)
        self.vectors = [normalized(v) for v in vectors]
        self.embedder = embedder
        self.parents = parents or {}
        self.reranker = reranker
        self.tsvector = tsvector
        self.by_id = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        self.bm25 = (
            BM25([f"{c.title} {' '.join(c.sections)} {c.text}" for c in self.chunks])
            if config.lexical == "bm25"
            else None
        )

    def _allowed(self, query: str) -> list[int]:
        """Indices passing the metadata filters (with the configured fallback)."""
        everything = list(range(len(self.chunks)))
        if self.config.filters == "none":
            return everything
        materials = extract_filters(query).material
        if not materials:
            return everything
        allowed = [i for i in everything if _passes(self.chunks[i], materials)]
        minimum = 3 if self.config.filters == "filters_min3" else 1
        return allowed if len(allowed) >= minimum else everything

    def search(self, query: str, k: int) -> tuple[list[Ranked], dict[str, float]]:
        timings: dict[str, float] = {}
        start = time.perf_counter()
        qv = normalized(self.embedder.embed_query(query))
        timings["embed_ms"] = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        allowed = self._allowed(query)
        allowed_set = set(allowed)
        dense_scores = {i: _dot(qv, self.vectors[i]) for i in allowed}
        dense_rank = sorted(allowed, key=lambda i: -dense_scores[i])[: self.config.candidate_k]
        lexical_rank: list[int] = []
        if self.config.lexical == "bm25" and self.bm25 is not None:
            lexical_rank = [i for i, _ in self.bm25.rank(query) if i in allowed_set]
        elif self.config.lexical == "tsvector" and self.tsvector is not None:
            ids = self.tsvector(query, len(self.chunks))
            lexical_rank = [self.by_id[c] for c in ids if self.by_id.get(c) in allowed_set]
        lexical_rank = lexical_rank[: self.config.candidate_k]

        if self.config.shape == "dense":
            order = [(i, dense_scores[i]) for i in dense_rank]
        elif self.config.shape == "lexical":
            order = [(i, 1.0 / (r + 1)) for r, i in enumerate(lexical_rank)]
        else:
            fused = rrf_fuse(
                [[str(i) for i in dense_rank], [str(i) for i in lexical_rank]],
                k=self.config.rrf_k,
                weights=[self.config.dense_weight, 1 - self.config.dense_weight],
            )
            order = [(int(i), s) for i, s in fused]
        timings["search_ms"] = (time.perf_counter() - start) * 1000

        ranked = [
            Ranked(chunk=self.chunks[i], score=s, dense_score=dense_scores[i]) for i, s in order
        ]
        ranked = self._collapse_parents(ranked)

        if self.reranker is not None and ranked:
            start = time.perf_counter()
            ranked = self._rerank(query, ranked)
            timings["rerank_ms"] = (time.perf_counter() - start) * 1000
        return ranked[:k], timings

    def _collapse_parents(self, ranked: list[Ranked]) -> list[Ranked]:
        """Parent-child: keep the best child per parent and return the parent text."""
        if not any(r.chunk.parent for r in ranked):
            return ranked
        seen: set[str] = set()
        out: list[Ranked] = []
        for r in ranked:
            parent = r.chunk.parent or r.chunk.chunk_id
            if parent in seen:
                continue
            seen.add(parent)
            text = self.parents.get(parent, r.chunk.text)
            out.append(r.model_copy(update={"chunk": r.chunk.model_copy(update={"text": text})}))
        return out

    def _rerank(self, query: str, ranked: list[Ranked]) -> list[Ranked]:
        assert self.reranker is not None
        as_chunks = [
            RetrievedChunk(
                chunk_id=str(n),
                doc_id=r.chunk.doc_id,
                title=r.chunk.title,
                section=" / ".join(r.chunk.sections),
                content=r.chunk.text,
                source="",
                language=r.chunk.language,
                score=r.score,
            )
            for n, r in enumerate(ranked)
        ]
        reranked = self.reranker.rerank(query, as_chunks)
        return [
            ranked[int(c.chunk_id)].model_copy(update={"score": c.score, "rerank_score": c.score})
            for c in reranked
        ]


def keys_for(ranked: Sequence[Ranked], expected: Sequence[Key]) -> list[Key]:
    """One (doc_id, section) key per retrieved unit, for the ID-based metrics.

    A unit spanning several sections counts as relevant if it covers an expected one
    (an expected section not yet matched is preferred); otherwise its first section.
    """
    targets = set(expected)
    matched: set[Key] = set()
    keys: list[Key] = []
    for r in ranked:
        covered = [(r.chunk.doc_id, s) for s in r.chunk.sections]
        hits = [key for key in covered if key in targets]
        fresh = [key for key in hits if key not in matched]
        key = fresh[0] if fresh else hits[0] if hits else covered[0]
        matched.add(key)
        keys.append(key)
    return keys
