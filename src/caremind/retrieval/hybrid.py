"""Configurable retrieval pipeline: dense [+ lexical + RRF] [+ rerank] [+ filters]."""

from time import perf_counter
from typing import Any

from caremind.indexing.embedder import Embedder
from caremind.retrieval.dense import DenseRetriever
from caremind.retrieval.filters import extract_filters
from caremind.retrieval.fusion import rrf_fuse
from caremind.retrieval.lexical import LexicalRetriever
from caremind.retrieval.models import Filters, RetrievalResult, RetrievedChunk
from caremind.retrieval.rerank import Reranker


def _ms(start: float) -> float:
    return round((perf_counter() - start) * 1000, 1)


def fuse_rankings(
    dense: list[RetrievedChunk],
    lexical: list[RetrievedChunk],
    rrf_k: int,
    lexical_weight: float = 1.0,
) -> list[RetrievedChunk]:
    """RRF-fuse two ranked lists (dense weight 1); the fused score replaces `score`."""
    pool: dict[str, RetrievedChunk] = {c.chunk_id: c for c in lexical}
    pool.update({c.chunk_id: c for c in dense})  # dense copy wins (same chunk anyway)
    fused = rrf_fuse(
        [[c.chunk_id for c in dense], [c.chunk_id for c in lexical]],
        k=rrf_k,
        weights=[1.0, lexical_weight],
    )
    return [pool[cid].model_copy(update={"score": score}) for cid, score in fused]


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        dense: DenseRetriever,
        lexical: LexicalRetriever | None = None,
        reranker: Reranker | None = None,
        use_filters: bool = False,
        candidate_k: int = 20,
        rrf_k: int = 60,
        lexical_weight: float = 1.0,
    ) -> None:
        self.embedder = embedder
        self.dense = dense
        self.lexical = lexical
        self.reranker = reranker
        self.use_filters = use_filters
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.lexical_weight = lexical_weight

    def search(self, query: str, k: int, filters: Filters | None = None) -> RetrievalResult:
        details: dict[str, Any] = {
            "lexical": self.lexical is not None,
            "rerank": self.reranker is not None,
            "filters_enabled": self.use_filters,
        }
        if not self.use_filters:
            filters = None
        elif filters is None:
            filters = extract_filters(query)
        if filters is not None:
            details["filters"] = filters.model_dump()

        start = perf_counter()
        vector = self.embedder.embed_query(query)
        details["embed_ms"] = _ms(start)

        start = perf_counter()
        dense = self.dense.search_vector(vector, self.candidate_k, filters)
        if filters is not None and not filters.is_empty and not dense:
            details["filters_fallback"] = True  # nothing matched: retry unfiltered
            filters = None
            dense = self.dense.search_vector(vector, self.candidate_k)
        details["dense_ms"] = _ms(start)
        candidates = dense

        if self.lexical is not None:
            start = perf_counter()
            lexical = self.lexical.search(query, vector, self.candidate_k, filters)
            details["lexical_ms"] = _ms(start)
            details["lexical_hits"] = len(lexical)
            candidates = fuse_rankings(dense, lexical, self.rrf_k, self.lexical_weight)

        details["candidates"] = len(candidates)
        if self.reranker is not None:
            start = perf_counter()
            candidates = self.reranker.rerank(query, candidates)
            details["rerank_ms"] = _ms(start)

        return RetrievalResult(chunks=candidates[:k], details=details)
