"""Build the retriever from settings, and named variants for evaluation."""

from typing import Final

from caremind.config import Settings
from caremind.indexing.embedder import Embedder, get_embedder
from caremind.retrieval.dense import DenseRetriever
from caremind.retrieval.hybrid import HybridRetriever
from caremind.retrieval.lexical import LexicalRetriever
from caremind.retrieval.models import RetrievedChunk
from caremind.retrieval.rerank import CrossEncoderReranker, Reranker

VARIANTS: Final[dict[str, dict[str, bool]]] = {
    "dense": {"use_lexical": False, "use_rerank": False, "use_filters": False},
    # Ablation (not in the original plan): isolates the effect of metadata filters.
    "dense_filters": {"use_lexical": False, "use_rerank": False, "use_filters": True},
    "hybrid": {"use_lexical": True, "use_rerank": False, "use_filters": False},
    "hybrid_rerank": {"use_lexical": True, "use_rerank": True, "use_filters": False},
    "hybrid_rerank_filters": {"use_lexical": True, "use_rerank": True, "use_filters": True},
}


def settings_for_variant(settings: Settings, variant: str) -> Settings:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
    return settings.model_copy(update=VARIANTS[variant])


def build_retriever(
    settings: Settings, embedder: Embedder | None = None, reranker: Reranker | None = None
) -> HybridRetriever:
    embedder = embedder or get_embedder(settings)
    if settings.use_rerank and reranker is None:
        reranker = CrossEncoderReranker(
            settings.reranker_model,
            device=settings.reranker_device,
            batch_size=settings.reranker_batch_size,
        )
    return HybridRetriever(
        embedder=embedder,
        dense=DenseRetriever(embedder, settings.database_url),
        lexical=LexicalRetriever(settings.database_url) if settings.use_lexical else None,
        reranker=reranker if settings.use_rerank else None,
        use_filters=settings.use_filters,
        candidate_k=settings.candidate_k,
        rrf_k=settings.rrf_k,
        lexical_weight=settings.rrf_lexical_weight,
    )


def is_relevant(chunk: RetrievedChunk, settings: Settings) -> bool:
    """Relevance gate: reranker probability when available, else cosine similarity."""
    if chunk.rerank_score is not None:
        return chunk.rerank_score >= settings.min_rerank_score
    if chunk.dense_score is not None:
        return chunk.dense_score >= settings.min_score
    return chunk.score >= settings.min_score
