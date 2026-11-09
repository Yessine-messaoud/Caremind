"""Cross-encoder reranking (sentence-transformers, optional `rerank` extra)."""

from collections.abc import Sequence
from typing import Any, Protocol

from caremind.retrieval.models import RetrievedChunk


class Reranker(Protocol):
    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]: ...


def apply_rerank_scores(
    chunks: Sequence[RetrievedChunk], scores: Sequence[float]
) -> list[RetrievedChunk]:
    """Attach scores and sort by decreasing score (stable)."""
    scored = [
        c.model_copy(update={"score": float(s), "rerank_score": float(s)})
        for c, s in zip(chunks, scores, strict=True)
    ]
    return sorted(scored, key=lambda c: -c.score)


class CrossEncoderReranker:
    """Wraps `sentence_transformers.CrossEncoder`; the model is loaded on first use.

    For single-label models such as bge-reranker, `predict` applies a sigmoid, so scores
    are relevance probabilities in [0, 1].
    """

    def __init__(
        self, model_name: str, device: str = "cpu", max_length: int = 512, batch_size: int = 16
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover - depends on installed extras
                raise RuntimeError(
                    "Reranking needs the `rerank` extra: uv sync --extra rerank"
                ) from exc
            self._model = CrossEncoder(
                self.model_name, device=self.device, max_length=self.max_length
            )
        return self._model

    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        if not chunks:
            return []
        pairs = [(query, c.passage()) for c in chunks]
        scores = self._load().predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return apply_rerank_scores(chunks, [float(s) for s in scores])
