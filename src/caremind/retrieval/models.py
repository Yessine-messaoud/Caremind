"""Retrieval data models and protocol."""

from typing import Any, Protocol

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    content: str
    source: str
    language: str
    material: list[str] = Field(default_factory=list)
    garment_type: list[str] = Field(default_factory=list)
    brand: str | None = None
    # Ranking score of the last stage that ordered the chunk (cosine, RRF or reranker).
    score: float
    # Cosine similarity to the query, kept across stages for relevance gating.
    dense_score: float | None = None
    rerank_score: float | None = None

    def passage(self) -> str:
        return f"{self.title} — {self.section}\n{self.content}"


class Filters(BaseModel):
    """Metadata filters extracted from the question."""

    material: list[str] = Field(default_factory=list)
    garment_type: list[str] = Field(default_factory=list)
    brand: str | None = None

    @property
    def is_empty(self) -> bool:
        return not (self.material or self.brand)


class RetrievalResult(BaseModel):
    chunks: list[RetrievedChunk]
    details: dict[str, Any] = Field(default_factory=dict)


class Retriever(Protocol):
    def search(self, query: str, k: int, filters: Filters | None = None) -> RetrievalResult:
        """`filters` overrides the filters a retriever would extract itself (if it does)."""
        ...
