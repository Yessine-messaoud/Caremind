"""Retrieval data models and protocol."""

from typing import Protocol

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
    score: float


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[RetrievedChunk]: ...
