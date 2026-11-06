"""Data models for ingested documents and chunks."""

from datetime import datetime

from pydantic import BaseModel, Field, model_validator

from caremind.text import Language


class SourceDocument(BaseModel):
    """A source document before chunking. `body` is markdown."""

    doc_id: str
    title: str
    body: str
    language: Language
    collected_at: datetime
    source_url: str | None = None
    source_file: str | None = None
    brand: str | None = None
    material: list[str] = Field(default_factory=list)
    garment_type: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _has_source(self) -> "SourceDocument":
        if not (self.source_url or self.source_file):
            raise ValueError(f"{self.doc_id}: source_url or source_file is required")
        return self


class Chunk(BaseModel):
    """A retrievable unit with all mandatory metadata (denormalized from its document)."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    title: str
    section: str
    content: str
    language: Language
    collected_at: datetime
    source_url: str | None = None
    source_file: str | None = None
    brand: str | None = None
    material: list[str] = Field(default_factory=list)
    garment_type: list[str] = Field(default_factory=list)
    token_count: int

    @property
    def source(self) -> str:
        return self.source_url or self.source_file or ""

    def embedding_text(self) -> str:
        """Text fed to the embedder: heading context helps short sections."""
        return f"{self.title} — {self.section}\n{self.content}"
