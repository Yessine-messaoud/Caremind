"""Embedding providers behind a common protocol."""

from collections.abc import Sequence
from typing import Any, Protocol

import httpx

from caremind.config import Settings


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """Local embeddings through Ollama's `/api/embed` (e.g. bge-m3, multilingual)."""

    def __init__(
        self,
        model: str,
        dim: int,
        base_url: str = "http://localhost:11434",
        batch_size: int = 16,
        timeout_s: float = 120.0,
        num_gpu: int | None = None,
        keep_alive: str | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self._dim = dim
        self.batch_size = batch_size
        self.num_gpu = num_gpu
        self.keep_alive = keep_alive
        self._http = http or httpx.Client(base_url=base_url, timeout=timeout_s)

    @property
    def dim(self) -> int:
        return self._dim

    def _payload(self, texts: Sequence[str]) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model, "input": list(texts)}
        if self.num_gpu is not None:
            payload["options"] = {"num_gpu": self.num_gpu}
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        return payload

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        response = self._http.post("/api/embed", json=self._payload(texts))
        response.raise_for_status()
        vectors: list[list[float]] = response.json()["embeddings"]
        if len(vectors) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
        for vector in vectors:
            if len(vector) != self._dim:
                raise RuntimeError(
                    f"Model {self.model} returned dim {len(vector)}, expected {self._dim} "
                    "(check EMBEDDING_DIM)"
                )
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed(texts[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


def get_embedder(settings: Settings) -> Embedder:
    return OllamaEmbedder(
        model=settings.embedding_model,
        dim=settings.embedding_dim,
        base_url=settings.ollama_base_url,
        batch_size=settings.embedding_batch_size,
        num_gpu=settings.embedding_num_gpu,
        keep_alive=settings.ollama_keep_alive,
    )
