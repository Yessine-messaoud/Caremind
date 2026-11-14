"""Embedding models compared in B2, and a disk cache for document embeddings.

Only document (chunk) embeddings are cached: query embeddings are computed at each run
so that measured latencies stay real.
"""

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from caremind.config import Settings
from caremind.indexing.embedder import Embedder, OllamaEmbedder

EmbeddingName = Literal["bge-m3", "e5-base", "e5-large", "minilm"]

# name -> (Hugging Face model, query prefix, passage prefix); e5 models need prefixes.
SENTENCE_TRANSFORMERS: dict[str, tuple[str, str, str]] = {
    "e5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: "),
    "e5-large": ("intfloat/multilingual-e5-large", "query: ", "passage: "),
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""),
}


class SentenceTransformerEmbedder:
    """Local sentence-transformers model on CPU (optional `rerank` extra: torch)."""

    def __init__(self, model_name: str, query_prefix: str = "", passage_prefix: str = "") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self._model: Any = SentenceTransformer(model_name, device="cpu")

    @property
    def dim(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts), batch_size=16, normalize_embeddings=True, show_progress_bar=False
        )
        return [[float(x) for x in v] for v in vectors]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([self.passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self.query_prefix + text])[0]


def get_bench_embedder(name: EmbeddingName, settings: Settings) -> Embedder:
    if name == "bge-m3":
        return OllamaEmbedder(
            model=settings.embedding_model,
            dim=settings.embedding_dim,
            base_url=settings.ollama_base_url,
            batch_size=settings.embedding_batch_size,
            num_gpu=settings.embedding_num_gpu,
            keep_alive=settings.ollama_keep_alive,
        )
    model, query_prefix, passage_prefix = SENTENCE_TRANSFORMERS[name]
    return SentenceTransformerEmbedder(model, query_prefix, passage_prefix)


def normalized(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class DocumentCache:
    """JSONL cache of document embeddings, keyed by model and text."""

    def __init__(self, path: Path, model: str) -> None:
        self.path = path
        self.model = model
        self._vectors: dict[str, list[float]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self._vectors[row["k"]] = row["v"]

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\n{text}".encode()).hexdigest()

    def embed(self, embedder: Embedder, texts: Sequence[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if self._key(t) not in self._vectors]
        if missing:
            vectors = embedder.embed_documents(missing)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                for text, vector in zip(missing, vectors, strict=True):
                    key = self._key(text)
                    self._vectors[key] = [round(x, 6) for x in vector]  # same as on disk
                    f.write(json.dumps({"k": key, "v": self._vectors[key]}) + "\n")
        return [self._vectors[self._key(t)] for t in texts]
