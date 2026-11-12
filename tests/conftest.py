import math
import zlib
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from caremind.config import get_settings
from caremind.db.init import init_db
from caremind.generation.llm import ChatMessage, LLMResponse
from caremind.retrieval.models import Filters, RetrievalResult, RetrievedChunk

TEST_DB_NAME = "caremind_test"


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def database_url() -> str:
    """URL of a dedicated test database (created if needed) with a fresh schema."""
    main_url = get_settings().database_url
    try:
        with psycopg.connect(main_url, connect_timeout=2, autocommit=True) as conn:
            exists = conn.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB_NAME,)
            ).fetchone()
            if not exists:
                conn.execute(f'CREATE DATABASE "{TEST_DB_NAME}"')
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL not reachable (run `docker compose up -d`)")
    params = conninfo_to_dict(main_url)
    params["dbname"] = TEST_DB_NAME
    url = make_conninfo(**params)  # type: ignore[arg-type]
    init_db(url, reset=True)
    return url


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: shared words => similar vectors."""

    def __init__(self, dim: int | None = None) -> None:
        self._dim = dim or get_settings().embedding_dim

    @property
    def dim(self) -> int:
        return self._dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for word in text.lower().split():
            vec[zlib.crc32(word.strip(".,:;!?").encode()) % self._dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeLLM:
    def __init__(self, text: str = "Lavez à 30 °C [1].") -> None:
        self.text = text
        self.calls: list[list[ChatMessage]] = []

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        return LLMResponse(text=self.text, model="fake", input_tokens=100, output_tokens=20)


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.queries: list[tuple[str, int]] = []
        self.filters: list[Filters | None] = []

    def search(self, query: str, k: int, filters: Filters | None = None) -> RetrievalResult:
        self.queries.append((query, k))
        self.filters.append(filters)
        return RetrievalResult(chunks=self.chunks[:k], details={"fake": True})


def make_chunk(n: int = 1, **overrides: object) -> RetrievedChunk:
    data: dict[str, object] = {
        "chunk_id": f"doc#{n}",
        "doc_id": "doc",
        "title": "Laine",
        "section": f"Section {n}",
        "content": f"Contenu {n}",
        "source": "data/materials/laine.md",
        "language": "fr",
        "score": 0.9,
    }
    data.update(overrides)
    return RetrievedChunk.model_validate(data)


NOW = datetime(2026, 11, 6, tzinfo=UTC)


class ScriptedLLM:
    """Router calls (json_schema given) get `router_reply`; answer calls get `answer`."""

    def __init__(self, router_reply: str | Exception, answer: str = "Réponse [1].") -> None:
        self.router_reply = router_reply
        self.answer = answer
        self.schema_calls = 0
        self.answer_calls = 0
        self.answer_messages: list[list[ChatMessage]] = []

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        if json_schema is not None:
            self.schema_calls += 1
            if isinstance(self.router_reply, Exception):
                raise self.router_reply
            return LLMResponse(
                text=self.router_reply, model="fake", input_tokens=50, output_tokens=10
            )
        self.answer_calls += 1
        self.answer_messages.append(list(messages))
        return LLMResponse(text=self.answer, model="fake", input_tokens=100, output_tokens=20)
