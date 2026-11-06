from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from caremind.api.main import app, get_pipeline
from caremind.config import Settings
from caremind.pipeline import RagPipeline
from tests.conftest import FakeLLM, FakeRetriever, make_chunk


@pytest.fixture
def client() -> Iterator[TestClient]:
    settings = Settings(_env_file=None)
    pipeline = RagPipeline(FakeRetriever([make_chunk(1)]), FakeLLM("Lavez à 30 °C [1]."), settings)
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ask_returns_answer_citations_and_trace(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "Comment laver mon pull ?", "city": "Lyon"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("Lavez à 30 °C [1].")
    assert body["citations"][0]["chunk_id"] == "doc#1"
    assert body["providers"] == []
    assert [s["name"] for s in body["trace"]] == ["retrieve", "generate"]


def test_ask_validates_question(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_with_image_not_available_yet(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "Étiquette ?", "image": "aGVsbG8="})
    assert response.status_code == 501
