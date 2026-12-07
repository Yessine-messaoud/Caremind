from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from caremind.agent import Router, ToolBox
from caremind.agent.agent import CareAgent
from caremind.api.main import app, get_agent
from caremind.config import Settings
from caremind.vision.labels import load_care_symbols
from caremind.vision.reader import OllamaLabelReader
from tests.conftest import FakeRetriever, ScriptedLLM, make_chunk


@pytest.fixture
def client() -> Iterator[TestClient]:
    settings = Settings(_env_file=None)
    llm = ScriptedLLM('{"route": "care"}', "Lavez à 30 °C [1].")
    agent = CareAgent(Router(llm), ToolBox(FakeRetriever([make_chunk(1)]), settings), llm, settings)
    app.dependency_overrides[get_agent] = lambda: agent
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
    assert body["route"] == "care"
    assert [s["name"] for s in body["trace"]] == ["route", "tool:rag_search", "generate"]


def test_ask_validates_question(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_with_image_without_label_reader(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "Étiquette ?", "image": "aGVsbG8="})
    assert response.status_code == 503
    assert "indisponible" in response.json()["detail"]


def test_ask_with_invalid_image_is_rejected() -> None:
    settings = Settings(_env_file=None)
    llm = ScriptedLLM('{"route": "care"}', "Lavez à 30 °C [1].")
    reader = OllamaLabelReader("vl", load_care_symbols(Path("data/care_symbols.json")))
    tools = ToolBox(FakeRetriever([make_chunk(1)]), settings, label_reader=reader)
    app.dependency_overrides[get_agent] = lambda: CareAgent(Router(llm), tools, llm, settings)
    try:
        response = TestClient(app).post(
            "/ask", json={"question": "Étiquette ?", "image": "aGVsbG8="}
        )
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 422
    assert "format" in response.json()["detail"]


def test_meta_lists_cities_examples_and_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("caremind.api.main.list_cities", lambda url: ["Lyon", "Paris"])
    body = TestClient(app).get("/meta").json()
    assert body["cities"] == ["Lyon", "Paris"]
    assert body["examples"][0]["question"]
    assert {s["code"] for s in body["symbols"]} >= {"wash_30", "bleach_no"}
    assert isinstance(body["vision_enabled"], bool)


def test_meta_without_database_has_no_cities(monkeypatch: pytest.MonkeyPatch) -> None:
    import psycopg

    def down(url: str) -> list[str]:
        raise psycopg.OperationalError("down")

    monkeypatch.setattr("caremind.api.main.list_cities", down)
    assert TestClient(app).get("/meta").json()["cities"] == []
