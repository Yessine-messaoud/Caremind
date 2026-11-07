import json

import httpx
import pytest

from caremind.config import Settings
from caremind.generation.llm import ChatMessage, GroqClient, OllamaClient, get_llm_client
from caremind.indexing.embedder import OllamaEmbedder

MESSAGES = [ChatMessage(role="user", content="Bonjour")]


def _client(handler: httpx.MockTransport, base_url: str = "http://test") -> httpx.Client:
    return httpx.Client(base_url=base_url, transport=handler)


def test_ollama_chat_parses_response() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "qwen",
                "message": {"content": "Salut"},
                "prompt_eval_count": 12,
                "eval_count": 3,
            },
        )

    llm = OllamaClient("qwen", num_ctx=4096, http=_client(httpx.MockTransport(handler)))
    response = llm.chat(MESSAGES, temperature=0.1, max_tokens=50)
    assert response.text == "Salut"
    assert (response.input_tokens, response.output_tokens) == (12, 3)
    assert seen["stream"] is False
    assert seen["options"] == {"temperature": 0.1, "num_predict": 50, "num_ctx": 4096}


def test_groq_chat_parses_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(
            200,
            json={
                "model": "llama",
                "choices": [{"message": {"content": "Hi"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2},
            },
        )

    llm = GroqClient("llama", api_key="k", http=_client(httpx.MockTransport(handler)))
    response = llm.chat(MESSAGES)
    assert (response.text, response.input_tokens, response.output_tokens) == ("Hi", 7, 2)


def test_http_errors_are_raised() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500))
    with pytest.raises(httpx.HTTPStatusError):
        OllamaClient("m", http=_client(transport)).chat(MESSAGES)


def test_factory_selects_provider() -> None:
    assert isinstance(get_llm_client(Settings(_env_file=None)), OllamaClient)
    groq = Settings(_env_file=None, llm_provider="groq", groq_api_key="k")
    assert isinstance(get_llm_client(groq), GroqClient)


def test_ollama_embedder_batches_and_checks_dim() -> None:
    batches: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        batches.append(len(inputs))
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3]] * len(inputs)})

    embedder = OllamaEmbedder("m", dim=3, batch_size=2, http=_client(httpx.MockTransport(handler)))
    assert len(embedder.embed_documents(["a", "b", "c"])) == 3
    assert batches == [2, 1]
    assert embedder.embed_query("q") == [0.1, 0.2, 0.3]

    wrong_dim = OllamaEmbedder("m", dim=4, http=_client(httpx.MockTransport(handler)))
    with pytest.raises(RuntimeError, match="EMBEDDING_DIM"):
        wrong_dim.embed_query("q")


def test_ollama_payloads_carry_cpu_and_keep_alive_options() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[0.0, 1.0]]})
        return httpx.Response(200, json={"message": {"content": "ok"}})

    http = _client(httpx.MockTransport(handler))
    OllamaEmbedder("e", dim=2, num_gpu=0, keep_alive="30m", http=http).embed_query("q")
    OllamaClient("m", keep_alive="30m", http=http).chat(MESSAGES)
    assert bodies[0]["options"] == {"num_gpu": 0}
    assert bodies[0]["keep_alive"] == "30m"
    assert bodies[1]["keep_alive"] == "30m"
