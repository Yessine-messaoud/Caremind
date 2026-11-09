import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from caremind.evaluation.judge import (
    Claim,
    Judge,
    answer_relevancy,
    cosine,
    faithfulness,
    strip_answer_extras,
)
from caremind.generation.llm import ChatMessage, GroqClient, LLMResponse
from tests.conftest import FakeEmbedder

VERDICT = {
    "claims": [
        {"claim": "Laver à 30 °C.", "supported": True},
        {"claim": "Utiliser de la javel.", "supported": False},
    ],
    "generated_questions": ["Comment laver la laine ?", "À quelle température laver ?", ""],
    "noncommittal": False,
}


class JsonLLM:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls = 0

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            text=self.replies.pop(0), model="judge", input_tokens=10, output_tokens=5
        )


def test_strip_answer_extras() -> None:
    answer = (
        "Lavez à 30 °C [1][2]. Séchez à plat [3].\n\nSources :\n[1] Laine — Lavage (x.md)\n\n"
        "Prestataires suggérés (données fictives) :\n- A"
    )
    assert strip_answer_extras(answer) == "Lavez à 30 °C. Séchez à plat."


def test_faithfulness_and_relevancy() -> None:
    claims = [Claim(claim="a", supported=True), Claim(claim="b", supported=False)]
    assert faithfulness(claims) == 0.5
    assert faithfulness([]) is None
    embedder = FakeEmbedder(dim=64)
    assert answer_relevancy("laver la laine", ["laver la laine"], False, embedder) == (
        pytest.approx(1.0)
    )
    assert answer_relevancy("laver la laine", ["laver la laine"], True, embedder) == 0.0
    assert cosine([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_judge_scores_and_caches(tmp_path: Path) -> None:
    cache = tmp_path / "cache.jsonl"
    llm = JsonLLM(["not json", json.dumps(VERDICT)])
    judge = Judge(llm, FakeEmbedder(dim=64), "judge", cache_path=cache)
    scores = judge.score("Comment laver la laine ?", "Lavez à 30 °C [1].", ["ctx"])
    assert scores.faithfulness == 0.5
    assert scores.n_claims == 2
    assert 0 < scores.answer_relevancy <= 1
    assert llm.calls == 2  # one retry after invalid JSON

    again = Judge(JsonLLM([]), FakeEmbedder(dim=64), "judge", cache_path=cache)
    assert again.score("Comment laver la laine ?", "Lavez à 30 °C [1].", ["ctx"]) == scores


def test_groq_retries_on_rate_limit() -> None:
    responses = [
        httpx.Response(429, headers={"retry-after": "1.5"}),
        httpx.Response(503),
        httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}),
    ]
    sleeps: list[float] = []
    http = httpx.Client(
        base_url="http://t", transport=httpx.MockTransport(lambda _: responses.pop(0))
    )
    client = GroqClient("m", api_key="k", http=http, sleep=sleeps.append)
    assert client.chat([ChatMessage(role="user", content="hi")]).text == "ok"
    assert sleeps == [1.5, 4.0]


def test_groq_gives_up_after_max_retries() -> None:
    http = httpx.Client(
        base_url="http://t", transport=httpx.MockTransport(lambda _: httpx.Response(429))
    )
    client = GroqClient("m", api_key="k", http=http, max_retries=2, sleep=lambda _: None)
    with pytest.raises(httpx.HTTPStatusError):
        client.chat([ChatMessage(role="user", content="hi")])
