"""LLM clients for free providers (local Ollama, Groq free tier) behind one protocol."""

from collections.abc import Sequence
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel

from caremind.config import Settings


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    def chat(
        self, messages: Sequence[ChatMessage], *, temperature: float = 0.0, max_tokens: int = 1024
    ) -> LLMResponse: ...


def _payload_messages(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    return [m.model_dump() for m in messages]


class OllamaClient:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        num_ctx: int = 4096,
        timeout_s: float = 300.0,
        keep_alive: str | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self._http = http or httpx.Client(base_url=base_url, timeout=timeout_s)

    def chat(
        self, messages: Sequence[ChatMessage], *, temperature: float = 0.0, max_tokens: int = 1024
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _payload_messages(messages),
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        response = self._http.post("/api/chat", json=payload)
        response.raise_for_status()
        data = response.json()
        return LLMResponse(
            text=data["message"]["content"],
            model=data.get("model", self.model),
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
        )


class GroqClient:
    """Groq's OpenAI-compatible chat completions endpoint (free tier)."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_s: float = 60.0,
        http: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self._http = http or httpx.Client(
            base_url=base_url,
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def chat(
        self, messages: Sequence[ChatMessage], *, temperature: float = 0.0, max_tokens: int = 1024
    ) -> LLMResponse:
        response = self._http.post(
            "/chat/completions",
            json={
                "model": self.model,
                "messages": _payload_messages(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        return LLMResponse(
            text=data["choices"][0]["message"]["content"] or "",
            model=data.get("model", self.model),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )


def get_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "groq":
        assert settings.groq_api_key is not None  # enforced by Settings validation
        return GroqClient(
            model=settings.llm_model,
            api_key=settings.groq_api_key.get_secret_value(),
            base_url=settings.groq_base_url,
        )
    return OllamaClient(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        num_ctx=settings.llm_num_ctx,
        timeout_s=settings.llm_timeout_s,
        keep_alive=settings.ollama_keep_alive,
    )
