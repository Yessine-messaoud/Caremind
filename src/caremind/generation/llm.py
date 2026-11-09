"""LLM clients for free providers (local Ollama, Groq free tier) behind one protocol."""

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel

from caremind.config import Settings

logger = logging.getLogger(__name__)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    """Chat completion. With `json_schema`, the reply must be a JSON object matching it."""

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_schema: dict[str, Any] | None = None,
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
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_schema: dict[str, Any] | None = None,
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
        if json_schema is not None:
            payload["format"] = json_schema  # Ollama structured outputs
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
        max_retries: int = 5,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.max_retries = max_retries
        self._sleep = sleep
        self._http = http or httpx.Client(
            base_url=base_url,
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _payload_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_schema is not None:
            # JSON mode; the schema itself must be described in the prompt.
            payload["response_format"] = {"type": "json_object"}
        response = self._post_with_retry(payload)
        data = response.json()
        usage = data.get("usage", {})
        return LLMResponse(
            text=data["choices"][0]["message"]["content"] or "",
            model=data.get("model", self.model),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )

    def _post_with_retry(self, payload: dict[str, Any]) -> httpx.Response:
        """POST, waiting and retrying on 429 (free-tier rate limits) and 5xx errors."""
        for attempt in range(self.max_retries + 1):
            response = self._http.post("/chat/completions", json=payload)
            retryable = response.status_code == 429 or response.status_code >= 500
            if not retryable or attempt == self.max_retries:
                response.raise_for_status()
                return response
            delay = _retry_delay(response, attempt)
            logger.warning("Groq HTTP %s, retrying in %.1fs", response.status_code, delay)
            self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover


def _retry_delay(response: httpx.Response, attempt: int, cap_s: float = 60.0) -> float:
    try:
        return min(float(response.headers.get("retry-after", "")), cap_s)
    except ValueError:
        return min(2.0 ** (attempt + 1), cap_s)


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


def get_judge_client(settings: Settings) -> LLMClient:
    """LLM used as an evaluation judge (a stronger free model than the answering one)."""
    if settings.judge_provider == "groq":
        if settings.groq_api_key is None:
            raise ValueError("GROQ_API_KEY is required for the Groq judge")
        return GroqClient(
            model=settings.judge_model,
            api_key=settings.groq_api_key.get_secret_value(),
            base_url=settings.groq_base_url,
            timeout_s=120.0,
        )
    return OllamaClient(
        model=settings.judge_model,
        base_url=settings.ollama_base_url,
        num_ctx=settings.llm_num_ctx,
        timeout_s=settings.llm_timeout_s,
        keep_alive=settings.ollama_keep_alive,
    )
