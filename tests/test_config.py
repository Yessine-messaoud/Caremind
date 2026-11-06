import pytest
from pydantic import ValidationError

from caremind.config import Settings


def test_defaults_use_free_local_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.llm_provider == "ollama"
    assert settings.top_k == 5


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_RERANK", "false")
    monkeypatch.setenv("TOP_K", "3")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.use_rerank is False
    assert settings.top_k == 3


def test_top_k_cannot_exceed_candidate_k() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, top_k=30, candidate_k=10)  # type: ignore[call-arg]


def test_groq_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_provider="groq")  # type: ignore[call-arg]
