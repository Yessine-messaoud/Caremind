"""Application settings loaded from environment variables / `.env`."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["ollama", "groq"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: str = "postgresql://caremind:caremind@localhost:5432/caremind"

    # LLM (free providers only)
    llm_provider: LLMProvider = "ollama"
    llm_model: str = "qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434"
    groq_api_key: SecretStr | None = None

    # Embeddings / reranking
    embedding_model: str = "intfloat/multilingual-e5-base"
    embedding_dim: int = Field(default=768, gt=0)
    reranker_model: str = "BAAI/bge-reranker-base"

    # Retrieval pipeline toggles
    use_lexical: bool = True
    use_rerank: bool = True
    use_filters: bool = True
    candidate_k: int = Field(default=20, gt=0)
    top_k: int = Field(default=5, gt=0)
    rrf_k: int = Field(default=60, gt=0)

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.top_k > self.candidate_k:
            raise ValueError("top_k must be <= candidate_k")
        if self.llm_provider == "groq" and not self.groq_api_key:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
