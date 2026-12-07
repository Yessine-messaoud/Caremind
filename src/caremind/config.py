"""Application settings loaded from environment variables / `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["ollama", "groq"]
# Knowledge base content: the 13 material sheets written for the project ("synthetic"),
# the real sources collected by scripts/collect_sources.py ("real"), or both.
KBCorpus = Literal["synthetic", "real", "both"]
# Service providers: fictional demo seed, or real businesses from OpenStreetMap
# (data/providers/osm_providers.jsonl, see scripts/collect_providers_osm.py).
ProvidersSource = Literal["fictional", "osm"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: str = "postgresql://caremind:caremind@localhost:5432/caremind"

    # Data
    data_dir: Path = Path("data")
    kb_corpus: KBCorpus = "synthetic"
    providers_source: ProvidersSource = "fictional"
    chunk_max_tokens: int = Field(default=500, gt=0)
    chunk_overlap_tokens: int = Field(default=50, ge=0)

    # LLM (free providers only)
    llm_provider: LLMProvider = "ollama"
    llm_model: str = "qwen2.5:7b"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, gt=0)
    llm_num_ctx: int = Field(default=4096, gt=0)
    llm_timeout_s: float = Field(default=300.0, gt=0)
    ollama_base_url: str = "http://localhost:11434"
    # How long Ollama keeps models loaded: avoids reloading between requests.
    ollama_keep_alive: str = "30m"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_api_key: SecretStr | None = None
    prompt_version: str = "v2"
    router_prompt_version: str = "v1"

    # Care label photos (local vision model via Ollama)
    # Label photo service. Off until it is validated on real label photos: when off,
    # photo questions get "service unavailable" (HTTP 503).
    vision_enabled: bool = False
    vision_model: str = "qwen2.5vl:3b"
    vision_prompt_version: str = "v1"
    vision_num_ctx: int = Field(default=4096, gt=0)
    # Short keep-alive: the vision model and the 7B LLM do not fit together in 6 GB.
    vision_keep_alive: str = "2m"
    max_image_bytes: int = Field(default=8_000_000, gt=0)
    # Use the care symbols read on the photo in the answer. Off by default: qwen2.5vl:3b
    # alone reads symbols poorly (~45 % precision). Turn it on with the detector below
    # (~83 % precision on real photos, eval/results/label_detector/RESULTS.md); the answer
    # source then flags the symbols as automatic, to check on the label.
    vision_use_symbols: bool = False
    # Trained care-symbol detector (YOLO weights, extra `vision-train`). When set, symbols
    # come from the detector and the composition from the vision model.
    vision_symbol_detector: Path | None = None
    vision_detector_min_confidence: float = Field(default=0.5, ge=0, le=1)
    vision_detector_imgsz: int = Field(default=640, gt=0)

    # Evaluation judge (RAGAS-style faithfulness / answer relevancy)
    judge_provider: LLMProvider = "groq"
    judge_model: str = "openai/gpt-oss-120b"

    # Embeddings (local via Ollama) / reranking
    embedding_model: str = "bge-m3"
    embedding_dim: int = Field(default=1024, gt=0)
    embedding_batch_size: int = Field(default=16, gt=0)
    # GPU layers for the embedding model; 0 = CPU, which leaves the (6 GB) GPU to the
    # LLM and avoids swapping both models at each request. None = Ollama default.
    embedding_num_gpu: int | None = 0
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_device: str = "cpu"
    reranker_batch_size: int = Field(default=16, gt=0)

    # Retrieval pipeline toggles
    # Defaults = best measured variant (`dense_filters`, see eval/results/): on this French,
    # homogeneous corpus, lexical search and the EN/ZH bge-reranker-base both lower recall.
    use_lexical: bool = False
    use_rerank: bool = False
    use_filters: bool = True
    candidate_k: int = Field(default=20, gt=0)
    top_k: int = Field(default=5, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    # Weight of the lexical ranking in RRF (dense = 1). Lexical search has no IDF in
    # PostgreSQL and the material sheets share their vocabulary: it must weigh less.
    rrf_lexical_weight: float = Field(default=1.0, ge=0.0)
    # Chunks scoring below this are dropped; no chunk left => refusal without LLM call.
    # Dense cosine with bge-m3: ~0.55-0.70 relevant vs ~0.25 off-topic (tuned in eval).
    min_score: float = Field(default=0.40, ge=-1.0, le=1.0)
    # Same gate on the reranker relevance probability, used when reranking is on.
    min_rerank_score: float = Field(default=0.05, ge=0.0, le=1.0)

    @property
    def care_symbols_path(self) -> Path:
        return self.data_dir / "care_symbols.json"

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.top_k > self.candidate_k:
            raise ValueError("top_k must be <= candidate_k")
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError("chunk_overlap_tokens must be < chunk_max_tokens")
        if self.llm_provider == "groq" and not self.groq_api_key:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
