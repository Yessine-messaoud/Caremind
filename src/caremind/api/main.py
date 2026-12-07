"""FastAPI application: thin HTTP layer over the pipeline."""

from functools import lru_cache
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from caremind import __version__
from caremind.agent import CareAgent, LabelReadingUnavailableError, build_agent
from caremind.api.meta import Meta, build_meta
from caremind.config import get_settings
from caremind.db.providers import list_cities
from caremind.generation.llm import get_llm_client
from caremind.ingestion.run import IngestReport, run_ingestion
from caremind.pipeline import AskResult
from caremind.retrieval.factory import build_retriever
from caremind.vision.labels import load_care_symbols
from caremind.vision.reader import InvalidImageError, get_label_reader

app = FastAPI(title="CareMind", version=__version__)


class HealthResponse(BaseModel):
    status: str
    version: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    city: str | None = None
    image: str | None = Field(
        default=None, description="Base64 care label photo (PNG/JPEG/WEBP, data URL accepted)"
    )


@lru_cache
def get_agent() -> CareAgent:
    settings = get_settings()
    return build_agent(
        build_retriever(settings),
        get_llm_client(settings),
        settings,
        label_reader=get_label_reader(settings) if settings.vision_enabled else None,
    )


@app.get("/health")
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@app.get("/meta")
def meta() -> Meta:
    """Cities, examples, vision status and the care-symbol catalogue, for the web UI."""
    settings = get_settings()
    try:
        cities = list_cities(settings.database_url)
    except psycopg.Error:
        cities = []  # the UI still works, without the city menu
    return build_meta(settings, cities, load_care_symbols(settings.care_symbols_path))


@app.post("/ask")
def ask(request: AskRequest, agent: Annotated[CareAgent, Depends(get_agent)]) -> AskResult:
    try:
        return agent.ask(request.question, city=request.city, image=request.image)
    except InvalidImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LabelReadingUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/ingest")
def ingest() -> IngestReport:
    """Dev only: re-run ingestion and indexing."""
    return run_ingestion()
