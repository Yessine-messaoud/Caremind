"""FastAPI application: thin HTTP layer over the pipeline."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from caremind import __version__
from caremind.config import get_settings
from caremind.generation.llm import get_llm_client
from caremind.indexing.embedder import get_embedder
from caremind.ingestion.run import IngestReport, run_ingestion
from caremind.pipeline import AskResult, RagPipeline
from caremind.retrieval.dense import DenseRetriever

app = FastAPI(title="CareMind", version=__version__)


class HealthResponse(BaseModel):
    status: str
    version: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    city: str | None = None
    image: str | None = Field(default=None, description="Base64 label photo (phase 7)")


@lru_cache
def get_pipeline() -> RagPipeline:
    settings = get_settings()
    retriever = DenseRetriever(get_embedder(settings), settings.database_url)
    return RagPipeline(retriever, get_llm_client(settings), settings)


@app.get("/health")
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@app.post("/ask")
def ask(request: AskRequest, pipeline: Annotated[RagPipeline, Depends(get_pipeline)]) -> AskResult:
    if request.image is not None:
        raise HTTPException(status_code=501, detail="Label photo reading is not available yet.")
    return pipeline.ask(request.question, city=request.city)


@app.post("/ingest")
def ingest() -> IngestReport:
    """Dev only: re-run ingestion and indexing."""
    return run_ingestion()
