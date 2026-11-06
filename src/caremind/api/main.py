"""FastAPI application entry point."""

from fastapi import FastAPI
from pydantic import BaseModel

from caremind import __version__

app = FastAPI(title="CareMind", version=__version__)


class HealthResponse(BaseModel):
    status: str
    version: str


@app.get("/health")
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)
