"""Lightweight per-request tracing (step name, args, latency, tokens)."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger("caremind.trace")


class TraceStep(BaseModel):
    name: str
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class Tracer:
    def __init__(self) -> None:
        self.steps: list[TraceStep] = []

    @contextmanager
    def step(self, name: str, **details: Any) -> Iterator[TraceStep]:
        record = TraceStep(name=name, details=dict(details))
        start = perf_counter()
        try:
            yield record
        finally:
            record.latency_ms = round((perf_counter() - start) * 1000, 1)
            self.steps.append(record)
            logger.info(
                "step=%s latency_ms=%.1f in_tokens=%s out_tokens=%s details=%s",
                record.name,
                record.latency_ms,
                record.input_tokens,
                record.output_tokens,
                record.details,
            )
